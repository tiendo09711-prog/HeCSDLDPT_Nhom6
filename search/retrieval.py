"""Tìm năm ảnh tương đồng từ hai nhóm vectơ."""

from io import BytesIO
from time import perf_counter
from uuid import uuid4
import json
import numpy as np
import cv2
from PIL import Image
from processing.visual_features import extract_visual, unit_rows
from processing.features import prepare


def rank5(ids, distance):
    # Chọn đúng năm mã khác nhau theo khoảng cách; đồng hạng dùng image_id để ổn định.
    if len(ids) < 5:
        raise ValueError("Kho không đủ 5 ứng viên hợp lệ.")
    if len(set(ids)) != len(ids):
        raise ValueError("Ứng viên bị trùng ID.")
    distance = np.asarray(distance)
    if distance.shape != (len(ids),) or not np.isfinite(distance).all():
        raise ValueError("Điểm không hữu hạn hoặc không khớp ứng viên.")
    keys = list(zip(distance, np.asarray(ids)))
    order = list(range(len(ids)))
    # Mỗi lượt chọn ứng viên tốt nhất còn lại theo (khoảng cách, image_id).
    for rank in range(5):
        best = rank
        for candidate in range(rank + 1, len(order)):
            if keys[order[candidate]] < keys[order[best]]:
                best = candidate
        order[rank], order[best] = order[best], order[rank]
    return np.asarray(order[:5], dtype=np.intp)


def white_foreground_crop(data, config):
    # Ước lượng hộp ROI trên ảnh biên trắng; không xóa nền theo đường viền hoa.
    rgb, valid, _ = prepare(data, config)
    yy, xx = np.where(valid)
    a = rgb[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    h, w = a.shape[:2]
    border = np.concatenate(
        (
            a[:2].reshape(-1, 3),
            a[-2:].reshape(-1, 3),
            a[:, :2].reshape(-1, 3),
            a[:, -2:].reshape(-1, 3),
        )
    )
    white = float((border.min(1) > 235).mean())
    debug = dict(
        method="white_border_non_green_component",
        white_border_fraction=white,
        accepted=False,
    )
    if white < 0.9:
        return None, debug
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] > 55)
    foreground = (a.min(2) < 220) & ~green
    mask = cv2.morphologyEx(
        foreground.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    choices = []
    for k in range(1, n):
        x, y, bw, bh, area = map(int, stats[k])
        if area < max(12, 0.0005 * w * h) or min(bw, bh) < 4:
            continue
        offset = float(np.linalg.norm((centers[k] - [w / 2, h / 2]) / [w, h]))
        choices.append((area * np.exp(-offset), k))
    if not choices:
        return None, debug
    k = max(choices)[1]
    x, y, bw, bh, area = map(int, stats[k])
    pad = max(6, round(0.25 * max(bw, bh)))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w, x + bw + pad)
    y1 = min(h, y + bh + pad)
    ratio = (x1 - x0) * (y1 - y0) / (w * h)
    debug.update(
        box=[x0, y0, x1, y1],
        valid_frame_size=[w, h],
        crop_area_ratio=ratio,
        component_area=area,
    )
    if not 0.005 <= ratio <= 0.65:
        return None, debug
    debug["accepted"] = True
    b = BytesIO()
    Image.fromarray(a[y0:y1, x0:x1]).save(b, format="PNG")
    return b.getvalue(), debug


def expanded_distances(query, region_query, vectors, ids, settings, trace=None):
    # Mỗi ứng viên chọn trọn nhánh gốc hoặc ROI có tổng khoảng cách nhỏ hơn.
    original = visual_distances(query, vectors, ids, settings, trace, "original")
    if region_query is None:
        return (*original, np.zeros(len(ids), dtype=bool))
    region = visual_distances(region_query, vectors, ids, settings, trace, "roi")
    wins = region[2] < original[2]
    components = [np.where(wins, region[j], original[j]) for j in range(3)]
    matches = {}
    for model in original[3]:
        matches[model] = []
        for j, win in enumerate(wins):
            m = dict(region[3][model][j] if win else original[3][model][j])
            if win:
                m["query_view"] = "roi_" + m["query_view"]
            matches[model].append(m)
    return (*components, matches, wins)


def validate_weights(settings):
    # Kiểm trọng số DINO và suy ra trọng số SigLIP sao cho tổng bằng một.
    alpha = float(settings["dino_weight"])
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Trọng số ngoài miền [0; 1].")
    return [alpha, 1 - alpha]


def visual_distances(query, vectors, ids, settings, trace=None, branch="original"):
    # So các cặp khung bằng cosin, chọn cặp tốt nhất mỗi bộ mã hóa rồi cộng có trọng số.
    weights = validate_weights(settings)
    components = []
    matches = {}
    view_names = ["full", "center"] if settings["multi_view"] else ["full"]
    for name in ("dino", "siglip"):
        q = unit_rows(np.stack([query[name + "_" + v] for v in view_names])).astype(
            float
        )
        g = unit_rows(
            np.stack(
                [
                    np.stack([vectors[i][name + "_" + v] for v in view_names])
                    for i in ids
                ]
            )
        ).astype(float)
        # Tích vô hướng trên trục d cho từng ứng viên n và từng cặp khung v,w.
        sims = np.einsum("vd,nwd->nvw", q, g, optimize=True)
        if trace is not None:
            trace(branch + "." + name + ".cosines", (ids, sims))
        best = sims.reshape(len(ids), -1).argmax(1)
        cosine = sims.reshape(len(ids), -1)[np.arange(len(ids)), best]
        components.append((1 - np.clip(cosine, -1, 1)) / 2)
        matches[name] = [
            dict(
                query_view=view_names[int(j) // len(view_names)],
                gallery_view=view_names[int(j) % len(view_names)],
            )
            for j in best
        ]
    total = sum(w * d for w, d in zip(weights, components))
    if not np.isfinite(total).all():
        raise ValueError("Khoảng cách không hữu hạn.")
    return *components, np.clip(total, 0, 1), matches


def explain_pair(query, gallery_vectors, view_matches):
    # Lưu các tích tọa độ và tổng đủ mọi chiều để đối chiếu phép tính bằng tay.
    import math

    output = {}
    for name in ("dino", "siglip"):
        match = view_matches[name]
        qview = match["query_view"].removeprefix("roi_")
        gview = match["gallery_view"]
        q = unit_rows(query[name + "_" + qview]).astype(float)
        g = unit_rows(gallery_vectors[name + "_" + gview]).astype(float)
        terms = q * g
        blocks = [
            dict(
                start=k + 1,
                end=min(k + len(q) // 8, len(q)),
                sum=float(math.fsum(terms[k : k + len(q) // 8])),
            )
            for k in range(0, len(q), len(q) // 8)
        ]
        output[name] = dict(
            dimension=len(q),
            query_view=match["query_view"],
            gallery_view=gview,
            first_terms=[
                dict(
                    index=k + 1,
                    query=float(q[k]),
                    gallery=float(g[k]),
                    product=float(terms[k]),
                )
                for k in range(6)
            ],
            remaining_sum=float(math.fsum(terms[6:])),
            blocks=blocks,
            dot_product=float(math.fsum(terms)),
            query_squared_norm=float(math.fsum(q * q)),
            gallery_squared_norm=float(math.fsum(g * g)),
            note="Tính đủ mọi chiều; vectơ được chuẩn hóa float32 nên tổng bình phương xấp xỉ 1.",
        )
    return output


def search(
    data,
    mode=None,
    gallery=None,
    exclude_self=True,
    exclude_group=True,
    persist=True,
    observe=None,
):
    # Trích truy vấn theo cấu hình của kho, loại tự khớp, lấy top 5 và lưu bằng chứng.
    from storage.database import (
        digest,
        dumps,
        save_query,
        now,
        ARTIFACTS,
        rel,
        load_gallery,
    )

    if mode not in (None, "E1"):
        raise ValueError("H? th?ng ch? d?ng ph??ng ph?p ??c tr?ng th? gi?c k?t h?p.")
    g = gallery if gallery is not None else load_gallery()
    if g["config"].get("family") != "visual":
        raise ValueError("Cần phiên kho đặc trưng thị giác.")
    start = perf_counter()
    settings = g["config"]["visual"]
    e = extract_visual(data, g["config"], observe)
    region_e = None
    region_debug = dict(accepted=False, method="disabled")
    if settings.get("query_region", {}).get("enabled", False):
        region_data, region_debug = white_foreground_crop(data, g["config"])
        if region_data is not None:
            region_observer = (
                None if observe is None else lambda key, x: observe("roi." + key, x)
            )
            region_e = extract_visual(region_data, g["config"], region_observer)
    te = perf_counter()
    sha = digest(data)
    matched = [r for r in g["rows"] if r["sha256"] == sha]
    groups = {r["duplicate_group_id"] for r in matched}
    rows = []
    excluded = []
    for row in g["rows"]:
        if (exclude_self and row["sha256"] == sha) or (
            exclude_group and row["duplicate_group_id"] in groups
        ):
            excluded.append(row["image_id"])
        else:
            rows.append(row)
    ids = [r["image_id"] for r in rows]
    if len(ids) < 5:
        raise ValueError("Kho không đủ 5 ứng viên hợp lệ sau loại trừ.")
    dd, ds, D, matches, region_wins = expanded_distances(
        e["vectors"],
        None if region_e is None else region_e["vectors"],
        g["vectors"],
        ids,
        settings,
        observe,
    )
    td = perf_counter()
    order = rank5(ids, D)
    weights = validate_weights(settings)
    hits = []
    for rank, j in enumerate(order, 1):
        hits.append(
            dict(
                rank=rank,
                image_id=ids[j],
                label=rows[j]["folder_name"],
                relative_path=rows[j]["relative_path"],
                d_dino=float(dd[j]),
                d_siglip=float(ds[j]),
                view_matches={k: v[j] for k, v in matches.items()},
                query_representation=(
                    "white_background_roi" if region_wins[j] else "original"
                ),
                weighted_terms=[float(weights[0] * dd[j]), float(weights[1] * ds[j])],
                distance_total=float(D[j]),
                similarity=float(1 - D[j]),
            )
        )
    qid = "q_" + uuid4().hex[:16]
    folder = ARTIFACTS / "queries" / qid
    timings = dict(
        e["timings_ms"],
        query_region_extraction=(
            0 if region_e is None else region_e["timings_ms"]["extraction_total"]
        ),
        distance=1000 * (td - te),
        ranking=1000 * (perf_counter() - td),
        algorithm_total=1000 * (perf_counter() - start),
    )
    trace = dict(
        query_id=qid,
        query_sha256=sha,
        snapshot_id=g["snapshot"]["snapshot_id"],
        pipeline_id=g["pipeline"]["pipeline_id"],
        requested_mode="E1",
        actual_mode="E1",
        subset_experiment=False,
        fallback_reason=e["metadata"]["background_removal"].get("fallback_reason"),
        preprocessing_profile=(
            "segmented"
            if settings.get("background_removal", {}).get("enabled")
            else "original"
        ),
        background_removal=e["metadata"]["background_removal"],
        weights=weights,
        component_names=settings["component_names"],
        candidate_count=len(ids),
        excluded_ids=excluded,
        query_is_gallery_byte_match=bool(matched),
        query_metadata=e["metadata"],
        region_qa=e["qa"],
        shape_debug={},
        vectors={k: v.tolist() for k, v in e["vectors"].items()},
        query_region=region_debug,
        query_region_vectors=(
            None
            if region_e is None
            else {k: v.tolist() for k, v in region_e["vectors"].items()}
        ),
        scaler=g["scaler"],
        timings_ms=timings,
        results=hits,
        config=g["config"],
        config_sha256=g["pipeline"]["config_sha256"],
        code_sha256=g["pipeline"]["code_sha256"],
        library_versions=json.loads(g["pipeline"]["library_versions_json"]),
        created_at=now(),
        storage_backend="MySQL",
        trace_path=rel(folder / "trace.json"),
        source_pages=settings["sources"],
        model_manifest=settings["models"],
        method_status="Đặc trưng thị giác kết hợp; bộ mã hóa học sẵn, không phân loại hoặc lọc theo nhãn",
    )
    first = hits[0]
    first_query = (
        region_e["vectors"]
        if first["query_representation"] == "white_background_roi"
        else e["vectors"]
    )
    trace["manual_calculation"] = dict(
        image_id=first["image_id"],
        models=explain_pair(
            first_query, g["vectors"][first["image_id"]], first["view_matches"]
        ),
        weighted_terms=first["weighted_terms"],
        distance_total=first["distance_total"],
        similarity=first["similarity"],
    )
    if persist:
        save_query(data, e["rgb"], e["alpha_mask"], trace, folder)
    return trace
