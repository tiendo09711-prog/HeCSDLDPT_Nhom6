"""MobileSAM tạo ứng viên sửa ảnh offline; không gọi U²-Net hoặc tải mạng."""

from functools import lru_cache
from pathlib import Path
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image

MODEL_SHA256 = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"


@lru_cache(maxsize=1)
def predictor():
    import torch
    from mobile_sam import sam_model_registry, SamPredictor

    path = Path(__file__).resolve().parents[1] / "models/mobile_sam/mobile_sam.pt"
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Thiếu/sai trọng số MobileSAM local đã khóa phiên.")
    torch.set_num_threads(2)
    model = sam_model_registry["vit_t"](checkpoint=str(path)).eval()
    return SamPredictor(model)


def rectangular(mask):
    yy, xx = np.where(mask)
    return (
        float(
            mask.sum() / max(1, (yy.max() - yy.min() + 1) * (xx.max() - xx.min() + 1))
        )
        if len(xx)
        else 0.0
    )


def propose_mask(image, initial_alpha, settings=None):
    """Chọn ứng viên giữ lõi hoa; điểm chỉ định bổ sung từng lá/cuống.

    Điểm số mô hình không phải chứng nhận giữ đủ bộ phận. Ảnh trả về luôn chờ
    kiểm tra trực quan trước khi đưa vào phiên đặc trưng được công bố.
    """
    import torch

    settings = settings or {}
    rgb = np.asarray(image.convert("RGB"))
    alpha = np.asarray(initial_alpha)
    core = alpha >= 235
    distance = cv2.distanceTransform((alpha >= 128).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    if settings.get("sam_point"):
        x, y = np.array(settings["sam_point"]) * [rgb.shape[1] - 1, rgb.shape[0] - 1]
    p = predictor()
    with torch.inference_mode():
        p.set_image(rgb)
        masks, scores, _ = p.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        areas = [float(m.mean()) for m in masks]
        coverage = [float(m[core].mean()) if core.any() else 1 for m in masks]
        eligible = [
            j
            for j in range(3)
            if areas[j] < 0.80
            and scores[j] > 0.60
            and (coverage[j] > 0.93 or settings.get("discard_initial"))
            and not (
                areas[j] > max(0.3, core.mean() * 2.5) and rectangular(masks[j]) > 0.80
            )
        ]
        chosen = (
            max(eligible, key=lambda j: areas[j]) if eligible else int(scores.argmax())
        )
        final = masks[chosen].copy()
        additions = 0
        for stroke in settings.get("keep", []):
            for sx, sy in stroke:
                px, py = round(sx * (rgb.shape[1] - 1)), round(sy * (rgb.shape[0] - 1))
                r, g, b = map(int, rgb[py, px])
                if not (g >= b * 0.85 and (g >= r * 0.75 or r >= b * 1.25)):
                    continue  # Không gieo nhầm điểm lên trời xanh/tím.
                candidates, confidence, _ = p.predict(
                    point_coords=np.array([[px, py]]),
                    point_labels=np.array([1]),
                    multimask_output=True,
                )
                valid = [
                    j
                    for j, m in enumerate(candidates)
                    if 0.0003 < m.mean() < 0.30
                    and confidence[j] > 0.72
                    and rectangular(m) < 0.90
                ]
                if valid:
                    j = min(valid, key=lambda j: candidates[j].sum())
                    final |= candidates[j]
                    additions += 1
    if not settings.get("discard_initial", False):
        final |= core  # Không cắt bớt phần hoa cũ đã thấy rõ.
    polygon = settings.get("polygon")
    if polygon:
        allowed = np.zeros(final.shape, np.uint8)
        pts = np.array(
            [
                [round(x * (rgb.shape[1] - 1)), round(y * (rgb.shape[0] - 1))]
                for x, y in polygon
            ],
            np.int32,
        )
        cv2.fillPoly(allowed, [pts], 1)
        final &= allowed != 0
    qa = dict(
        method="mobile_sam_local_prompted",
        model_sha256=MODEL_SHA256,
        candidate_scores=scores.tolist(),
        candidate_areas=areas,
        initial_coverage=coverage,
        chosen=chosen,
        prompted_additions=additions,
        foreground_fraction=float(final.mean()),
        review_status="pending_visual_review",
        numeric_valid=bool(0.005 < final.mean() < 0.995),
    )
    return Image.fromarray(final.astype(np.uint8) * 255), qa


def refine_parts(image, base_alpha, settings, protected_alpha=None):
    """Sửa từng bộ phận bằng điểm/polygon/nét đã chỉ định trên ảnh gốc.

    Chỉ sao chép pixel nguồn qua mặt nạ; không vẽ thêm nội dung ảnh. Mỗi kết quả
    vẫn phải được xem lại và khóa mã băm PNG trước khi lưu vào kho.
    """
    import torch

    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    alpha = np.asarray(base_alpha.convert("L")).copy()
    traces = []
    if settings.get("crop_proposal"):
        proposal, native = propose_crop_mask(
            image, base_alpha, settings["crop_proposal"]
        )
        alpha = np.asarray(proposal).copy()
        traces.append(native)
    if settings.get("preserve_initial_alpha"):
        alpha = np.maximum(alpha, np.asarray(base_alpha.convert("L")))
    for region in settings.get("boost", []):
        allowed = np.zeros((h, w), np.uint8)
        pts = np.rint(np.asarray(region["polygon"]) * [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(allowed, [pts], 1)
        reference = (
            np.asarray(base_alpha.convert("L"))
            if region.get("use_initial_alpha")
            else alpha
        )
        selected = (allowed != 0) & (reference >= region.get("min_alpha", 8))
        alpha[selected] = 255
    if settings.get("parts"):
        p = predictor()
        with torch.inference_mode():
            p.set_image(rgb)
            for part in settings["parts"]:
                coords = np.asarray(part["points"]) * [w - 1, h - 1]
                box = part.get("box")
                if box is not None:
                    box = np.asarray(box) * [w - 1, h - 1, w - 1, h - 1]
                masks, scores, _ = p.predict(
                    point_coords=coords,
                    point_labels=np.asarray(part.get("labels", [1] * len(coords))),
                    box=box,
                    multimask_output=True,
                )
                selected = part["mask_index"]
                alpha[masks[selected]] = 255
                traces.append(dict(score=float(scores[selected]), mask_index=selected))
    for key, value in (("add", 255), ("clear", 0)):
        for polygon in settings.get(key, []):
            pts = np.rint(np.asarray(polygon) * [w - 1, h - 1]).astype(np.int32)
            cv2.fillPoly(alpha, [pts], value)
    if settings.get("color_add"):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        for region in settings["color_add"]:
            allowed = np.zeros((h, w), np.uint8)
            pts = np.rint(np.asarray(region["polygon"]) * [w - 1, h - 1]).astype(
                np.int32
            )
            cv2.fillPoly(allowed, [pts], 1)
            selected = (
                cv2.inRange(
                    hsv,
                    np.asarray(region["lower"], np.uint8),
                    np.asarray(region["upper"], np.uint8),
                )
                != 0
            )
            alpha[(allowed != 0) & selected] = 255
    for stroke in settings.get("strokes", []):
        pts = np.rint(np.asarray(stroke["points"]) * [w - 1, h - 1]).astype(np.int32)
        layer = np.zeros((h, w), np.uint8)
        cv2.polylines(layer, [pts], False, 255, stroke.get("width", 2), cv2.LINE_AA)
        alpha = np.maximum(alpha, layer)
    if settings.get("remove_small_components"):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (alpha > 64).astype(np.uint8), 8
        )
        for j in range(1, len(stats)):
            if stats[j, cv2.CC_STAT_AREA] < settings["remove_small_components"]:
                alpha[labels == j] = 0
    if settings.get("largest_component"):
        joined = cv2.morphologyEx(
            (alpha > 64).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
        if count > 1:
            retained = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            alpha[labels != retained] = 0
    if (
        protected_alpha is not None
        and not settings.get("discard_initial")
        and not settings.get("crop_proposal", {}).get("discard_initial")
    ):
        original = np.asarray(protected_alpha.convert("L"))
        alpha = np.maximum(
            alpha, np.where(original >= 200, original, 0).astype(np.uint8)
        )
    return Image.fromarray(alpha), dict(
        method="local_prompt_and_source_mask_edit",
        model_sha256=MODEL_SHA256 if traces else None,
        parts=traces,
        correction=settings,
        review_status="pending_visual_review",
        foreground_fraction=float((alpha >= 128).mean()),
    )


def propose_crop_mask(image, initial_alpha, settings, return_variants=False):
    """Đặt điểm vào phần alpha yếu và sửa trong ảnh thật thay vì viền mờ.

    Cả ba mức mặt nạ đều là ứng viên. Chỉ số chọn/union được lưu để có thể tái
    lập; điểm mô hình không thay việc xem ảnh gốc và kiểm từng bộ phận.
    """
    import torch

    image = image.convert("RGB")
    w, h = image.size
    bounds = np.asarray(settings.get("crop", [0, 0, 1, 1]), float)
    x1, y1, x2, y2 = np.rint(bounds * [w, h, w, h]).astype(int)
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError("Vùng ảnh thật không hợp lệ.")
    old = np.asarray(initial_alpha.convert("L"))
    if settings.get("points"):
        points = np.asarray(settings["points"]) * [w - 1, h - 1]
    else:
        core = old >= 200
        allowed = np.zeros(old.shape, bool)
        allowed[y1:y2, x1:x2] = True
        core &= allowed
        if not core.any():
            raise ValueError("Cần điểm chỉ định cho ảnh không có lõi mặt nạ.")
        distance = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(distance.argmax(), old.shape)
        points = [[x, y]]
        outside = cv2.dilate(core.astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
        weak = old.copy()
        weak[~(outside & allowed)] = 0
        if weak.max() > 2:
            yy, xx = np.unravel_index(weak.argmax(), old.shape)
            points.append([xx, yy])
        points = np.asarray(points)
    p = predictor()
    with torch.inference_mode():
        p.set_image(np.asarray(image.crop((x1, y1, x2, y2))))
        masks, scores, _ = p.predict(
            point_coords=points - [x1, y1],
            point_labels=np.asarray(settings.get("labels", [1] * len(points))),
            multimask_output=True,
        )
    native = dict(
        method="mobile_sam_local_real_photo_and_weak_alpha_prompts",
        model_sha256=MODEL_SHA256,
        crop=bounds.tolist(),
        global_points=points.tolist(),
        candidate_scores=scores.tolist(),
        review_status="pending_visual_review",
    )

    def assemble(chosen):
        final = np.zeros(old.shape, np.uint8)
        final[y1:y2, x1:x2] = np.any(masks[chosen], axis=0).astype(np.uint8) * 255
        if not settings.get("discard_initial"):
            final = np.maximum(final, np.where(old >= 200, old, 0).astype(np.uint8))
        return Image.fromarray(final), dict(
            native,
            chosen_indices=chosen,
            discard_initial=bool(settings.get("discard_initial")),
        )

    if return_variants:
        return [assemble([j]) for j in range(3)]
    return assemble(settings.get("union_indices", [settings.get("mask_index", 1)]))
