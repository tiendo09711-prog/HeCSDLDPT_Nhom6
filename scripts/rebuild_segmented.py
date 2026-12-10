"""Chuẩn bị và nhập bộ ảnh tách nền đã duyệt; không tự duyệt ảnh chưa kiểm."""

from pathlib import Path
from io import BytesIO
import argparse
import json
import hashlib
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from processing.features import BASE, CONFIG
from processing.profiles import config_for_profile
from processing.visual_features import encode_images
from storage.database import connect, dumps, digest, libraries, decode_vector
from storage.segmentation_store import encoder_config, encoder_versions, ensure_schema
from storage.visual_store import extractor_signature, ingest_visual


def png_bytes(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def read_vector_cache(path, identity):
    from processing.visual_features import VISUAL_DIMENSIONS

    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["identity"]) != identity:
                return None
            hashes = json.loads(str(archive["hashes"]))
            vectors = {kind: archive[kind].copy() for kind in VISUAL_DIMENSIONS}
        for kind, v in vectors.items():
            if (
                v.shape != (VISUAL_DIMENSIONS[kind],)
                or not np.isfinite(v).all()
                or not np.isclose(np.linalg.norm(v), 1, atol=1e-5)
                or digest(v.astype("<f4").tobytes()) != hashes[kind]
            ):
                return None
        return vectors
    except (OSError, ValueError, KeyError, BadZipFile):
        return None


def write_vector_cache(path, identity, vectors):
    hashes = {kind: digest(v.astype("<f4").tobytes()) for kind, v in vectors.items()}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, identity=identity, hashes=dumps(hashes), **vectors)
    tmp.replace(path)


def read_review(folder):
    rows = json.loads((folder / "ordered_images.json").read_text(encoding="utf-8"))
    decisions = json.loads((folder / "decisions.json").read_text(encoding="utf-8"))
    prepared = {}
    for n, row in enumerate(rows):
        d = decisions.get(str(n), {})
        if not d.get("reviewed") or d.get("choice") not in ("baseline", "candidate"):
            continue
        iid = row["image_id"]
        prefix = "baseline" if d["choice"] == "baseline" else "candidate"
        for part in ("foreground", "mask"):
            path = folder / (prefix + "_" + part) / (iid + ".png")
            if digest(path.read_bytes()) != d.get("reviewed_" + part + "_sha256"):
                raise ValueError(
                    f"Ảnh số {n} đã đổi hoặc chưa khóa byte PNG khi duyệt."
                )
        metadata = json.loads(
            (folder / "baseline_mask" / (iid + ".json")).read_text(encoding="utf-8")
        )
        if prefix == "baseline" and not metadata["qa"]["accepted"]:
            raise ValueError(
                f"Ảnh số {n} là fallback ảnh gốc; phải sửa trước khi duyệt tách nền."
            )
        if metadata["image_sha256"] != row["sha256"]:
            raise ValueError("Ảnh gốc của quyết định kiểm tra đã đổi.")
        foreground = Image.open(
            folder / (prefix + "_foreground") / (iid + ".png")
        ).convert("RGB")
        mask = Image.open(folder / (prefix + "_mask") / (iid + ".png")).convert("L")
        if foreground.size != mask.size:
            raise ValueError("Ảnh xử lý và mặt nạ không cùng kích thước.")
        x, y = metadata["metadata"]["offset"]
        canvas = Image.new("RGB", tuple(CONFIG["size"]), "white")
        alpha = Image.new("L", canvas.size, 0)
        canvas.paste(foreground, (x, y))
        alpha.paste(mask, (x, y))
        # PNG phải biểu diễn đúng phép ghép mặt nạ lên nền trắng.
        original = Image.open(folder / "original" / (iid + ".png")).convert("RGB")
        expected = Image.composite(
            original, Image.new("RGB", original.size, "white"), mask
        )
        if d["choice"] == "candidate" and not np.array_equal(foreground, expected):
            raise ValueError("Ảnh sau xử lý không khớp mặt nạ đã duyệt.")
        native_qa = (
            metadata["qa"]
            if prefix == "baseline"
            else json.loads(
                (folder / "candidate_mask" / (iid + ".json")).read_text(
                    encoding="utf-8"
                )
            )
        )
        qa = dict(
            native_qa,
            review_source="visual_original_mask_output_comparison",
            review_status="visually_accepted",
            decision=d,
            source_index=n,
        )
        prepared[iid] = dict(
            source_sha256=row["sha256"],
            foreground_blob=png_bytes(canvas),
            mask_blob=png_bytes(alpha),
            width=canvas.width,
            height=canvas.height,
            method=(
                "u2netp_retained_after_review"
                if prefix == "baseline"
                else native_qa["method"]
            ),
            review_status="visually_accepted",
            qa=qa,
            view_size=foreground.size,
            offset=(x, y),
            baseline=prefix == "baseline",
        )
        for key in ("foreground", "mask"):
            prepared[iid][key + "_sha256"] = digest(prepared[iid][key + "_blob"])
    return rows, prepared


def prepare_vectors(folder, prepared, config, versions):
    from processing.visual_features import VISUAL_DIMENSIONS

    baseline = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    source_pid = baseline["source_pipeline"]["pipeline_id"]
    with connect() as c:
        previous = {}
        for row in c.execute(
            "SELECT * FROM feature_vector WHERE pipeline_id=%s", (source_pid,)
        ):
            previous.setdefault(row["image_id"], {})[row["kind"]] = decode_vector(row)
    cache = folder / "vectors"
    cache.mkdir(exist_ok=True)
    signature = extractor_signature()
    settings_hash = digest(dumps(encoder_config(config)).encode())
    version_map = encoder_versions(versions)
    pending = []
    for iid, item in prepared.items():
        item.update(
            extractor_signature=signature,
            encoder_config_sha256=settings_hash,
            encoder_versions=version_map,
        )
        identity = digest(
            dumps(
                [item["foreground_sha256"], signature, settings_hash, version_map]
            ).encode()
        )
        path = cache / (iid + ".npz")
        cached = read_vector_cache(path, identity) if path.is_file() else None
        if cached is not None:
            item["vectors"] = cached
            continue
        if item["baseline"]:
            item["vectors"] = previous[iid]
            item["qa"][
                "vector_reuse"
            ] = "same_frozen_encoder_and_original_reviewed_segmentation"
            write_vector_cache(path, identity, item["vectors"])
        else:
            pending.append((iid, item, identity, path))
    for start in range(0, len(pending), 4):
        batch = pending[start : start + 4]
        images = []
        for iid, item, _, _ in batch:
            image = Image.open(BytesIO(item["foreground_blob"])).convert("RGB")
            x, y = item["offset"]
            w, h = item["view_size"]
            image = image.crop((x, y, x + w, y + h))
            images.extend(
                [
                    image,
                    image.crop(
                        (
                            round(w * 0.125),
                            round(h * 0.125),
                            round(w * 0.875),
                            round(h * 0.875),
                        )
                    ),
                ]
            )
        vectors = {name: encode_images(images, name) for name in ("dino", "siglip")}
        for j, (iid, item, identity, path) in enumerate(batch):
            item["vectors"] = {
                name + "_" + view: vectors[name][2 * j + k].copy()
                for name in vectors
                for k, view in enumerate(("full", "center"))
            }
            write_vector_cache(path, identity, item["vectors"])
        print(
            f"Reencoded corrected images {min(start+4,len(pending))}/{len(pending)}",
            flush=True,
        )
    for item in prepared.values():
        item["qa"]["vector_hashes"] = {
            kind: digest(v.astype("<f4").tobytes())
            for kind, v in item["vectors"].items()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review-folder",
        type=Path,
        default=BASE.parent / "Database_segmentation_review",
    )
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    folder = args.review_folder.resolve()
    rows, prepared = read_review(folder)
    print(f"Reviewed: {len(prepared)}/{len(rows)}", flush=True)
    if args.publish and len(prepared) != len(rows):
        raise ValueError("Chưa kiểm đủ ảnh; không xuất bản bộ dữ liệu thiếu kiểm tra.")
    revision = digest(
        dumps(
            [
                [
                    iid,
                    item["source_sha256"],
                    item["foreground_sha256"],
                    item["mask_sha256"],
                    item["method"],
                ]
                for iid, item in sorted(prepared.items())
            ]
        ).encode()
    )
    config = config_for_profile("segmented")
    versions = libraries()
    prepare_vectors(folder, prepared, config, versions)
    if not args.publish:
        return
    new_config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    new_config["visual"]["reviewed_gallery_revision"] = revision
    (BASE / "config.json").write_text(
        json.dumps(new_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    CONFIG.clear()
    CONFIG.update(new_config)
    config = config_for_profile("segmented")
    for item in prepared.values():
        item["qa"]["gallery_revision"] = revision
    ensure_schema()
    original = ingest_visual("original")
    result = ingest_visual("segmented", prepared=prepared)
    (folder / "published.json").write_text(
        dumps(dict(original=original, segmented=result, revision=revision)),
        encoding="utf-8",
    )
    print(
        dumps(
            dict(
                snapshot_id=result["snapshot_id"],
                images=result["images"],
                revision=revision,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
