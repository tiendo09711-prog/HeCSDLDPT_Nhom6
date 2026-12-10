"""Lưu ảnh tách nền, mặt nạ và bằng chứng kiểm tra cùng phiên vectơ trong MySQL."""

from io import BytesIO
import json

import numpy as np
from PIL import Image


def encoder_config(config):
    visual = config["visual"]
    return {
        k: visual[k] for k in ("models", "input_sizes", "center_fraction", "multi_view")
    } | {"size": config["size"]}


def encoder_versions(versions):
    return {
        k: versions[k]
        for k in (
            "Python",
            "Pillow",
            "numpy",
            "torch",
            "torchvision",
            "timm",
            "safetensors",
        )
    }


def ensure_schema():
    for file, migration in (
        ("004_processed_images.sql", "processed_images_20261210"),
        ("005_image_comparison.sql", "image_comparison_20261210"),
    ):
        apply_migration(file, migration)


def apply_migration(filename, migration):
    from processing.features import BASE
    from storage.mysql_store import ADMIN_SETTINGS, connect, read_settings, sql_time
    from storage.database import digest, dumps

    path = BASE / "sql" / filename
    raw = path.read_bytes()
    signature = digest(raw)
    with connect(read_settings(ADMIN_SETTINGS)) as c:
        found = c.execute(
            "SELECT source_sha256 FROM storage_migration WHERE migration_id=%s",
            (migration,),
        ).fetchone()
        if found:
            if found["source_sha256"] != signature:
                raise ValueError("Migration ảnh xử lý đã có nội dung khác.")
            return
        sql = "\n".join(
            line
            for line in raw.decode("utf-8").splitlines()
            if not line.lstrip().startswith("--")
        )
        for statement in sql.split(";"):
            if statement.strip():
                c.execute(statement)
        c.execute(
            "INSERT INTO storage_migration VALUES(%s,%s,%s,%s,%s)",
            (
                migration,
                signature,
                "Ma_nguon/sql/" + filename,
                dumps({"table": "image_preprocessing"}),
                sql_time(),
            ),
        )


def validate_prepared(item, source, config, versions):
    """Không dùng ảnh/vectơ cache nếu khác nguồn, byte PNG, bộ trích hoặc thư viện."""
    from storage.database import digest, dumps
    from storage.visual_store import extractor_signature
    from processing.visual_features import VISUAL_DIMENSIONS

    if (
        item.get("review_status") != "visually_accepted"
        or item["qa"].get("review_status") != "visually_accepted"
    ):
        raise ValueError("Ảnh tách nền chưa được kiểm tra trực quan.")
    if item["source_sha256"] != source["sha256"]:
        raise ValueError("Ảnh tách nền không khớp ảnh gốc.")
    if item["extractor_signature"] != extractor_signature():
        raise ValueError("Bộ mã hóa khác bằng chứng của ảnh tách nền.")
    if item["encoder_config_sha256"] != digest(dumps(encoder_config(config)).encode()):
        raise ValueError("Thông số mã hóa ảnh tách nền đã thay đổi.")
    if item["encoder_versions"] != encoder_versions(versions):
        raise ValueError("Thư viện mã hóa ảnh tách nền đã thay đổi.")
    for key in ("foreground", "mask"):
        blob = item[key + "_blob"]
        if digest(blob) != item[key + "_sha256"]:
            raise ValueError("PNG ảnh/mặt nạ tách nền sai mã băm.")
        with Image.open(BytesIO(blob)) as im:
            if (
                im.format != "PNG"
                or list(im.size) != config["size"]
                or im.size != (item["width"], item["height"])
                or im.mode != ("RGB" if key == "foreground" else "L")
            ):
                raise ValueError("Ảnh xử lý phải là PNG đúng kích thước tiền xử lý.")
            im.load()
    vectors = item["vectors"]
    if set(vectors) != set(VISUAL_DIMENSIONS):
        raise ValueError("Ảnh tách nền thiếu vectơ.")
    for kind, vector in vectors.items():
        if (
            vector.shape != (VISUAL_DIMENSIONS[kind],)
            or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1, atol=1e-5)
        ):
            raise ValueError("Vectơ ảnh tách nền không hợp lệ.")
        if digest(vector.astype("<f4").tobytes()) != item["qa"]["vector_hashes"][kind]:
            raise ValueError("Vectơ không khớp bằng chứng ảnh tách nền.")
    if (
        item["qa"].get("gallery_revision")
        != config["visual"]["background_removal"]["gallery_revision"]
    ):
        raise ValueError("Ảnh xử lý không thuộc bản kiểm tra hiện tại.")
    return item


def load_prepared(config, records, versions):
    """Nhập lại lấy ảnh/vectơ đã kiểm từ CSDL; không chạy lại mặt nạ đã sửa."""
    from storage.database import connect, digest, dumps, decode_vector

    with connect() as c:
        pipeline = c.execute(
            "SELECT pipeline_id FROM pipeline_version WHERE config_sha256=%s ORDER BY created_at DESC LIMIT 1",
            (digest(dumps(config).encode()),),
        ).fetchone()
        if not pipeline:
            raise ValueError(
                "Chưa có ảnh tách nền đã kiểm; chạy bước kiểm ảnh trước khi nhập phiên này."
            )
        pid = pipeline["pipeline_id"]
        rows = c.execute(
            "SELECT * FROM image_preprocessing WHERE pipeline_id=%s", (pid,)
        ).fetchall()
        vectors = {}
        for row in c.execute(
            "SELECT * FROM feature_vector WHERE pipeline_id=%s", (pid,)
        ):
            vectors.setdefault(row["image_id"], {})[row["kind"]] = decode_vector(row)
    known = {r["image_id"]: r for r in records}
    result = {}
    for row in rows:
        iid = row["image_id"]
        if iid in known:
            item = dict(
                row,
                vectors=vectors[iid],
                qa=json.loads(row["qa_json"]),
                encoder_versions=json.loads(row["encoder_versions_json"]),
            )
            result[iid] = validate_prepared(item, known[iid], config, versions)
    if set(result) != set(known):
        raise ValueError(
            "Có ảnh mới chưa được kiểm mặt nạ; không tự thay ảnh đã kiểm bằng U²-Net."
        )
    return result


def save_prepared(session, pipeline_id, prepared):
    from storage.database import dumps
    from storage.mysql_store import sql_time

    columns = (
        "image_id",
        "pipeline_id",
        "source_sha256",
        "foreground_blob",
        "mask_blob",
        "foreground_sha256",
        "mask_sha256",
        "width",
        "height",
        "method",
        "review_status",
        "qa_json",
        "extractor_signature",
        "encoder_config_sha256",
        "encoder_versions_json",
        "created_at",
    )
    values = []
    for iid, row in prepared.items():
        values.append(
            (
                iid,
                pipeline_id,
                row["source_sha256"],
                row["foreground_blob"],
                row["mask_blob"],
                row["foreground_sha256"],
                row["mask_sha256"],
                row["width"],
                row["height"],
                row["method"],
                row["review_status"],
                dumps(row["qa"]),
                row["extractor_signature"],
                row["encoder_config_sha256"],
                dumps(row["encoder_versions"]),
                sql_time(),
            )
        )
    session.executemany(
        "INSERT INTO image_preprocessing ("
        + ",".join(columns)
        + ") VALUES ("
        + ",".join(["%s"] * len(columns))
        + ")",
        values,
    )
