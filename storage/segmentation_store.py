"""Lưu ảnh tách nền, mặt nạ và bằng chứng kiểm tra cùng phiên vectơ trong MySQL."""

from io import BytesIO
import json

import numpy as np
from PIL import Image
from processing.visual_features import ENCODER_LIBRARIES


def encoder_config(config):
    visual = config["visual"]
    return {
        k: visual[k] for k in ("models", "input_sizes", "center_fraction", "multi_view")
    } | {"size": config["size"]}


def encoder_versions(versions):
    return {k: versions[k] for k in ("Python", *ENCODER_LIBRARIES)}


def ensure_schema():
    for file, migration in (
        ("004_processed_images.sql", "processed_images_20261210"),
        ("005_image_comparison.sql", "image_comparison_20261210"),
        ("006_feature_preprocessing_link.sql", "feature_preprocessing_link_20261211"),
        ("007_preprocessing_ids.sql", "preprocessing_ids_20261211"),
        ("008_asset_preprocessing_link.sql", "asset_preprocessing_link_20261211"),
        ("009_simplify_image_preprocessing.sql", "simplify_image_preprocessing_20261211"),
        ("010_remove_preprocessing_metadata.sql", "remove_preprocessing_metadata_20261211"),
        ("011_remove_preprocessing_mask.sql", "remove_preprocessing_mask_20261211"),
    ):
        apply_migration(file, migration)


def apply_migration(filename, migration):
    from processing.features import BASE
    from storage.mysql_store import ADMIN_SETTINGS, connect, read_settings, sql_time
    from storage.database import digest, dumps

    path = BASE / "sql" / filename
    links_preprocessing = filename == "006_feature_preprocessing_link.sql"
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
        statements = [s.strip() for s in sql.split(";") if s.strip()]
        if links_preprocessing and c.execute(
            "SELECT 1 FROM information_schema.REFERENTIAL_CONSTRAINTS "
            "WHERE CONSTRAINT_SCHEMA=DATABASE() AND TABLE_NAME='feature_vector' "
            "AND CONSTRAINT_NAME='fk_feature_preprocessing'"
        ).fetchone():
            # ALTER TABLE commits separately from the backfill and migration record.
            statements = statements[1:]
        if filename == "011_remove_preprocessing_mask.sql" and not c.execute(
            "SELECT 1 FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() "
            "AND TABLE_NAME='image_segmentation_comparison' AND COLUMN_NAME='alpha_mask'"
        ).fetchone():
            # Preserve the existing two-column image display, including PNG links.
            statements = statements[1:]
        if filename in (
            "007_preprocessing_ids.sql",
            "008_asset_preprocessing_link.sql",
            "009_simplify_image_preprocessing.sql",
            "010_remove_preprocessing_metadata.sql",
            "011_remove_preprocessing_mask.sql",
        ):
            migrate_preprocessing_schema(c, statements)
        else:
            for statement in statements:
                c.execute(statement)
        table = {
            "006_feature_preprocessing_link.sql": "feature_vector",
            "008_asset_preprocessing_link.sql": "image_asset",
        }.get(filename, "image_preprocessing")
        c.execute(
            "INSERT INTO storage_migration VALUES(%s,%s,%s,%s,%s)",
            (
                migration,
                signature,
                "Ma_nguon/sql/" + filename,
                dumps({"table": table}),
                sql_time(),
            ),
        )


def migrate_preprocessing_schema(session, statements):
    # Mỗi ALTER tự commit. Kiểm tra lược đồ để có thể tiếp tục sau khi gián đoạn.
    for statement in statements:
        if statement.startswith("ALTER TABLE"):
            table = statement.split()[2]
            columns = {row["Field"] for row in session.execute(f"SHOW COLUMNS FROM {table}")}
            if "ADD COLUMN preprocessing_id" in statement and "preprocessing_id" in columns:
                continue
            if "DROP COLUMN pipeline_id" in statement and "pipeline_id" not in columns:
                continue
            if "DROP COLUMN source_sha256" in statement and "source_sha256" not in columns:
                continue
            if (
                "DROP COLUMN encoder_versions_json" in statement
                and "encoder_versions_json" not in columns
            ):
                continue
            if "DROP COLUMN mask_blob" in statement and "mask_blob" not in columns:
                continue
        session.execute(statement)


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
    from storage.database import connect, decode_vector

    with connect() as c:
        columns = c.execute("SHOW COLUMNS FROM image_preprocessing LIKE 'qa_json'")
        if columns.fetchone() is None:
            raise ValueError("Cần cung cấp dữ liệu ảnh tách nền đã duyệt để nhập phiên mới.")
        rows = c.execute("SELECT * FROM image_preprocessing").fetchall()
        vectors = {}
        for row in c.execute(
            "SELECT f.* FROM feature_vector f JOIN image_preprocessing p "
            "ON p.preprocessing_id=f.preprocessing_id AND p.image_id=f.image_id"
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


def save_prepared(session, prepared):
    columns = (
        "image_id",
        "foreground_blob",
        "width",
        "height",
    )
    values = []
    for iid, row in prepared.items():
        values.append(
            (
                iid,
                row["foreground_blob"],
                row["width"],
                row["height"],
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
