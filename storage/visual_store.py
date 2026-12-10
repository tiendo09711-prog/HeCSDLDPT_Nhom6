"""Immutable MySQL snapshots containing exactly four visual descriptors/image."""

from pathlib import Path
from time import perf_counter
import ast
import hashlib
import json
import numpy as np
from processing.visual_features import VISUAL_DIMENSIONS, MODEL_SPECS, extract_visual

BASE = Path(__file__).resolve().parents[1]


def extractor_signature(folder=BASE):
    # Băm các phép tính và thông số bộ trích, độc lập với định dạng mã.
    """Pixel-to-descriptor code; retrieval/UI changes cannot invalidate reuse."""
    selected = {
        "features.py": ["prepare"],
        "visual_features.py": [
            "unit_rows",
            "verify_encoder_file",
            "load_dino_weights",
            "load_siglip_weights",
            "image_views",
            "views",
            "prepare_image_batch",
            "extract_dino_features",
            "extract_siglip_features",
            "extract_visual",
        ],
    }
    parts = []
    for file, names in selected.items():
        tree = ast.parse((folder / "processing" / file).read_text(encoding="utf-8-sig"))
        for name in names:
            node = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == name
            )
            parts.append(ast.dump(node, include_attributes=False))
    for file in ("transformer.py", "dino.py", "siglip.py", "background_removal.py"):
        tree = ast.parse((folder / "processing" / file).read_text(encoding="utf-8-sig"))
        parts.append(ast.dump(tree, include_attributes=False))
    parts.append(json.dumps(MODEL_SPECS, sort_keys=True))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def upgrade_schema():
    # Áp dụng migration đặc trưng thị giác một lần, kiểm đúng instance MySQL của dự án.
    from storage.mysql_store import (
        connect,
        read_settings,
        ADMIN_SETTINGS,
        sql_time,
        server_identity,
    )

    file = BASE / "sql/003_visual_features.sql"
    raw = file.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    mid = "visual_features_20261202"
    with connect(read_settings(ADMIN_SETTINGS)) as c:
        identity = server_identity(c)
        if (
            identity["port"] not in (3306, 3307)
            or identity["database_name"] != "hecsdl_flowers"
        ):
            raise ValueError("Sai CSDL đích.")
        # Migration 003 áp dụng cho lược đồ cũ còn lưu đặc trưng theo vùng.
        if (
            c.execute("SHOW COLUMNS FROM feature_vector LIKE 'region_id'").fetchone()
            is None
        ):
            return dict(reused=True, migration_id=mid)
        done = c.execute(
            "SELECT source_sha256 FROM storage_migration WHERE migration_id=%s", (mid,)
        ).fetchone()
        if done:
            if done["source_sha256"] != sha:
                raise ValueError("Migration đã có nội dung khác.")
            return dict(reused=True, migration_id=mid)
        sql = "\n".join(
            line
            for line in raw.decode().splitlines()
            if not line.lstrip().startswith("--")
        )
        if "MariaDB" in identity["version"]:
            sql = sql.replace("DROP CHECK", "DROP CONSTRAINT")
        for statement in sql.split(";"):
            if statement.strip():
                c.execute(statement)
        c.execute(
            "INSERT INTO storage_migration VALUES(%s,%s,%s,%s,%s)",
            (
                mid,
                sha,
                "Ma_nguon/sql/003_visual_features.sql",
                json.dumps(
                    dict(additional_features=VISUAL_DIMENSIONS, retains_history=True)
                ),
                sql_time(),
            ),
        )
    return dict(applied=True, migration_id=mid, sha256=sha)


def reusable_descriptors(config, records, versions):
    # Kiểm bằng chứng tương đương theo từng cấu hình và mã băm từng vectơ.
    from storage.database import connect, decode_vector, digest, safe_path
    from storage.segmentation_store import encoder_config, encoder_versions

    settings = config["visual"]
    removal = settings["background_removal"]
    profile = "segmented" if removal["enabled"] else "original"
    evidence = settings.get("descriptor_reuse", {}).get(profile)
    if evidence is None:
        return {}
    raw = safe_path(evidence["path"], BASE / "data").read_bytes()
    if digest(raw) != evidence["sha256"]:
        raise ValueError("Tệp bằng chứng tái sử dụng sai SHA-256.")
    proof = json.loads(raw)
    sid = proof["source_snapshot"]
    if proof["extractor_signature"] != extractor_signature() or proof[
        "extraction_config"
    ] != dict(encoder_config(config), background_removal=removal):
        raise ValueError("Bằng chứng tái sử dụng khác bộ trích hiện tại.")
    expected_versions = encoder_versions(versions)
    if removal["enabled"]:
        expected_versions.update({k: versions[k] for k in ("rembg", "onnxruntime")})
    if proof["library_versions"] != expected_versions:
        raise ValueError("Thư viện trích xuất đã đổi.")
    with connect() as c:
        source = c.execute(
            "SELECT s.pipeline_id,p.config_sha256,p.code_sha256 FROM dataset_snapshot s JOIN pipeline_version p USING(pipeline_id) WHERE s.snapshot_id=%s",
            (sid,),
        ).fetchone()
        if source != proof["source_pipeline"]:
            raise ValueError("Không tìm được phiên nguồn đã kiểm.")
        found = c.execute(
            "SELECT f.*,SHA2(i.image_blob,256) AS image_sha256 FROM feature_vector f JOIN snapshot_member sm USING(image_id) JOIN image_asset i USING(image_id) WHERE sm.snapshot_id=%s",
            (sid,),
        ).fetchall()
    known = {r["image_id"]: r for r in records}
    result = {}
    for row in found:
        if row["kind"] not in VISUAL_DIMENSIONS or row["image_id"] not in known:
            continue
        iid = row["image_id"]
        record = known[iid]
        p = proof["images"].get(iid)
        if (
            p is None
            or p["sha256"] != record["sha256"]
            or row["image_sha256"] != record["sha256"]
        ):
            raise ValueError("Ảnh nguồn của vectơ đã đổi.")
        vector = decode_vector(row)
        if p["vectors"].get(row["kind"]) != digest(vector.tobytes()):
            raise ValueError("Vectơ nguồn khác bằng chứng đã kiểm.")
        result.setdefault(iid, {})[row["kind"]] = vector
    if any(set(v) != set(VISUAL_DIMENSIONS) for v in result.values()):
        raise ValueError("Thiếu vectơ nguồn.")
    return result


def ingest_visual(profile="original", progress=None, prepared=None):
    # Xây snapshot bất biến cho một cấu hình; kiểm xong toàn kho rồi ghi bằng giao dịch.
    from storage.database import (
        CONFIG,
        ROOT,
        ARTIFACTS,
        MANIFEST,
        connect,
        code_hash,
        libraries,
        dumps,
        digest,
        encode_vector,
        rel,
        load_gallery,
    )
    from storage.mysql_store import sql_time, audit_storage

    start = perf_counter()
    from processing.profiles import config_for_profile

    config = config_for_profile(profile)
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mh = digest(dumps(records).encode())
    ch = code_hash()
    cfg = dumps(config)
    versions = libraries()
    build = digest(dumps([mh, cfg, ch, versions]).encode())
    pid = "p_" + build[:16]
    sid = "s_" + digest((mh + pid).encode())[:16]
    blobs = {}
    for r in records:
        source = (ROOT / r["path"]).resolve()
        if not source.is_relative_to((ROOT / "Bo_Du_Lieu").resolve()):
            raise ValueError("Ảnh nằm ngoài kho.")
        data = source.read_bytes()
        if digest(data) != r["sha256"] or r["image_id"] != "im_" + r["sha256"][:12]:
            raise ValueError("Ảnh nguồn không khớp kiểm kê.")
        blobs[r["image_id"]] = data
    with connect() as c:
        exists = c.execute(
            "SELECT * FROM dataset_snapshot WHERE snapshot_id=%s", (sid,)
        ).fetchone()
        assets = {
            r["image_id"]: r
            for r in c.execute(
                "SELECT i.image_id,SHA2(i.image_blob,256) AS blob_sha256,l.folder_name FROM image_asset i JOIN flower_label l USING(label_id)"
            ).fetchall()
        }
    for r in records:
        old = assets.get(r["image_id"])
        if old and (
            old["blob_sha256"] != r["sha256"]
            or old["folder_name"] != r["label"]
        ):
            raise ValueError(
                "Ảnh hoặc metadata MySQL khác kiểm kê; không ghi đè lịch sử."
            )
    if exists:
        g = load_gallery(sid, profile=profile)
        if {r["image_id"] for r in g["rows"]} != set(blobs):
            raise ValueError("Thành viên phiên khác kiểm kê.")
        return dict(reused=True, **dict(exists), vectors=4 * len(records))
    reviewed = profile == "segmented" and config["visual"]["background_removal"].get(
        "gallery_revision"
    )
    if reviewed:
        from storage.segmentation_store import load_prepared, validate_prepared

        prepared = (
            prepared
            if prepared is not None
            else load_prepared(config, records, versions)
        )
        if set(prepared) != {r["image_id"] for r in records}:
            raise ValueError("Bản kiểm ảnh chưa đủ thành viên kho.")
        for record in records:
            validate_prepared(prepared[record["image_id"]], record, config, versions)
        reused = {}
    else:
        reused = reusable_descriptors(config, records, versions)
    # Cache chỉ dùng khi khớp toàn bộ code/cấu hình/thư viện của lần xây này.
    from storage.descriptor_cache import load_or_extract

    cache_folder = ARTIFACTS / "descriptor_cache" / build
    preprocessing_qa = {}
    cached = 0
    batches = []
    fresh = 0
    for index, r in enumerate(records, 1):
        iid = r["image_id"]
        if reviewed:
            vs = prepared[iid]["vectors"]
            preprocessing_qa[iid] = prepared[iid]["qa"]
            cached += 1
        elif iid in reused:
            vs = reused[iid]
        else:
            vs, qa, cache_hit = load_or_extract(
                blobs[iid], config, cache_folder / (iid + ".npz")
            )
            preprocessing_qa[iid] = qa
            cached += int(cache_hit)
            fresh += 1
        if set(vs) != set(VISUAL_DIMENSIONS):
            raise ValueError("Bộ trích phải trả đúng bốn vectơ.")
        for kind, value in vs.items():
            if (
                value.shape != (VISUAL_DIMENSIONS[kind],)
                or not np.isfinite(value).all()
                or not np.isclose(np.linalg.norm(value), 1, atol=1e-5)
            ):
                raise ValueError("Đặc trưng trích xuất không hợp lệ.")
        batches.append((r, vs))
        if progress is not None:
            progress(index, len(records), profile)
    scaler = dict(
        method="unit_L2_cosine_two_encoders_two_views",
        required_features=list(VISUAL_DIMENSIONS),
    )
    with connect() as c:
        c.execute(
            "INSERT INTO pipeline_version VALUES(%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                pid,
                build,
                cfg,
                digest(cfg.encode()),
                ch,
                dumps(versions),
                dumps(scaler),
                sql_time(),
            ),
        )
        for r, _ in batches:
            if r["image_id"] not in assets:
                label = c.execute(
                    "SELECT label_id FROM flower_label WHERE folder_name=%s",
                    (r["label"],),
                ).fetchone()
                if label is None:
                    c.execute(
                        "INSERT INTO flower_label(folder_name) VALUES(%s)",
                        (r["label"],),
                    )
                    label = c.execute(
                        "SELECT label_id FROM flower_label WHERE folder_name=%s",
                        (r["label"],),
                    ).fetchone()
                c.execute(
                    "INSERT INTO image_asset "
                    "(image_id,label_id,width,height,format,image_blob) "
                    "VALUES (%s,%s,%s,%s,%s,%s)",
                    (
                        r["image_id"],
                        label["label_id"],
                        r["width"],
                        r["height"],
                        r["format"],
                        blobs[r["image_id"]],
                    ),
                )
        if reviewed:
            from storage.segmentation_store import save_prepared

            save_prepared(c, prepared)
        preprocessing_ids = {
            row["image_id"]: row["preprocessing_id"]
            for row in c.execute("SELECT image_id,preprocessing_id FROM image_preprocessing")
        }
        for r, vs in batches:
            for kind, value in vs.items():
                c.execute(
                    "INSERT INTO feature_vector "
                    "(image_id,preprocessing_id,kind,dimension,`values`) "
                    "VALUES (%s,%s,%s,%s,%s)",
                    (
                        r["image_id"],
                        preprocessing_ids.get(r["image_id"]),
                        kind,
                        len(value),
                        encode_vector(value),
                    ),
                )
        c.execute(
            "INSERT INTO dataset_snapshot VALUES(%s,%s,%s,%s,%s,%s,%s)",
            (
                sid,
                mh,
                pid,
                len(records),
                0,
                "ready_technical_not_semantic_acceptance",
                sql_time(),
            ),
        )
        c.executemany(
            "INSERT INTO snapshot_member VALUES(%s,%s)",
            [(sid, r["image_id"]) for r in records],
        )
        if audit_storage(c)["integrity"] != "ok":
            raise ValueError("Kiểm toàn vẹn sau nhập kho không đạt.")
    load_gallery(sid, profile=profile)
    result = dict(
        snapshot_id=sid,
        pipeline_id=pid,
        build_key=build,
        images=len(records),
        vectors=4 * len(records),
        reused_images=len(reused),
        freshly_extracted_images=0 if reviewed else fresh - cached,
        cached_images=cached,
        preprocessing_qa=preprocessing_qa,
        historical_snapshots_preserved=True,
        elapsed_seconds=perf_counter() - start,
        code_sha256=ch,
        config_sha256=digest(cfg.encode()),
        library_versions=versions,
    )
    out = ARTIFACTS / "visual"
    out.mkdir(parents=True, exist_ok=True)
    (out / ("ingestion_" + profile + ".json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
