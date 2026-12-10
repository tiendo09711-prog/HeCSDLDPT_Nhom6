"""MySQL persistence and immutable versions for four visual descriptors only."""

from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
from functools import lru_cache
from time import perf_counter
import importlib.metadata
import json
import sys
import numpy as np
from processing.features import CONFIG, BASE
from processing.visual_features import (
    ENCODER_LIBRARIES,
    VISUAL_DIMENSIONS,
    verify_encoder_file,
)
from storage.mysql_store import connect, sql_time, audit_storage, server_identity

ROOT = BASE.parent
DATA = BASE / "data"
ARTIFACTS = BASE / "artifacts"
MANIFEST = ROOT / CONFIG["source_manifest"]

# Phiên ảnh gốc được xác định từ dataset_snapshot trong bản xuất CSDL.
# Hash cấu hình và mã xử lý được tính từ bản mã nguồn mới đã cung cấp.
ACTIVE = {'snapshot_id': 's_11560821c69a6616',
 'pipeline_id': 'p_85d52c5dbaae38cf',
 'eligible_count': 1041,
 'config_sha256': '67fd94e851060a9222b7921c3e747cb0017b71c143985044edb31456f78937c5',
 'processing_hashes': {'processing/features.py': '24b1221f93e3fdf1f55c5bbdcb9d73122cccafa3af8b9db9b49dabc24a311d06',
                       'processing/visual_features.py': '245b913670e45af5f456e30ca4b3c324774f23a35c981085f34c05201697aea4',
                       'processing/dino.py': 'cdb8471ffdc54475605919b8e19ef5f8250006485cced887b2c2f5ca2b4da8fe',
                       'processing/siglip.py': '8c2a5e3da38174cf9bc87876806310c5291d37a65165a9fb8310f270f23a4960',
                       'processing/transformer.py': '8cca330291b1845ffe01f01f10cb1a694cafb89d6f35c7e0bfb445d328e7862f',
                       'processing/background_removal.py': '48ffaf86235c1073dd13e23295dbc49926bbbad7105865a20226698c90fd72f4',
                       'processing/profiles.py': '3ed9f31965e7157f0a90f38c2987474b2218a7eb4443858e79675e3cab633fc8',
                       'search/retrieval.py': '112ecbc215752ba3337796ee4f17ca7fb7ecdd6009091a0282f78cb29519134f'}}



def json_default(value):
    # Chuyển thời gian MySQL sang JSON theo UTC.
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc).isoformat()
    raise TypeError("Không thể biểu diễn JSON: " + type(value).__name__)


def dumps(value):
    # JSON ổn định thứ tự khóa, không cho NaN; dùng chung cho lưu trữ và mã băm.
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=json_default,
    )


def digest(value):
    # Tạo SHA-256 cho byte ảnh, vectơ hoặc cấu hình.
    return sha256(value).hexdigest()


def now():
    # Thời điểm UTC để ghi dấu truy vấn.
    return datetime.now(timezone.utc).isoformat()


def rel(path):
    # Lưu đường dẫn tương đối để có thể chuyển workspace sang máy khác.
    return Path(path).relative_to(ROOT).as_posix()


def safe_path(relative, folder):
    # Chặn đường dẫn đi ra ngoài thư mục dữ liệu hoặc mô hình được phép.
    p = (ROOT / relative).resolve()
    if not p.is_relative_to(folder.resolve()):
        raise ValueError("Đường dẫn nằm ngoài thư mục cho phép.")
    return p


def code_hash():
    # Nhận diện mã xử lý của pipeline, phát hiện snapshot không còn khớp code.
    names = [
        "processing/features.py",
        "processing/visual_features.py",
        "processing/dino.py",
        "processing/siglip.py",
        "processing/transformer.py",
        "storage/visual_store.py",
        "storage/database.py",
        "search/retrieval.py",
        "storage/mysql_store.py",
        "sql/001_mysql_schema.sql",
        "sql/003_visual_features.sql",
        "config.json",
        "processing/__init__.py",
        "search/__init__.py",
        "storage/__init__.py",
        "processing/background_removal.py",
        "processing/profiles.py",
        "storage/descriptor_cache.py",
        "processing/mask_refinement.py",
        "processing/interactive_segmentation.py",
        "storage/segmentation_store.py",
        "sql/004_processed_images.sql",
        "sql/005_image_comparison.sql",
        "sql/006_feature_preprocessing_link.sql",
        "sql/007_preprocessing_ids.sql",
        "sql/008_asset_preprocessing_link.sql",
        "sql/009_simplify_image_preprocessing.sql",
        "sql/010_remove_preprocessing_metadata.sql",
        "sql/011_remove_preprocessing_mask.sql",
    ]
    # Git có thể đổi ký tự xuống dòng khi checkout trên Windows.
    files = [(BASE / name).read_bytes().replace(b"\r\n", b"\n") for name in names]
    return digest(
        b"".join(name.encode() + b"\0" + data for name, data in zip(names, files))
    )


@lru_cache(maxsize=1)
def libraries():
    # Ghi phiên thư viện và MySQL để kiểm tính tái lập của vectơ.
    with connect() as c:
        version = server_identity(c)["version"]
    names = [
        "opencv-python-headless",
        "PyMySQL",
        *ENCODER_LIBRARIES,
    ]
    # Luồng gốc vẫn dùng được khi máy chưa cài phần mở rộng tách nền.
    for optional in ("rembg", "onnxruntime"):
        try:
            importlib.metadata.version(optional)
        except importlib.metadata.PackageNotFoundError:
            continue
        names.append(optional)
    return {
        **{n: importlib.metadata.version(n) for n in names},
        "Python": sys.version.split()[0],
        "MySQL": version,
    }


def encode_vector(vector):
    # Chín chữ số có nghĩa đủ để đọc lại đúng từng giá trị float32.
    return json.dumps(
        [float(format(value, ".9g")) for value in np.asarray(vector, dtype="<f4")],
        allow_nan=False,
    )


def decode_vector(row):
    dimension = row["dimension"]
    if dimension != VISUAL_DIMENSIONS.get(row["kind"]):
        raise ValueError("Sai kiểu hoặc số chiều của đặc trưng thị giác.")
    if row.get("values") is not None:
        values = json.loads(row["values"])
        if (
            not isinstance(values, list)
            or len(values) != dimension
            or any(type(value) not in (int, float) for value in values)
        ):
            raise ValueError("Vectơ JSON phải là mảng số đúng số chiều.")
        a = np.asarray(values, dtype="<f4")
    else:
        # Các bản sao lưu cũ vẫn có thể đọc từ BLOB float32 little-endian.
        blob = row["values_blob"]
        if row.get("dtype", "<f4") != "<f4" or len(blob) != 4 * dimension:
            raise ValueError("BLOB vectơ sai kiểu hoặc độ dài.")
        if "vector_sha256" in row and digest(blob) != row["vector_sha256"]:
            raise ValueError("Mã băm vectơ trong bản sao lưu cũ không khớp.")
        a = np.frombuffer(blob, dtype="<f4").copy()
    if not np.isfinite(a).all() or not np.isclose(np.linalg.norm(a), 1, atol=1e-5):
        raise ValueError("Vectơ không hữu hạn hoặc chưa chuẩn hóa.")
    return a


def ingest(profile="original", progress=None):
    raise ValueError("Bản tinh giản chỉ tìm kiếm trên kho có sẵn; không nhập phiên mới.")


def load_gallery(
    snapshot_id=None, settings=None, allow_historical=False, profile="original"
):
    """Chỉ đọc phiên ảnh gốc đã được kiểm chứng khi tinh giản CSDL."""
    from processing.profiles import config_for_profile

    if profile != "original":
        raise ValueError("Chỉ hỗ trợ ảnh gốc.")
    if snapshot_id is not None and snapshot_id != ACTIVE["snapshot_id"]:
        raise ValueError("Chỉ hỗ trợ phiên ảnh gốc đã ghim.")
    config = config_for_profile("original")
    if digest(dumps(config).encode()) != ACTIVE["config_sha256"]:
        raise ValueError("Cấu hình tạo vectơ đã thay đổi.")
    # Kiểm riêng mã trích đặc trưng và truy hồi: bỏ phụ thuộc mã băm toàn bộ CSDL.
    for name, expected in ACTIVE["processing_hashes"].items():
        actual = digest((BASE / name).read_bytes().replace(b"\r\n", b"\n").strip(b"\n"))
        if actual != expected:
            raise ValueError("Mã xử lý đã thay đổi: " + name)
    # pipeline_version đã bị xóa, bản xuất mẫu không chứa metadata phiên này.
    # Ghi nhận phiên thư viện và mã chạy hiện tại, không giả định đó là bản lịch sử.
    versions = libraries()
    scaler = dict(
        method="unit_L2_cosine_two_encoders_two_views",
        required_features=list(VISUAL_DIMENSIONS),
    )
    for model in config["visual"]["models"]:
        verify_encoder_file(model)
    started = perf_counter()
    with connect(settings) as c:
        # Kho cố định: không đọc bảng snapshot đã bỏ. Giữ mã phiên cũ
        # trong kết quả để tương thích với app.py và search/retrieval.py.
        s = dict(
            snapshot_id=ACTIVE["snapshot_id"],
            pipeline_id=ACTIVE["pipeline_id"],
            eligible_count=ACTIVE["eligible_count"],
            region_count=0,
            manifest_sha256="e5ab4b1f0cca16bc96b6a04905d1cac01c14557958fcc2e6e296b33efa32224a",
            status="ready_technical_not_semantic_acceptance",
            created_at=datetime.fromisoformat("2026-12-10 06:54:29.160546"),
        )
        # Giữ cấu trúc kết quả mà search() đang dùng, không cần bảng pipeline_version.
        pipe = dict(
            pipeline_id=ACTIVE["pipeline_id"],
            config_sha256=ACTIVE["config_sha256"],
            code_sha256=code_hash(),
            library_versions_json=dumps(versions),
            scaler_json=dumps(scaler),
            historical_metadata_verified=False,
        )
        # Bản sao lưu trước 007 vẫn chứa các phiên vectơ lịch sử.
        legacy_pipeline = c.execute(
            "SHOW COLUMNS FROM feature_vector LIKE 'pipeline_id'"
        ).fetchone()
        pipeline_filter = " AND f.pipeline_id=%s" if legacy_pipeline else ""
        pipeline_args = (s["pipeline_id"],) if legacy_pipeline else None
        rows = c.execute(
            "SELECT i.image_id,i.label_id,i.width,i.height,i.format,l.folder_name "
            "FROM image_asset i JOIN flower_label l USING(label_id) "
            f"WHERE EXISTS (SELECT 1 FROM feature_vector f WHERE f.image_id=i.image_id{pipeline_filter}) "
            "ORDER BY i.image_id",
            pipeline_args,
        ).fetchall()
        if len(rows) != s["eligible_count"]:
            raise ValueError("Số ảnh có vectơ gốc không khớp 1041.")
        vectors = {r["image_id"]: {} for r in rows}
        vector_filter = " WHERE f.pipeline_id=%s" if legacy_pipeline else ""
        for row in c.execute(f"SELECT f.* FROM feature_vector f{vector_filter}", pipeline_args):
            if row["image_id"] not in vectors:
                raise ValueError("Vectơ không có ảnh tương ứng.")
            if row["kind"] in VISUAL_DIMENSIONS:
                vectors[row["image_id"]][row["kind"]] = decode_vector(row)
            else:
                raise ValueError(
                    "Phiên hiện tại chứa đặc trưng ngoài phương pháp duy nhất."
                )
        if any(set(v) != set(VISUAL_DIMENSIONS) for v in vectors.values()):
            raise ValueError("Thiếu một trong bốn vectơ thị giác.")
    return dict(
        snapshot=dict(s),
        pipeline=dict(pipe),
        rows=rows,
        vectors=vectors,
        numeric_ids=set(vectors),
        scaler=json.loads(pipe["scaler_json"]),
        config=config,
        load_ms=1000 * (perf_counter() - started),
    )


def save_query(data, rgb, alpha_mask, trace, folder):
    # Không lưu lịch sử MySQL; giữ nguyên việc xuất minh chứng ra tệp.
    from io import BytesIO
    from PIL import Image

    preview = BytesIO()
    Image.fromarray(rgb).save(preview, format="PNG")
    mask = BytesIO()
    # Nhánh gốc lưu vùng hợp lệ; U²-Net lưu alpha tiền cảnh dự đoán thực tế.
    Image.fromarray(alpha_mask).save(mask, format="PNG")
    try:
        folder.mkdir(parents=True, exist_ok=False)
        for name, blob in [
            ("original.bin", data),
            ("query.png", preview.getvalue()),
            ("mask.png", mask.getvalue()),
        ]:
            (folder / name).write_bytes(blob)
        (folder / "trace.json").write_text(dumps(trace), encoding="utf-8")
    except OSError:
        trace["export_warning"] = "Không ghi được bản xuất tệp."


def inspect():
    # Đọc kiểm toàn vẹn CSDL, bao gồm mã băm BLOB.
    with connect() as c:
        return audit_storage(c, verify_blobs=True)
