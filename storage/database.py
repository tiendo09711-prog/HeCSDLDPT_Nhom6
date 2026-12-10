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


def decode_vector(row):
    # Kiểm kiểu, số chiều, độ dài, hash và chuẩn L2 trước khi dùng BLOB vectơ.
    if row["dtype"] != "<f4" or row["dimension"] != VISUAL_DIMENSIONS.get(row["kind"]):
        raise ValueError("Sai kiểu hoặc số chiều của đặc trưng thị giác.")
    blob = row["values_blob"]
    if len(blob) != 4 * row["dimension"] or digest(blob) != row["vector_sha256"]:
        raise ValueError("BLOB sai độ dài hoặc mã băm.")
    a = np.frombuffer(blob, dtype="<f4").copy()
    if not np.isfinite(a).all() or not np.isclose(np.linalg.norm(a), 1, atol=1e-5):
        raise ValueError("Vectơ không hữu hạn hoặc chưa chuẩn hóa.")
    return a


def ingest(profile="original", progress=None):
    # Điểm vào nhập kho, chuyển việc xây snapshot sang visual_store.
    from storage.visual_store import ingest_visual

    return ingest_visual(profile=profile, progress=progress)


def load_gallery(
    snapshot_id=None, settings=None, allow_historical=False, profile="original"
):
    """Chọn snapshot đúng cấu hình; không trộn vectơ gốc với vectơ đã tách nền."""
    from processing.profiles import config_for_profile

    expected_config = config_for_profile(profile)
    started = perf_counter()
    with connect(settings) as c:
        s = c.execute(
            "SELECT * FROM dataset_snapshot "
            + (
                "WHERE snapshot_id=%s"
                if snapshot_id
                else "WHERE pipeline_id IN (SELECT pipeline_id FROM pipeline_version WHERE config_sha256=%s AND code_sha256=%s) ORDER BY created_at DESC,snapshot_id DESC LIMIT 1"
            ),
            (
                (snapshot_id,)
                if snapshot_id
                else (digest(dumps(expected_config).encode()), code_hash())
            ),
        ).fetchone()
        if s is None or not s["status"].startswith("ready_technical"):
            raise ValueError(
                f"Chưa có kho phù hợp. Chạy: cli.py ingest --profile {profile}"
            )
        pipe = c.execute(
            "SELECT * FROM pipeline_version WHERE pipeline_id=%s", (s["pipeline_id"],)
        ).fetchone()
        if not allow_historical and pipe["code_sha256"] != code_hash():
            raise ValueError("Mã xử lý đã đổi; cần nhập kho phiên mới trước truy vấn.")
        config = json.loads(pipe["config_json"])
        if not allow_historical:
            if (
                config != expected_config
                or digest(dumps(config).encode()) != pipe["config_sha256"]
            ):
                raise ValueError("Cấu hình khác phiên CSDL.")
            recorded = json.loads(pipe["library_versions_json"])
            for name in (*ENCODER_LIBRARIES, "opencv-python-headless"):
                if importlib.metadata.version(name) != recorded.get(name):
                    raise ValueError("Phiên thư viện đã đổi: " + name)
            if sys.version.split()[0] != recorded.get("Python"):
                raise ValueError("Phiên Python đã đổi.")
            for model in config["visual"]["models"]:
                verify_encoder_file(model)
        rows = c.execute(
            "SELECT i.image_id,i.label_id,i.relative_path,i.sha256,i.width,i.height,i.format,i.qa_status,i.source_status,i.duplicate_group_id,l.folder_name FROM snapshot_member sm JOIN image_asset i USING(image_id) JOIN flower_label l USING(label_id) WHERE sm.snapshot_id=%s ORDER BY i.image_id",
            (s["snapshot_id"],),
        ).fetchall()
        if len(rows) != s["eligible_count"]:
            raise ValueError("Số thành viên phiên dữ liệu không khớp.")
        vectors = {r["image_id"]: {} for r in rows}
        for row in c.execute(
            "SELECT f.* FROM feature_vector f JOIN snapshot_member sm USING(image_id) WHERE sm.snapshot_id=%s AND f.pipeline_id=%s",
            (s["snapshot_id"], s["pipeline_id"]),
        ):
            if row["kind"] in VISUAL_DIMENSIONS:
                vectors[row["image_id"]][row["kind"]] = decode_vector(row)
            elif not allow_historical:
                raise ValueError(
                    "Phiên hiện tại chứa đặc trưng ngoài phương pháp duy nhất."
                )
        if any(set(v) != set(VISUAL_DIMENSIONS) for v in vectors.values()):
            raise ValueError("Thiếu một trong bốn vectơ thị giác.")
        if not allow_historical:
            removal = config["visual"].get("background_removal", {})
            if removal.get("gallery_revision"):
                stored = c.execute(
                    "SELECT p.image_id,p.source_sha256,i.sha256 FROM image_preprocessing p JOIN image_asset i USING(image_id) WHERE p.pipeline_id=%s",
                    (pipe["pipeline_id"],),
                ).fetchall()
                if {r["image_id"] for r in stored} != set(vectors) or any(
                    r["source_sha256"] != r["sha256"] for r in stored
                ):
                    raise ValueError(
                        "Thiếu ảnh tách nền hoặc ảnh gốc không khớp phiên vectơ."
                    )
            if removal.get("enabled", False):
                from processing.background_removal import verify_model

                verify_model(expected_sha256=removal["sha256"], model=removal["model"])
                for name in ("rembg", "onnxruntime"):
                    if importlib.metadata.version(name) != recorded.get(name):
                        raise ValueError(
                            "Phiên thư viện tách nền đã đổi; cần nhập kho lại."
                        )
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
    # Ghi lịch sử bằng một giao dịch MySQL rồi xuất minh chứng ra tệp.
    from io import BytesIO
    from PIL import Image

    qid = trace["query_id"]
    sha = trace["query_sha256"]
    hits = trace["results"]
    weights = trace["weights"]
    excluded = trace["excluded_ids"]
    timings = trace["timings_ms"]
    preview = BytesIO()
    Image.fromarray(rgb).save(preview, format="PNG")
    mask = BytesIO()
    # Nhánh gốc lưu vùng hợp lệ; U²-Net lưu alpha tiền cảnh dự đoán thực tế.
    Image.fromarray(alpha_mask).save(mask, format="PNG")
    with connect() as c:
        c.execute(
            "INSERT INTO query_run VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                qid,
                trace["snapshot_id"],
                trace["pipeline_id"],
                sha,
                rel(folder / "original.bin"),
                "E1",
                dumps(weights),
                trace["trace_path"],
                trace["candidate_count"],
                dumps(excluded),
                dumps(timings),
                sql_time(),
                data,
                preview.getvalue(),
                mask.getvalue(),
                dumps(trace),
            ),
        )
        c.executemany(
            "INSERT INTO query_hit VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            [
                (
                    qid,
                    h["rank"],
                    h["image_id"],
                    None,
                    None,
                    None,
                    h["distance_total"],
                    h["similarity"],
                    trace["snapshot_id"],
                )
                for h in hits
            ],
        )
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
        trace["export_warning"] = "Đã lưu trong MySQL; không ghi được bản xuất tệp."


def inspect():
    # Đọc kiểm toàn vẹn CSDL, bao gồm mã băm BLOB.
    with connect() as c:
        return audit_storage(c, verify_blobs=True)
