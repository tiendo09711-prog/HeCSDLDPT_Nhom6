"""MySQL-only runtime storage. The SQLite file is read only by the migration tool."""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import re
import pymysql

BASE = Path(__file__).resolve().parents[1]
PRIVATE = BASE / ".local"
APP_SETTINGS = PRIVATE / "mysql_app.json"
ADMIN_SETTINGS = PRIVATE / "mysql_admin.json"
SCHEMA_PATH = BASE / "sql" / "001_mysql_schema.sql"
TABLES = (
    "flower_label",
    "image_asset",
    "pipeline_version",
    "image_region",
    "feature_vector",
    "dataset_snapshot",
    "snapshot_member",
    "query_run",
    "query_hit",
    "storage_migration",
    "image_preprocessing",
)


def read_settings(path=None):
    # Đọc cấu hình riêng tư và kiểm cổng/schema thuộc phạm vi dự án.
    p = Path(path or os.environ.get("HECSDL_DB_CONFIG", APP_SETTINGS))
    if not p.exists():
        raise RuntimeError(
            "Chưa cấu hình MySQL. Chạy python -m scripts.mysql_admin setup rồi cli.py ingest."
        )
    settings = json.loads(p.read_text(encoding="utf-8"))
    if settings.get("host") != "127.0.0.1" or settings.get("port") not in (3306, 3307):
        raise ValueError(
            "CSDL của đề tài chỉ được kết nối local tại cổng 3306 hoặc 3307."
        )
    if not re.fullmatch(r"hecsdl_[a-z0-9_]+", settings.get("database", "")):
        raise ValueError("Tên CSDL phải thuộc phạm vi hecsdl_*.")
    return settings


def raw_connection(settings, with_database=True):
    # Mở kết nối MySQL không autocommit để nghiệp vụ chủ động giao dịch.
    args = {k: settings[k] for k in ("host", "port", "user", "password")}
    if args["host"] != "127.0.0.1" or args["port"] not in (3306, 3307):
        raise ValueError("Không kết nối máy chủ ngoài CSDL local đã cấu hình.")
    if with_database:
        args["database"] = settings["database"]
    return pymysql.connect(
        **args,
        charset="utf8mb4",
        autocommit=False,
        connect_timeout=5,
        read_timeout=120,
        write_timeout=120,
        cursorclass=pymysql.cursors.DictCursor,
    )


class Result:
    def __init__(self, rows, rowcount, lastrowid):
        self.rows = rows
        self.rowcount = rowcount
        self.lastrowid = lastrowid
        self.position = 0

    def fetchone(self):
        # Lấy một hàng từ kết quả đã đọc trong bộ nhớ.
        if self.position == len(self.rows):
            return None
        row = self.rows[self.position]
        self.position += 1
        return row

    def fetchall(self):
        # Lấy các hàng còn lại của kết quả.
        result = self.rows[self.position :]
        self.position = len(self.rows)
        return result

    def __iter__(self):
        return iter(self.fetchall())


class Session:
    def __init__(self, settings=None):
        self.connection = raw_connection(settings or read_settings())

    def execute(self, sql, params=None):
        # Thực thi SQL có tham số và đóng cursor ngay sau khi đọc kết quả.
        with self.connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = list(cursor.fetchall()) if cursor.description else []
            return Result(rows, cursor.rowcount, cursor.lastrowid)

    def executemany(self, sql, params):
        # Ghi nhiều bản ghi cùng câu lệnh có tham số.
        with self.connection.cursor() as cursor:
            cursor.executemany(sql, params)
            return Result([], cursor.rowcount, cursor.lastrowid)

    def __enter__(self):
        return self

    def __exit__(self, typ, value, traceback):
        # Thành công thì commit, có lỗi thì rollback; luôn đóng kết nối.
        try:
            if typ is None:
                self.connection.commit()
            elif self.connection.open:
                self.connection.rollback()
        finally:
            self.connection.close()


def connect(settings=None):
    # Tạo session dùng được với khối with để tự quản lý giao dịch.
    return Session(settings)


def sql_time():
    # Đổi UTC sang datetime không timezone theo cách lưu thời gian của schema.
    return datetime.now(timezone.utc).replace(tzinfo=None)


def apply_schema(settings):
    # The checked-in schema has no stored programs or embedded semicolons.
    # Tạo lược đồ từ SQL đã kiểm, không phân tích SQL nhập từ người dùng.
    sql = "\n".join(
        line
        for line in SCHEMA_PATH.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    )
    with connect(settings) as session:
        for statement in sql.split(";"):
            if statement.strip():
                session.execute(statement)


def server_identity(session):
    # Đọc phiên server, cổng và schema để xác nhận đúng instance.
    return session.execute(
        "SELECT VERSION() AS version, @@port AS port, "
        "@@datadir AS datadir, DATABASE() AS database_name, "
        "CURRENT_USER() AS account, @@foreign_key_checks AS foreign_keys"
    ).fetchone()


def audit_storage(session, verify_blobs=False):
    # Kiểm khóa ngoại, liên kết snapshot/pipeline và tùy chọn mã băm BLOB.
    """Check referential invariants as well as engine health; no PRAGMA emulation."""
    identity = server_identity(session)
    checks = {
        # Referenced keys are NOT NULL. Materialized key sets also avoid slow
        # repeated BLOB-table joins on MariaDB 10.4.
        "snapshot_members": "SELECT COUNT(*) AS n FROM snapshot_member WHERE snapshot_id NOT IN (SELECT snapshot_id FROM dataset_snapshot) OR image_id NOT IN (SELECT image_id FROM image_asset)",
        "region_links": "SELECT COUNT(*) AS n FROM image_region WHERE image_id NOT IN (SELECT image_id FROM image_asset) OR pipeline_id NOT IN (SELECT pipeline_id FROM pipeline_version)",
        "feature_links": "SELECT COUNT(*) AS n FROM feature_vector WHERE image_id NOT IN (SELECT image_id FROM image_asset) OR pipeline_id NOT IN (SELECT pipeline_id FROM pipeline_version)",
        "feature_region": "SELECT COUNT(*) AS n FROM feature_vector WHERE (kind IN ('color_global','dino_full','dino_center','siglip_full','siglip_center') AND region_id IS NOT NULL) OR (kind NOT IN ('color_global','dino_full','dino_center','siglip_full','siglip_center') AND (region_id IS NULL OR (region_id,image_id,pipeline_id) NOT IN (SELECT region_id,image_id,pipeline_id FROM image_region)))",
        "query_pipeline": "SELECT COUNT(*) AS n FROM query_run WHERE (snapshot_id,pipeline_id) NOT IN (SELECT snapshot_id,pipeline_id FROM dataset_snapshot)",
        "hit_membership": "SELECT COUNT(*) AS n FROM query_hit WHERE (query_id,snapshot_id) NOT IN (SELECT query_id,snapshot_id FROM query_run) OR (snapshot_id,image_id) NOT IN (SELECT snapshot_id,image_id FROM snapshot_member)",
        "query_five_hits": "SELECT COUNT(*) AS n FROM (SELECT q.query_id FROM query_run q LEFT JOIN query_hit h USING(query_id) GROUP BY q.query_id HAVING COUNT(h.image_id)<>5) AS incomplete",
        "vector_size": "SELECT COUNT(*) AS n FROM feature_vector WHERE OCTET_LENGTH(values_blob)<>4*dimension",
        "preprocessing_links": "SELECT COUNT(*) AS n FROM image_preprocessing WHERE image_id NOT IN (SELECT image_id FROM image_asset) OR pipeline_id NOT IN (SELECT pipeline_id FROM pipeline_version)",
        "preprocessing_sources": "SELECT COUNT(*) AS n FROM image_preprocessing p JOIN image_asset i USING(image_id) WHERE p.source_sha256<>i.sha256",
        "preprocessing_vectors": "SELECT COUNT(*) AS n FROM (SELECT p.image_id,p.pipeline_id FROM image_preprocessing p LEFT JOIN feature_vector f ON f.image_id=p.image_id AND f.pipeline_id=p.pipeline_id GROUP BY p.image_id,p.pipeline_id HAVING COUNT(f.kind)<>4) AS incomplete",
    }
    has_processed = (
        session.execute(
            "SELECT COUNT(*) AS n FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name='image_preprocessing'"
        ).fetchone()["n"]
        != 0
    )
    if not has_processed:
        for name in (
            "preprocessing_links",
            "preprocessing_sources",
            "preprocessing_vectors",
        ):
            checks.pop(name)
    violations = {
        name: session.execute(sql).fetchone()["n"] for name, sql in checks.items()
    }
    if verify_blobs:
        for table, content, digest in [
            ("image_asset", "image_blob", "sha256"),
            ("image_region", "mask_blob", "mask_sha256"),
            ("feature_vector", "values_blob", "vector_sha256"),
            ("query_run", "original_blob", "query_sha256"),
            ("image_preprocessing", "foreground_blob", "foreground_sha256"),
            ("image_preprocessing", "mask_blob", "mask_sha256"),
        ]:
            if table == "image_preprocessing" and not has_processed:
                continue
            key = (
                table + "_" + content + "_sha256"
                if table == "image_preprocessing"
                else table + "_sha256"
            )
            violations[key] = session.execute(
                f"SELECT COUNT(*) AS n FROM `{table}` WHERE SHA2(`{content}`,256)<>`{digest}`"
            ).fetchone()["n"]
    counts = {
        name: session.execute(f"SELECT COUNT(*) AS n FROM `{name}`").fetchone()["n"]
        for name in TABLES
        if name != "image_preprocessing" or has_processed
    }
    ok = identity["foreign_keys"] == 1 and not any(violations.values())
    return dict(
        backend="MySQL",
        server=identity,
        integrity="ok" if ok else "failed",
        foreign_keys=identity["foreign_keys"],
        foreign_key_violations=violations,
        counts=counts,
        blobs_verified=verify_blobs,
        feature_counts=session.execute(
            "SELECT pipeline_id,kind,dimension,COUNT(*) AS count FROM feature_vector GROUP BY pipeline_id,kind,dimension"
        ).fetchall(),
    )
