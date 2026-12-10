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
    "feature_vector",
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
    raise ValueError("Bản tinh giản dùng CSDL có sẵn; không chạy setup lược đồ cũ.")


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
    feature_columns = {row["Field"] for row in session.execute("SHOW COLUMNS FROM feature_vector")}
    checks = {
        # Referenced keys are NOT NULL. Materialized key sets also avoid slow
        # repeated BLOB-table joins on MariaDB 10.4.
        "feature_links": "SELECT COUNT(*) AS n FROM feature_vector WHERE image_id NOT IN (SELECT image_id FROM image_asset)",
    }
    if "values_blob" in feature_columns:
        checks["vector_size"] = (
            "SELECT COUNT(*) AS n FROM feature_vector WHERE OCTET_LENGTH(values_blob)<>4*dimension"
        )
    else:
        checks["vector_size"] = (
            "SELECT COUNT(*) AS n FROM feature_vector WHERE CASE WHEN JSON_VALID(`values`) "
            "THEN JSON_TYPE(`values`)<>'ARRAY' OR JSON_LENGTH(`values`)<>dimension ELSE 1 END"
        )
    has_processed = (
        session.execute(
            "SELECT COUNT(*) AS n FROM information_schema.tables WHERE table_schema=DATABASE() AND table_name='image_preprocessing'"
        ).fetchone()["n"]
        != 0
    )
    processed_columns = set()
    if has_processed:
        checks["preprocessing_links"] = (
            "SELECT COUNT(*) AS n FROM image_preprocessing "
            "WHERE image_id NOT IN (SELECT image_id FROM image_asset)"
        )
        if verify_blobs:
            processed_columns = {
                row["Field"] for row in session.execute("SHOW COLUMNS FROM image_preprocessing")
            }
            if "source_sha256" in processed_columns:
                checks["preprocessing_sources"] = (
                    "SELECT COUNT(*) AS n FROM image_preprocessing p JOIN image_asset i USING(image_id) "
                    "WHERE BINARY p.source_sha256<>BINARY SHA2(i.image_blob,256)"
                )
    violations = {
        name: session.execute(sql).fetchone()["n"] for name, sql in checks.items()
    }
    blobs_verified = False
    if verify_blobs:
        blobs = [
            ("image_preprocessing", content, checksum)
            for content, checksum in (
                ("foreground_blob", "foreground_sha256"),
                ("mask_blob", "mask_sha256"),
            )
            if {content, checksum} <= processed_columns
        ]
        if session.execute("SHOW COLUMNS FROM image_asset LIKE 'sha256'").fetchone():
            blobs.append(("image_asset", "image_blob", "sha256"))
        if {"values_blob", "vector_sha256"} <= feature_columns:
            blobs.append(("feature_vector", "values_blob", "vector_sha256"))
        blobs_verified = bool(blobs) or "preprocessing_sources" in checks
        for table, content, digest in blobs:
            key = (
                table + "_" + content + "_sha256"
                if table == "image_preprocessing"
                else table + "_sha256"
            )
            violations[key] = session.execute(
                f"SELECT COUNT(*) AS n FROM `{table}` WHERE BINARY SHA2(`{content}`,256)<>BINARY `{digest}`"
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
        blobs_verified=blobs_verified,
        feature_counts=session.execute(
            "SELECT kind,dimension,COUNT(*) AS count FROM feature_vector GROUP BY kind,dimension"
        ).fetchall(),
    )
