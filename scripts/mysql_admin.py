"""Manage the configured local database: XAMPP or the legacy project instance."""

from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import sqlite3
import subprocess
import time
from uuid import uuid4
from storage.mysql_store import (
    BASE,
    PRIVATE,
    APP_SETTINGS,
    ADMIN_SETTINGS,
    TABLES,
    connect,
    raw_connection,
    read_settings,
    apply_schema,
    audit_storage,
    sql_time,
)

ROOT = BASE.parent
INSTANCE = BASE / "data/mysql_instance"
DATA = INSTANCE / "data"
INI = INSTANCE / "my.ini"
MARKER = INSTANCE / "instance_marker.json"
CLIENT_INI = PRIVATE / "mysql_admin.ini"
EVIDENCE = ROOT / "Docs/analysis/0003/mysql_transition"
DEFAULT_BIN = Path("C:/laragon/bin/mysql/mysql-8.4.3-winx64/bin")
DATABASE = "hecsdl_flowers"


def dump_json(path, data):
    # Ghi metadata quản trị JSON rõ ràng để kiểm tra và truy vết.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def private_directory():
    # Chuẩn bị nơi lưu thông tin kết nối riêng tư của máy hiện tại.
    PRIVATE.mkdir(exist_ok=True)
    if os.name == "nt":
        account = os.environ["USERDOMAIN"] + "\\" + os.environ["USERNAME"]
        subprocess.run(
            [
                "icacls",
                str(PRIVATE),
                "/inheritance:r",
                "/grant:r",
                account + ":(OI)(CI)F",
            ],
            check=True,
            capture_output=True,
        )


def using_xampp():
    return APP_SETTINGS.exists() and read_settings()["port"] == 3306


def server_root():
    return Path(read_settings(ADMIN_SETTINGS).get("server_root", "C:/xampp/mysql"))


def runtime_folder():
    return server_root() / "data" if using_xampp() else INSTANCE


def backup_folder():
    return ROOT / "Database_backups" if using_xampp() else BASE / "backups"


def binary(name):
    # Tìm chương trình MySQL thuộc bộ cài đã cấu hình.
    folder = server_root() / "bin" if using_xampp() else DEFAULT_BIN
    p = folder / (name + (".exe" if os.name == "nt" else ""))
    if not p.is_file():
        raise RuntimeError("Không tìm thấy chương trình CSDL trong bộ cài đã cấu hình.")
    return str(p)


def listening():
    # Kiểm cổng riêng của MySQL có đang lắng nghe hay không.
    with socket.socket() as sock:
        sock.settimeout(0.5)
        port = read_settings()["port"] if APP_SETTINGS.exists() else 3307
        return sock.connect_ex(("127.0.0.1", port)) == 0


def assert_own_server(settings=None):
    # Xác nhận đúng server của dự án trước thao tác quản trị.
    cfg = settings or read_settings(ADMIN_SETTINGS)
    c = raw_connection(cfg, with_database=False)
    with c.cursor() as cursor:
        cursor.execute(
            "SELECT VERSION() AS version, @@port AS port, @@datadir AS datadir"
        )
        result = cursor.fetchone()
    expected_data = Path(cfg["server_root"]) / "data" if cfg["port"] == 3306 else DATA
    if (
        result["port"] != cfg["port"]
        or Path(result["datadir"]).resolve() != expected_data.resolve()
    ):
        c.close()
        raise RuntimeError(
            "Máy chủ không khớp cổng/thư mục dữ liệu đã cấu hình; từ chối thay đổi."
        )
    return c, result


def start():
    # Khởi động instance local riêng hoặc dùng lại khi đang chạy.
    ini = server_root() / "bin/my.ini" if using_xampp() else INI
    if (not using_xampp() and not MARKER.exists()) or not ini.exists():
        raise RuntimeError("Chưa khởi tạo instance; chạy setup trước.")
    if listening():
        c, identity = assert_own_server()
        c.close()
        return dict(running=True, reused=True, **identity)
    log = (runtime_folder() / "hecsdl_startup.log").open("ab")
    try:
        process = subprocess.Popen(
            [binary("mysqld"), "--defaults-file=" + str(ini), "--console"],
            cwd=str(server_root().parent) if using_xampp() else str(BASE),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    finally:
        log.close()
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                "MySQL đã thoát khi khởi động; xem hecsdl_startup.log trong thư mục dữ liệu CSDL."
            )
        if listening():
            c, identity = assert_own_server()
            c.close()
            return dict(running=True, reused=False, pid=process.pid, **identity)
        time.sleep(0.3)
    raise RuntimeError("MySQL chưa sẵn sàng sau 45 giây; xem log local.")


def setup():
    # Thiết lập instance và tài khoản local cho dự án.
    if using_xampp():
        return start()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    private_directory()
    if MARKER.exists():
        marker = json.loads(MARKER.read_text(encoding="utf-8"))
        if marker.get("state") == "initializing":
            start()
            return finish_setup()
        result = start()
        apply_schema(read_settings(ADMIN_SETTINGS))
        return result
    if INSTANCE.exists() and any(INSTANCE.iterdir()):
        raise RuntimeError(
            "Thư mục instance đã có dữ liệu chưa nhận diện; không ghi đè."
        )
    if listening():
        raise RuntimeError(
            "Cổng 3307 đã có máy chủ khác; không thay cấu hình máy chủ đó."
        )
    INSTANCE.mkdir(parents=True, exist_ok=True)
    root_password = secrets.token_urlsafe(32)
    common = dict(host="127.0.0.1", port=3307, database=DATABASE)
    admin = dict(common, user="root", password=root_password)
    app = dict(common, user="hecsdl_app", password=secrets.token_urlsafe(32))
    manager = dict(common, user="hecsdl_manager", password=secrets.token_urlsafe(32))
    dump_json(ADMIN_SETTINGS, admin)
    dump_json(APP_SETTINGS, app)
    dump_json(PRIVATE / "mysql_manager.json", manager)
    CLIENT_INI.write_text(
        "[client]\nhost=127.0.0.1\nport=3307\nuser=root\npassword="
        + root_password
        + "\ndefault-character-set=utf8mb4\n",
        encoding="utf-8",
    )
    INI.write_text(
        "[mysqld]\n"
        + "\n".join(
            [
                'basedir="' + DEFAULT_BIN.parent.as_posix() + '"',
                'datadir="' + DATA.as_posix() + '"',
                "port=3307",
                "bind-address=127.0.0.1",
                "mysqlx=0",
                "lower-case-table-names=1",
                "character-set-server=utf8mb4",
                "collation-server=utf8mb4_0900_ai_ci",
                'default-time-zone="+00:00"',
                "innodb-buffer-pool-size=128M",
                "innodb-redo-log-capacity=64M",
                "innodb-log-buffer-size=16M",
                "max-connections=20",
                "max-allowed-packet=64M",
                "local-infile=OFF",
                "secure-file-priv=NULL",
                "skip-log-bin",
                'pid-file="' + (INSTANCE / "mysqld.pid").as_posix() + '"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dump_json(
        MARKER,
        dict(project="HeCSDL", port=3307, datadir=str(DATA), state="initializing"),
    )
    with (INSTANCE / "initialize.log").open("wb") as log:
        subprocess.run(
            [
                binary("mysqld"),
                "--defaults-file=" + str(INI),
                "--initialize-insecure",
                "--console",
            ],
            check=True,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    start()
    return finish_setup()


def finish_setup():
    # Hoàn tất cấu hình và phân quyền tài khoản ứng dụng.
    admin = read_settings(ADMIN_SETTINGS)
    app = read_settings(APP_SETTINGS)
    manager = read_settings(PRIVATE / "mysql_manager.json")
    root_password = admin["password"]
    initial = dict(admin, password="")
    # Only resume the freshly initialized, project-owned instance identified by its datadir.
    import pymysql

    try:
        c, identity = assert_own_server(admin)
    except pymysql.err.OperationalError as error:
        if error.args[0] != 1045:
            raise
        c, identity = assert_own_server(initial)
    try:
        with c.cursor() as cursor:
            cursor.execute(
                "ALTER USER 'root'@'localhost' IDENTIFIED BY %s", (root_password,)
            )
            cursor.execute(
                "CREATE DATABASE IF NOT EXISTS `"
                + DATABASE
                + "` CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci"
            )
            for cfg in (app, manager):
                cursor.execute(
                    "CREATE USER IF NOT EXISTS %s@'127.0.0.1' IDENTIFIED BY %s",
                    (cfg["user"], cfg["password"]),
                )
                cursor.execute(
                    "ALTER USER %s@'127.0.0.1' IDENTIFIED BY %s",
                    (cfg["user"], cfg["password"]),
                )
            cursor.execute(
                "GRANT SELECT,INSERT ON `hecsdl_flowers`.* TO 'hecsdl_app'@'127.0.0.1'"
            )
            cursor.execute(
                "GRANT ALL PRIVILEGES ON `hecsdl_flowers`.* TO 'hecsdl_manager'@'127.0.0.1'"
            )
        c.commit()
    finally:
        c.close()
    apply_schema(admin)
    dump_json(
        MARKER, dict(project="HeCSDL", port=3307, datadir=str(DATA), state="ready")
    )
    result = dict(
        **identity,
        database=DATABASE,
        application_user=app["user"],
        manager_user=manager["user"],
        credentials="Ma_nguon/.local/ (ACL restricted; values omitted)",
        mysqlx=False,
        xampp_port_3306_untouched=True,
    )
    dump_json(EVIDENCE / "setup.json", result)
    return result


def as_sql_time(value):
    # Chuẩn hóa chuỗi thời gian thành datetime để ghi MySQL.
    return datetime.fromisoformat(value).astimezone(timezone.utc).replace(tzinfo=None)


def backup():
    # Xuất bản sao lưu nén cùng manifest kiểm toàn vẹn.
    c, _ = assert_own_server()
    c.close()
    cfg = read_settings(ADMIN_SETTINGS)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = backup_folder()
    folder.mkdir(exist_ok=True)
    dest = folder / ("hecsdl_flowers_" + stamp + "_" + uuid4().hex[:6] + ".sql.gz")
    cmd = [
        binary("mysqldump"),
        "--defaults-extra-file=" + str(CLIENT_INI),
        "--single-transaction",
        "--hex-blob",
        "--no-tablespaces",
        "--skip-comments",
    ]
    if not using_xampp():
        cmd.extend(["--set-gtid-purged=OFF", "--column-statistics=0"])
    cmd.append(DATABASE)
    start_at = time.perf_counter()
    with (runtime_folder() / "backup_stderr.log").open("wb") as errors:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=errors,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        with gzip.open(dest, "wb", compresslevel=1) as archive:
            shutil.copyfileobj(p.stdout, archive, length=1024 * 1024)
        p.stdout.close()
        if p.wait() != 0:
            raise RuntimeError("mysqldump thất bại; xem log backup_stderr.log.")
    with connect(cfg) as c:
        inspection = audit_storage(c)
    result = dict(
        path=dest.relative_to(ROOT).as_posix(),
        bytes=dest.stat().st_size,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        elapsed_seconds=time.perf_counter() - start_at,
        inspection=inspection,
    )
    dump_json(dest.with_suffix(".manifest.json"), result)
    dump_json(EVIDENCE / "backup.json", result)
    return result


def validated_archive(path):
    # Kiểm đường dẫn và manifest của bản sao lưu trước khi phục hồi.
    path = Path(path).resolve()
    folders = (backup_folder().resolve(), (BASE / "backups").resolve())
    if not any(path.is_relative_to(folder) for folder in folders) or not path.is_file():
        raise ValueError("Chọn bản backup trong thư mục sao lưu của dự án.")
    manifest = json.loads(
        path.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError(
            "Backup không còn khớp SHA-256 trong manifest; từ chối thực thi SQL."
        )
    return path, manifest


def restore_archive(path, target):
    # Nạp dữ liệu bản sao lưu vào schema đích đã xác định.
    with (runtime_folder() / "restore_stderr.log").open("wb") as errors:
        p = subprocess.Popen(
            [
                binary("mysql"),
                "--defaults-extra-file=" + str(CLIENT_INI),
                "--binary-mode",
                target,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=errors,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        with gzip.open(path, "rb") as archive:
            shutil.copyfileobj(archive, p.stdin, length=1024 * 1024)
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("Khôi phục thất bại; xem restore_stderr.log.")


def restore(path, target):
    # Phục hồi có kiểm tra đích và tính toàn vẹn.
    """Restore only into a new/empty project schema; live data is never overwritten."""
    if not re.fullmatch("hecsdl_[a-z0-9_]+", target):
        raise ValueError("Tên CSDL khôi phục phải thuộc phạm vi hecsdl_*.")
    path, manifest = validated_archive(path)
    cfg = read_settings(ADMIN_SETTINGS)
    c, _ = assert_own_server(cfg)
    try:
        with c.cursor() as cursor:
            cursor.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema=%s",
                (target,),
            )
            tables = [
                row["TABLE_NAME"] if "TABLE_NAME" in row else row["table_name"]
                for row in cursor.fetchall()
            ]
            if set(tables) - set(TABLES):
                raise RuntimeError("CSDL đích có bảng khác của đề tài; từ chối ghi đè.")
            for name in tables:
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM `" + target + "`.`" + name + "`"
                )
                if cursor.fetchone()["n"]:
                    raise RuntimeError(
                        "CSDL đích còn dữ liệu; chỉ khôi phục vào CSDL mới hoặc rỗng."
                    )
            cursor.execute(
                "CREATE DATABASE IF NOT EXISTS `"
                + target
                + "` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        c.commit()
    finally:
        c.close()
    restore_archive(path, target)
    with connect(dict(cfg, database=target)) as session:
        inspection = audit_storage(session, verify_blobs=True)
    assert (
        inspection["integrity"] == "ok"
        and inspection["counts"] == manifest["inspection"]["counts"]
    )
    return dict(
        restored_database=target,
        backup=str(path.relative_to(ROOT)),
        inspection=inspection,
        note="Nếu dùng tên khác hecsdl_flowers, cần cấu hình và cấp quyền riêng cho tài khoản ứng dụng; không tự đổi tài khoản của CSDL đang chạy.",
    )


def verify_backup(path):
    # Phục hồi vào schema tạm để kiểm bản sao lưu rồi dọn schema tạm đó.
    """Restore to a fresh disposable schema; never overwrite the live schema."""
    path, manifest = validated_archive(path)
    cfg = read_settings(ADMIN_SETTINGS)
    fresh = "hecsdl_restore_" + uuid4().hex[:12]
    c, _ = assert_own_server(cfg)
    created = False
    try:
        with c.cursor() as cursor:
            cursor.execute(
                "CREATE DATABASE `"
                + fresh
                + "` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        c.commit()
        created = True
        start_at = time.perf_counter()
        restore_result = restore(path, fresh)
        restored_cfg = dict(cfg, database=fresh)
        with connect(restored_cfg) as restored:
            inspection = audit_storage(restored, verify_blobs=True)
        assert inspection["integrity"] == "ok"
        assert inspection["counts"] == manifest["inspection"]["counts"]
        from storage.database import load_gallery
        from search.retrieval import search

        g = load_gallery(settings=restored_cfg)
        with connect(restored_cfg) as restored:
            blob = restored.execute(
                "SELECT image_blob FROM image_asset WHERE image_id=%s",
                (g["rows"][0]["image_id"],),
            ).fetchone()["image_blob"]
        trace = search(blob, gallery=g, persist=False)
        result = dict(
            backup=path.relative_to(ROOT).as_posix(),
            restored_database=fresh,
            row_counts_match_manifest=True,
            blob_sha256_verified=inspection["blobs_verified"],
            inspection=inspection,
            query_after_restore_top5=[r["image_id"] for r in trace["results"]],
            elapsed_seconds=time.perf_counter() - start_at,
        )
    finally:
        # Only this name, freshly and successfully CREATEd above, is removed.
        if created and re.fullmatch("hecsdl_restore_[0-9a-f]{12}", fresh):
            with c.cursor() as cursor:
                cursor.execute("DROP DATABASE `" + fresh + "`")
            c.commit()
        c.close()
    result["temporary_restored_database_removed"] = True
    dump_json(EVIDENCE / "restore_check.json", result)
    return result


def stop():
    # Dừng đúng instance MySQL local của dự án.
    c, identity = assert_own_server()
    try:
        with c.cursor() as cursor:
            cursor.execute("SHUTDOWN")
    finally:
        c.close()
    deadline = time.monotonic() + 30
    while listening() and time.monotonic() < deadline:
        time.sleep(0.2)
    if listening():
        raise RuntimeError(
            "MySQL chưa dừng xong sau 30 giây; kiểm tra log trước khi khởi động lại."
        )
    return dict(stopped=True, **identity)


def main():
    # Điều phối các lệnh quản trị; cấu hình bí mật không đưa lên Git.
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("setup", "start", "stop", "migrate", "backup", "status"):
        sub.add_parser(command)
    verify = sub.add_parser("verify-backup")
    verify.add_argument("--backup", type=Path, required=True)
    recovery = sub.add_parser("restore")
    recovery.add_argument("--backup", type=Path, required=True)
    recovery.add_argument("--database", default=DATABASE)
    args = parser.parse_args()
    if args.command == "migrate":
        raise SystemExit(
            "Lệnh chuyển lịch sử SQLite đã ngừng dùng. Sau setup, chạy cli.py upgrade-visual rồi cli.py ingest để xây kho bằng phương pháp hiện tại."
        )
    if args.command == "status":
        with connect() as c:
            result = audit_storage(c, verify_blobs=True)
    elif args.command == "verify-backup":
        result = verify_backup(args.backup)
    elif args.command == "restore":
        result = restore(args.backup, args.database)
    else:
        result = globals()[args.command]()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
