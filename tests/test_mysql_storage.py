"""Live MySQL constraints, transactions, permissions and file-independent HTTP path."""

from pathlib import Path
from uuid import uuid4
from threading import Thread
from http.server import HTTPServer
import base64
import json
import sqlite3
import sys
import urllib.request
import urllib.error
import numpy as np
import pymysql
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage.mysql_store import (
    connect,
    read_settings,
    raw_connection,
    sql_time,
    audit_storage,
    Session,
)
from storage.database import load_gallery, digest, ROOT


@pytest.fixture
def transaction():
    connection = raw_connection(read_settings())
    try:
        yield connection
    finally:
        connection.rollback()
        connection.close()


def test_mysql_runtime_identity():
    with connect() as c:
        row = c.execute(
            "SELECT VERSION() AS version, @@port AS port, DATABASE() AS db, CURRENT_USER() AS account, @@foreign_key_checks AS fk"
        ).fetchone()
    assert row["port"] == read_settings()["port"]
    assert "MariaDB" in row["version"] or row["version"].startswith("8.4.")
    assert row["db"] == "hecsdl_flowers" and row["account"] == "hecsdl_app@127.0.0.1"
    assert row["fk"] == 1


def test_mysql_foreign_key_rejects_orphan(transaction):
    with transaction.cursor() as c:
        with pytest.raises(pymysql.err.IntegrityError) as error:
            c.execute(
                "INSERT INTO snapshot_member VALUES(%s,%s)",
                ("missing_snapshot", "missing_image"),
            )
    assert error.value.args[0] == 1452


@pytest.mark.parametrize("kind", ["snapshot_members", "feature_links"])
def test_mysql_audit_detects_orphaned_links(transaction, kind):
    # Simulate damaged imported data within a transaction that the fixture rolls back.
    missing = "test_" + uuid4().hex[:20]
    with transaction.cursor() as cursor:
        cursor.execute("SET FOREIGN_KEY_CHECKS=0")
        try:
            if kind == "snapshot_members":
                cursor.execute(
                    "INSERT INTO snapshot_member SELECT %s,image_id FROM image_asset LIMIT 1",
                    (missing,),
                )
            else:
                cursor.execute(
                    "INSERT INTO feature_vector SELECT %s,pipeline_id,kind,region_id,dimension,dtype,values_blob,vector_sha256,status,extracted_at FROM feature_vector WHERE kind='dino_full' LIMIT 1",
                    (missing,),
                )
        finally:
            cursor.execute("SET FOREIGN_KEY_CHECKS=1")
    session = object.__new__(Session)
    session.connection = transaction
    report = audit_storage(session)
    assert report["integrity"] == "failed"
    assert report["foreign_key_violations"][kind] == 1


def new_pipeline(cursor):
    pid = "test_" + uuid4().hex[:20]
    cursor.execute(
        "INSERT INTO pipeline_version SELECT %s,%s,config_json,config_sha256,code_sha256,library_versions_json,scaler_json,%s FROM pipeline_version LIMIT 1",
        (pid, uuid4().hex * 2, sql_time()),
    )
    return pid


@pytest.mark.parametrize(
    "dimension,blob", [(10, b"bad"), (10, b"\x00" * 40), (256, b"\x00" * 40)]
)
def test_mysql_vector_constraints(transaction, dimension, blob):
    with transaction.cursor() as c:
        pid = new_pipeline(c)
        c.execute("SELECT image_id FROM image_asset LIMIT 1")
        iid = c.fetchone()["image_id"]
        with pytest.raises(pymysql.err.OperationalError) as error:
            c.execute(
                "INSERT INTO feature_vector VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    iid,
                    pid,
                    "color_global",
                    None,
                    dimension,
                    "<f4",
                    blob,
                    digest(blob),
                    "valid",
                    sql_time(),
                ),
            )
    assert error.value.args[0] in (3819, 4025)


def test_mysql_composite_region_foreign_key(transaction):
    with transaction.cursor() as c:
        pid = new_pipeline(c)
        c.execute("SELECT image_id,region_id FROM image_region LIMIT 1")
        region = c.fetchone()
        blob = np.zeros(13, dtype="<f4").tobytes()
        with pytest.raises(pymysql.err.IntegrityError) as error:
            c.execute(
                "INSERT INTO feature_vector VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    region["image_id"],
                    pid,
                    "shape_raw",
                    region["region_id"],
                    13,
                    "<f4",
                    blob,
                    digest(blob),
                    "valid",
                    sql_time(),
                ),
            )
    assert error.value.args[0] == 1452


def test_mysql_transaction_rollback():
    class Rollback(Exception):
        pass

    pid = None
    with pytest.raises(Rollback):
        with connect() as c:
            with c.connection.cursor() as cursor:
                pid = new_pipeline(cursor)
            assert c.execute(
                "SELECT pipeline_id FROM pipeline_version WHERE pipeline_id=%s", (pid,)
            ).fetchone()
            raise Rollback()
    with connect() as c:
        assert (
            c.execute(
                "SELECT pipeline_id FROM pipeline_version WHERE pipeline_id=%s", (pid,)
            ).fetchone()
            is None
        )


def test_mysql_application_has_no_ddl_permission(transaction):
    with transaction.cursor() as c:
        with pytest.raises(pymysql.err.OperationalError) as error:
            c.execute(
                "CREATE TABLE hecsdl_permission_probe_" + uuid4().hex[:8] + " (id INT)"
            )
    assert error.value.args[0] == 1142


def test_mysql_query_requires_snapshot_pipeline_match(transaction):
    with transaction.cursor() as c:
        pid = new_pipeline(c)
        c.execute("SELECT * FROM query_run LIMIT 1")
        row = c.fetchone()
        row["query_id"] = "test_" + uuid4().hex[:20]
        row["pipeline_id"] = pid
        sql = (
            "INSERT INTO query_run ("
            + ",".join("`" + key + "`" for key in row)
            + ") VALUES ("
            + ",".join(["%s"] * len(row))
            + ")"
        )
        with pytest.raises(pymysql.err.IntegrityError) as error:
            c.execute(sql, tuple(row.values()))
    assert error.value.args[0] == 1452


@pytest.mark.parametrize("mode", [None, "E1"])
def test_mysql_runtime_and_http_do_not_read_gallery_or_sqlite_files(monkeypatch, mode):
    from app import Handler, create_server

    with connect() as c:
        source = c.execute(
            "SELECT image_id,image_blob FROM image_asset ORDER BY image_id LIMIT 1"
        ).fetchone()
        before = c.execute("SELECT COUNT(*) AS n FROM image_asset").fetchone()["n"]
    read_bytes = Path.read_bytes
    read_text = Path.read_text
    forbidden = [
        ROOT / "Bo_Du_Lieu",
        ROOT / "Ma_nguon/artifacts/queries",
        ROOT / "Ma_nguon/data/derived",
    ]
    attempted = []

    def guard(path):
        if path.name == "flowers.sqlite3" or any(
            path.resolve().is_relative_to(p.resolve()) for p in forbidden
        ):
            attempted.append(str(path))
            raise AssertionError("Runtime must obtain these bytes from MySQL")

    def guarded_bytes(path):
        guard(path)
        return read_bytes(path)

    def guarded_text(path, *args, **kwargs):
        guard(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", guarded_bytes)
    monkeypatch.setattr(Path, "read_text", guarded_text)
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *a, **kw: pytest.fail("SQLite runtime fallback is forbidden"),
    )
    Handler.gallery = load_gallery()
    server = create_server(0)
    # app.main cũng làm nóng trên worker trước khi nhận HTTP. Không tính thời gian
    # import/nạp checkpoint lần đầu vào thời gian chờ của một request đang phục vụ.
    from processing.visual_features import encoder

    for name in ("dino", "siglip"):
        server.search_executor.submit(encoder, name).result()
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:" + str(server.server_port)
    try:
        body = json.dumps(
            dict(
                image_base64=base64.b64encode(source["image_blob"]).decode(), mode=mode
            )
        ).encode()
        request = urllib.request.Request(
            url + "/api/search",
            body,
            {"Content-Type": "application/json", "Origin": url},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            trace = json.load(response)
        assert trace["storage_backend"] == "MySQL"
        assert len({hit["image_id"] for hit in trace["results"]}) == 5
        assert source["image_id"] not in {hit["image_id"] for hit in trace["results"]}
        assert [hit["similarity"] for hit in trace["results"]] == sorted(
            [hit["similarity"] for hit in trace["results"]], reverse=True
        )
        for hit in trace["results"]:
            with urllib.request.urlopen(url + "/image/" + hit["image_id"]) as response:
                assert response.read().startswith(b"\x89PNG")
        for name in ("query.png", "mask.png", "trace.json"):
            with urllib.request.urlopen(
                url + "/query/" + trace["query_id"] + "/" + name
            ) as response:
                content = response.read()
            if name == "trace.json":
                assert json.loads(content)["results"] == trace["results"]
            else:
                assert content.startswith(b"\x89PNG")
        assert not attempted
        with connect() as c:
            assert (
                c.execute("SELECT COUNT(*) AS n FROM image_asset").fetchone()["n"]
                == before
            )
        import app
        from search import retrieval
        from storage import database

        def unavailable(*args, **kwargs):
            raise pymysql.err.OperationalError(
                2003, "Simulated project MySQL unavailable"
            )

        monkeypatch.setattr(app, "connect", unavailable)
        monkeypatch.setattr(database, "connect", unavailable)
        for request in [
            url + "/api/status",
            urllib.request.Request(
                url + "/api/search",
                body,
                {"Content-Type": "application/json", "Origin": url},
            ),
        ]:
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=30)
            assert error.value.code == 503
            assert "MySQL" in json.load(error.value)["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_idle_browser_connection_does_not_block_other_requests():
    import socket
    from app import Handler, create_server

    Handler.gallery = load_gallery()
    server = create_server(0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    idle = socket.create_connection(("127.0.0.1", server.server_port), timeout=2)
    try:
        with urllib.request.urlopen(
            "http://127.0.0.1:" + str(server.server_port) + "/api/status", timeout=2
        ) as r:
            assert json.load(r)["database_connected"]
    finally:
        idle.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
