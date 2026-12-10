"""Loopback-only UI; no external assets, telemetry, uploads to remote services."""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from urllib.parse import urlsplit
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import base64
import json
import re
import socket
import logging
from pymysql import MySQLError
from storage.database import BASE, connect, load_gallery, dumps, digest
from storage.mysql_store import server_identity
from search.retrieval import search
from processing.profiles import PROFILE_NAMES


class Handler(BaseHTTPRequestHandler):
    gallery = None
    galleries = {}
    search_lock = Lock()

    def setup(self):
        # Đặt thời gian chờ cho kết nối HTTP local.
        super().setup()
        self.connection.settimeout(30)

    def send(self, data, status=200, typ="application/json; charset=utf-8"):
        # Gửi phản hồi có kiểu nội dung và độ dài rõ ràng, xử lý kết nối đã đóng.
        if isinstance(data, str):
            data = data.encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", typ)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionError):
            # A cancelled upload/navigation is already disconnected; do not send twice.
            self.close_connection = True

    def do_GET(self):
        # Phục vụ giao diện, trạng thái và các ảnh/trace đã lưu trong MySQL.
        path = urlsplit(self.path).path
        try:
            if path == "/":
                return self.send(
                    (BASE / "index.html").read_bytes(), typ="text/html; charset=utf-8"
                )
            if path == "/api/status":
                with connect() as c:
                    identity = server_identity(c)
                g = self.gallery
                return self.send(
                    dumps(
                        dict(
                            storage_backend="MySQL",
                            mysql_version=identity["version"],
                            database=identity["database_name"],
                            db_host="127.0.0.1",
                            db_port=identity["port"],
                            database_connected=True,
                            images=len(g["rows"]),
                            labels=len({r["label_id"] for r in g["rows"]}),
                            snapshot=g["snapshot"]["snapshot_id"],
                            method_name="Đặc trưng thị giác kết hợp",
                            preprocessing_profiles=[
                                dict(
                                    id=name,
                                    label=label,
                                    available=name == "original"
                                    or name in self.galleries,
                                )
                                for name, label in PROFILE_NAMES.items()
                            ],
                            qa="Kho chạy thử; chưa chứng nhận điều kiện nội dung của toàn bộ ảnh.",
                        )
                    )
                )
            if re.fullmatch("/image/im_[0-9a-f]{12}", path):
                iid = path.split("/")[-1]
                with connect() as c:
                    r = c.execute(
                        "SELECT image_blob,sha256 FROM image_asset WHERE image_id=%s",
                        (iid,),
                    ).fetchone()
                if not r:
                    raise ValueError("Ảnh không tồn tại.")
                if digest(r["image_blob"]) != r["sha256"]:
                    raise ValueError("Ảnh trong CSDL sai hash.")
                return self.send(r["image_blob"], typ="image/png")
            processed = re.fullmatch(
                "/processed/(im_[0-9a-f]{12})/(foreground.png|mask.png)", path
            )
            if processed:
                gallery = self.galleries.get("segmented")
                if gallery is None:
                    raise ValueError("Chưa có phiên ảnh tách nền.")
                column, checksum = (
                    ("foreground_blob", "foreground_sha256")
                    if processed[2] == "foreground.png"
                    else ("mask_blob", "mask_sha256")
                )
                with connect() as c:
                    record = c.execute(
                        "SELECT "
                        + column
                        + " AS content,"
                        + checksum
                        + " AS sha256 FROM image_preprocessing WHERE image_id=%s AND pipeline_id=%s",
                        (processed[1], gallery["pipeline"]["pipeline_id"]),
                    ).fetchone()
                if record is None or digest(record["content"]) != record["sha256"]:
                    raise ValueError("Ảnh xử lý thiếu hoặc sai mã băm.")
                return self.send(record["content"], typ="image/png")
            match = re.fullmatch(
                "/query/(q_[0-9a-f]{16})/(query.png|mask.png|trace.json)", path
            )
            if match:
                col = {
                    "query.png": "preview_blob",
                    "mask.png": "mask_blob",
                    "trace.json": "feature_trace_json",
                }[match[2]]
                with connect() as c:
                    r = c.execute(
                        "SELECT `"
                        + col
                        + "` AS content FROM query_run WHERE query_id=%s",
                        (match[1],),
                    ).fetchone()
                if not r:
                    raise ValueError("Truy vấn không tồn tại.")
                return self.send(
                    r["content"],
                    typ=(
                        "image/png"
                        if match[2].endswith(".png")
                        else "application/json; charset=utf-8"
                    ),
                )
            self.send(dumps({"error": "Không có đường dẫn này."}), 404)
        except MySQLError:
            self.send(
                dumps(
                    {
                        "error": "Không kết nối hoặc đọc được MySQL. Kiểm tra MySQL trong XAMPP và cấu hình kết nối."
                    }
                ),
                503,
            )
        except (ValueError, OSError) as e:
            self.send(dumps({"error": str(e)}), 404)

    def do_POST(self):
        # Nhận ảnh local, chọn đúng kho theo tiền xử lý và chạy truy vấn trên worker dùng chung.
        if self.path != "/api/search":
            return self.send("{}", 404)
        # Same-origin loopback only; browsers cannot silently cross-post images here.
        origin = self.headers.get("Origin")
        expected = f"http://127.0.0.1:{self.server.server_port}"
        if origin and origin != expected:
            return self.send(dumps({"error": "Origin không hợp lệ."}), 403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 29_000_000:
                raise ValueError("Nội dung tải lên không hợp lệ hoặc quá lớn.")
            body = json.loads(self.rfile.read(n))
            data = base64.b64decode(body["image_base64"], validate=True)
            mode = body.get("mode")
            if mode not in (None, "E1"):
                raise ValueError("Phương pháp này đã được loại khỏi phiên hiện hành.")
            if body.get("allow_subset"):
                raise ValueError(
                    "Phiên hiện hành luôn tìm trên toàn bộ ứng viên hợp lệ."
                )
            # Image/status requests can run while a query is being inferred.
            profile = body.get("preprocessing_profile", "original")
            if not isinstance(profile, str) or profile not in PROFILE_NAMES:
                raise ValueError("Cấu hình tiền xử lý không hợp lệ.")
            gallery = (
                self.gallery if profile == "original" else self.galleries.get(profile)
            )
            if gallery is None:
                raise ValueError(
                    f"Chưa có kho {profile}. Chạy cli.py ingest --profile {profile} rồi khởi động lại demo."
                )
            # Reuse one inference thread. Native CPU workspaces otherwise grow
            # with the short-lived HTTP threads even when guarded by a lock.
            with self.search_lock:
                r = self.server.search_executor.submit(
                    search, data, mode, gallery=gallery
                ).result()
            self.send(dumps(r))
        except MySQLError:
            self.send(
                dumps(
                    {
                        "error": "Không ghi được truy vấn vào MySQL. Kiểm tra MySQL trong XAMPP và cấu hình kết nối."
                    }
                ),
                503,
            )
        except (KeyError, ValueError, OSError) as e:
            self.send(dumps({"error": str(e)}), 400)
        except (MemoryError, RuntimeError):
            logging.exception("Image query failed during local inference")
            self.send(
                dumps(
                    {
                        "error": "Không hoàn tất xử lý ảnh. Kiểm tra bộ nhớ khả dụng và log Demo rồi thử lại."
                    }
                ),
                503,
            )

    def log_message(self, fmt, *args):
        pass


class DemoHTTPServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR can let two independent demos bind the same port.
    # Requests would then reach different in-memory snapshots nondeterministically.
    allow_reuse_address = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="flower-inference"
        )

    def server_close(self):
        # Đóng server và chờ worker suy luận kết thúc.
        super().server_close()
        executor = getattr(self, "search_executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    def server_bind(self):
        # Giữ độc quyền cổng trên Windows để tránh hai demo nhận nhầm yêu cầu.
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def create_server(port):
    # Chỉ lắng nghe loopback, không công khai ứng dụng ra mạng.
    return DemoHTTPServer(("127.0.0.1", port), Handler)


def main():
    # Nạp các kho sẵn có, giữ cổng, làm nóng mô hình rồi chạy web local.
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8501)
    args = p.parse_args()
    try:
        Handler.gallery = load_gallery()
        Handler.galleries = {"original": Handler.gallery}
        try:
            Handler.galleries["segmented"] = load_gallery(profile="segmented")
        except (ValueError, PackageNotFoundError) as error:
            logging.warning("Tách nền chưa sẵn sàng: %s", error)
    except MySQLError:
        raise SystemExit("Chưa kết nối được MySQL. Bật MySQL trong XAMPP rồi chạy lại.")
    # Reserve the port before expensive model loading; a second launch fails
    # without loading another pair of models or serving a stale snapshot.
    server = create_server(args.port)
    try:
        if Handler.gallery["config"].get("family") == "visual":
            from processing.visual_features import load_dino_weights, load_siglip_weights

            server.search_executor.submit(load_dino_weights).result()
            server.search_executor.submit(load_siglip_weights).result()
            if "segmented" in Handler.galleries:
                from processing.background_removal import segmentation_session

                removal = Handler.galleries["segmented"]["config"]["visual"][
                    "background_removal"
                ]
                server.search_executor.submit(
                    segmentation_session, removal["model"], removal["sha256"]
                ).result()
        print(f"Mở http://127.0.0.1:{args.port} — Ctrl+C để dừng.", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
