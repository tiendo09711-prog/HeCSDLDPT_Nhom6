"""HTTP chọn đúng kho và từ chối cấu hình chưa sẵn sàng, không chạy mô hình."""

import base64
import json
from pathlib import Path
import sys
from threading import Thread
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app


def test_http_dispatches_to_matching_preprocessing_snapshot(monkeypatch):
    original = {"profile": "original"}
    segmented = {"profile": "segmented"}
    monkeypatch.setattr(app.Handler, "gallery", original)
    monkeypatch.setattr(app.Handler, "galleries", {"segmented": segmented})
    monkeypatch.setattr(
        app, "search", lambda data, mode, gallery: {"profile": gallery["profile"]}
    )
    server = app.create_server(0)
    thread = Thread(target=server.serve_forever)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/api/search"

    def post(profile=None):
        body = {"image_base64": base64.b64encode(b"image").decode()}
        if profile is not None:
            body["preprocessing_profile"] = profile
        request = urllib.request.Request(
            url, json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(request, timeout=5)

    try:
        for requested, expected in [
            (None, "original"),
            ("original", "original"),
            ("segmented", "segmented"),
        ]:
            with post(requested) as response:
                assert json.load(response)["profile"] == expected
        for unavailable in ["unknown", ["segmented"], 42, "segmented"]:
            if unavailable == "segmented":
                monkeypatch.setattr(app.Handler, "galleries", {})
            with pytest.raises(urllib.error.HTTPError) as error:
                post(unavailable)
            assert error.value.code == 400
            assert "error" in json.load(error.value)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
