"""HTTP lifecycle regression: reuse inference thread; report worker failures."""

import sys
import threading
import json
import base64
import urllib.request
import urllib.error
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app


def test_separate_http_connections_reuse_inference_worker(monkeypatch):
    calls = []

    def fake_search(data, mode, **kwargs):
        calls.append(threading.current_thread())
        assert data == b"pixels" and mode is None
        if len(calls) == 3:
            raise RuntimeError("simulated CPU allocation failure")
        return {"results": [], "sequence": len(calls)}

    monkeypatch.setattr(app, "search", fake_search)
    monkeypatch.setattr(app.Handler, "gallery", {"config": {"default_mode": "E1"}})
    server = app.create_server(0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/search"

    def post():
        body = json.dumps(
            {"image_base64": base64.b64encode(b"pixels").decode()}
        ).encode()
        return urllib.request.urlopen(
            urllib.request.Request(
                url, body, headers={"Content-Type": "application/json"}
            ),
            timeout=5,
        )

    try:
        for i in range(2):
            with post() as r:
                assert json.load(r)["sequence"] == i + 1
        with pytest.raises(urllib.error.HTTPError) as err:
            post()
        assert err.value.code == 503 and "error" in json.load(err.value)
        with post() as r:
            assert json.load(r)["sequence"] == 4
        assert len({id(t) for t in calls}) == 1
        worker = calls[0]
        assert worker.name.startswith("flower-inference")
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert not worker.is_alive()
