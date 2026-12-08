"""A duplicate launch must never compete for queries on the same loopback port."""

import socket
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_server


def test_demo_listener_is_exclusive():
    first = create_server(0)
    try:
        port = first.server_address[1]
        # Even a contender opting into Windows address reuse must fail.
        contender = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            contender.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError):
                contender.bind(("127.0.0.1", port))
        finally:
            contender.close()
        with pytest.raises(OSError):
            create_server(port)
    finally:
        first.server_close()
