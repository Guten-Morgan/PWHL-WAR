"""Tests for the retrying session and the missing-shot-data stop."""
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from pwhl_war.coord_loader import require_seasons
from pwhl_war.http_retry import SpacedRetry, retrying_session


@pytest.fixture
def server():
    """Local server that answers with the queued status codes, then 200."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            srv.hits += 1
            self.send_response(srv.statuses.pop(0) if srv.statuses else 200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"[]")

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    srv.hits, srv.statuses = 0, []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _get(server):
    session = retrying_session()
    session.mount("http://", session.get_adapter("https://"))
    return session.get(f"http://127.0.0.1:{server.server_port}/", timeout=5)


@pytest.fixture
def waits(monkeypatch):
    """Record the waits instead of sleeping."""
    slept = []
    monkeypatch.setattr("urllib3.util.retry.time.sleep", slept.append)
    return slept


def test_recovers_after_502s_with_spaced_waits(server, waits):
    server.statuses = [502, 502]
    assert _get(server).status_code == 200
    assert server.hits == 3
    assert waits == [30, 60]


def test_gives_up_with_the_502(server, waits):
    server.statuses = [502] * 10
    assert _get(server).status_code == 502
    assert server.hits == 1 + len(SpacedRetry.DELAYS)
    assert waits == [30, 60, 120, 240]


def test_404_is_not_retried(server, waits):
    server.statuses = [404]
    assert _get(server).status_code == 404
    assert server.hits == 1


def test_require_seasons():
    df = pd.DataFrame({"season": ["2023-24"]})
    require_seasons(df, ["2023-24"])
    with pytest.raises(RuntimeError, match="2024-25"):
        require_seasons(df, ["2023-24", "2024-25"])
    with pytest.raises(RuntimeError):
        require_seasons(pd.DataFrame(columns=["season"]), ["2023-24"])
