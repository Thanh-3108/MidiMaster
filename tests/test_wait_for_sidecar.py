"""Tests for the launcher sidecar readiness probe (no model weights required)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from scripts.wait_for_sidecar import wait_for_health


class _HealthHandler(BaseHTTPRequestHandler):
    status_payload = {"status": "ok", "profile": "medium", "device": "cpu", "checkpoint_path": "test"}

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        body = json.dumps(self.status_payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:  # silence test output
        return


def _serve(payload: dict) -> tuple[ThreadingHTTPServer, str]:
    handler = type("Handler", (_HealthHandler,), {"status_payload": payload})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, "http://127.0.0.1:%d/health" % server.server_address[1]


def test_wait_for_health_returns_zero_when_sidecar_is_ready() -> None:
    server, url = _serve({"status": "ok", "profile": "medium"})
    try:
        assert wait_for_health(url, timeout=5.0, interval=0.05) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_wait_for_health_times_out_when_sidecar_is_not_ready() -> None:
    server, url = _serve({"status": "loading"})
    try:
        assert wait_for_health(url, timeout=0.3, interval=0.05) == 1
    finally:
        server.shutdown()
        server.server_close()
