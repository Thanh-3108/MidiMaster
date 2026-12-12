"""Wait until the local MidiMaster sidecar reports a healthy status.

The Standalone editor performs a single health probe when it opens, so the
launcher must not start the app before the sidecar is listening. This helper
polls ``/health`` with a bounded timeout and returns a non-zero exit code when
the sidecar never becomes ready.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request


DEFAULT_HEALTH_URL = "http://127.0.0.1:8765/health"


def wait_for_health(url: str, timeout: float, interval: float) -> int:
    deadline = time.monotonic() + timeout
    last_error = "no attempt"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("status") == "ok":
                checkpoint = payload.get("checkpoint_path") or "fallback"
                print(
                    "[MidiMaster] Sidecar ready: profile=%s device=%s checkpoint=%s"
                    % (
                        payload.get("profile", "?"),
                        payload.get("device", "?"),
                        checkpoint,
                    ),
                    flush=True,
                )
                return 0
            last_error = "status=%r" % (payload.get("status"),)
        except Exception as exc:  # noqa: BLE001 - report the last transport error
            last_error = "%s: %s" % (type(exc).__name__, exc)
        time.sleep(interval)
    print(
        "[MidiMaster] Sidecar not ready after %.1fs (%s)" % (timeout, last_error),
        file=sys.stderr,
        flush=True,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wait for the MidiMaster sidecar /health endpoint")
    parser.add_argument(
        "--url",
        default=os.environ.get("MIDIMASTER_SIDECAR_HEALTH_URL", DEFAULT_HEALTH_URL),
        help="health endpoint URL",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds to wait (default: 60)")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between polls (default: 0.5)")
    args = parser.parse_args(argv)
    return wait_for_health(args.url, args.timeout, args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
