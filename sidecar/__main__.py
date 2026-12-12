"""Run the local MidiMaster HTTP/WebSocket sidecar."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="MidiMaster local generation sidecar")
    parser.add_argument("--host", default=os.environ.get("MIDIMASTER_SIDECAR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MIDIMASTER_SIDECAR_PORT", "8765")))
    args = parser.parse_args()
    ckpt = os.environ.get("MIDIMASTER_CHECKPOINT") or "(fallback tiny)"
    print(f"[Sidecar] Starting on http://{args.host}:{args.port} | checkpoint={ckpt}", flush=True)
    uvicorn.run("sidecar.app:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
