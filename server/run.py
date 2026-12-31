#!/usr/bin/env python3
"""Entry point for the RuView Wi-Fi CSI host server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

# Ensure `ruview` package is importable when running directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ruview.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="RuView Wi-Fi CSI Host Server")
    parser.add_argument(
        "--mode",
        choices=["sim", "udp", "serial"],
        default="sim",
        help="Input source mode (default: sim)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP/WebSocket port (default: 8080)")
    parser.add_argument("--udp-host", default="0.0.0.0", help="UDP bind address for ESP32 nodes")
    parser.add_argument("--udp-port", type=int, default=5005, help="UDP port for RVCSI1 frames")
    args = parser.parse_args()

    app = create_app(mode=args.mode, udp_host=args.udp_host, udp_port=args.udp_port)
    print(f"Starting RuView ({args.mode} mode) at http://localhost:{args.port}")
    print(f"Listening for ESP32 RVCSI1 UDP frames on {args.udp_host}:{args.udp_port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
