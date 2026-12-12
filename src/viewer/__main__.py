"""CLI entry point for SandVision Lab Viewer (py -m src.viewer)."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from .server import run_server


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch the SandVision interactive web viewer (Modules 0–3)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    args = parser.parse_args(argv)
    run_server(host=args.host, port=int(args.port))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
