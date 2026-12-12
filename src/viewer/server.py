"""HTTP server for SandVision Lab Viewer (Modules 0–3)."""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from .data import ViewerDataIndex, resolve_artifact_path
from .live_runner import run_live_pipeline
from .templates import INDEX_HTML


def create_handler(index: ViewerDataIndex) -> type[BaseHTTPRequestHandler]:
    class ViewerRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet and readable unless errors occur.
            return

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            cache_control: str = "no-cache",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_bytes(
                    HTTPStatus.OK,
                    INDEX_HTML.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return

            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {"status": "ok", "items": len(index.items)},
                )
                return

            if path == "/api/summary":
                self._send_json(HTTPStatus.OK, index.summary_payload)
                return

            if path == "/api/items":
                qs = parse_qs(parsed.query)
                cat = (qs.get("category") or [""])[0]
                items = (
                    [it for it in index.items if it["category"] == cat]
                    if cat
                    else index.items
                )
                self._send_json(HTTPStatus.OK, {"items": items})
                return

            if path == "/api/image":
                qs = parse_qs(parsed.query)
                kind = (qs.get("kind") or [""])[0]
                cat = (qs.get("category") or [""])[0]
                fn = (qs.get("filename") or [""])[0]
                run_id = (qs.get("run_id") or [""])[0]
                stage = (qs.get("stage") or [""])[0]
                resolved = resolve_artifact_path(
                    index.root,
                    kind=kind,
                    category=cat,
                    filename=fn,
                    run_id=run_id,
                    stage=stage,
                )
                if resolved is None or not resolved.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Artifact not found"})
                    return
                ctype, _ = mimetypes.guess_type(str(resolved))
                self._send_bytes(
                    HTTPStatus.OK,
                    resolved.read_bytes(),
                    ctype or "application/octet-stream",
                    cache_control="max-age=60",
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/run-live":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})
                return

            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0 or length > 40 * 1024 * 1024:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Request payload missing or exceeds 40 MB limit"},
                    )
                    return
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                result = run_live_pipeline(
                    index.root,
                    sample_key=data.get("sample_key") or None,
                    image_b64=data.get("image_b64") or None,
                    filename=data.get("filename") or "uploaded_sample.jpg",
                    category=data.get("category") or "1700 M",
                    methods=data.get("methods") or None,
                    bypass_m1=bool(data.get("bypass_m1", False)),
                )
                self._send_json(HTTPStatus.OK, result)
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

    return ViewerRequestHandler


def create_server(
    repo_root: Optional[Path] = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    index = ViewerDataIndex(repo_root=repo_root)
    handler = create_handler(index)
    return ThreadingHTTPServer((host, int(port)), handler)


def run_server(
    repo_root: Optional[Path] = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    server = create_server(repo_root=repo_root, host=host, port=port)
    actual_port = server.server_address[1]
    print(f"SandVision Lab Viewer running at http://{host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
