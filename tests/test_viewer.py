"""Tests for SandVision Lab Viewer (src/viewer)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from src.viewer.data import ViewerDataIndex, resolve_artifact_path
from src.viewer.server import create_server


class ViewerTests(unittest.TestCase):
    def test_resolve_artifact_path_blocks_traversal_and_excluded_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Mix").mkdir()
            (root / "Mix" / "secret.jpg").write_bytes(b"abc")
            (root / "Raw Images" / "53 M").mkdir(parents=True)
            (root / "Raw Images" / "53 M" / "ok.jpg").write_bytes(b"ok")

            self.assertIsNotNone(
                resolve_artifact_path(root, kind="raw", category="53 M", filename="ok.jpg")
            )
            self.assertIsNone(
                resolve_artifact_path(root, kind="raw", category="Mix", filename="secret.jpg")
            )
            self.assertIsNone(
                resolve_artifact_path(root, kind="raw", category="53 M", filename="../Mix/secret.jpg")
            )
            self.assertIsNone(
                resolve_artifact_path(root, kind="web_run", run_id="../bad", stage="input")
            )

    def test_real_repo_index_loads_all_259_items(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        idx = ViewerDataIndex(repo_root=repo_root)
        self.assertEqual(len(idx.items), 259)
        self.assertEqual(idx.summary_payload["counts"]["m3_accepted"], 257)
        self.assertEqual(idx.summary_payload["counts"]["m1_review"], 2)

    def test_http_endpoints_and_live_runner(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        server = create_server(repo_root=repo_root, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        run_id = None
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["items"], 259)

            with urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("SandVision Lab Viewer", html)

            # Invalid artifact returns 404
            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"http://127.0.0.1:{port}/api/image?kind=raw&category=Mix&filename=x.jpg")
            self.assertEqual(ctx.exception.code, 404)

            # Live run with a synthetic pre-cropped image (bypass_m1=True)
            img = np.full((200, 200, 3), 196, dtype=np.uint8)
            cv2.circle(img, (70, 80), 14, (55, 105, 165), -1)
            cv2.circle(img, (140, 120), 12, (60, 110, 170), -1)
            ok, buf = cv2.imencode(".png", img)
            self.assertTrue(ok)
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")

            req = Request(
                f"http://127.0.0.1:{port}/api/run-live",
                data=json.dumps(
                    {
                        "image_b64": b64,
                        "filename": "test_sand.png",
                        "category": "1700 M",
                        "methods": ["otsu"],
                        "bypass_m1": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=30) as resp:
                self.assertEqual(resp.status, 200)
                out = json.loads(resp.read().decode("utf-8"))
            run_id = out["run_id"]
            self.assertEqual(out["status"], "completed")
            self.assertEqual(out["module3"]["status"], "accepted")
            self.assertTrue(out["stages"]["m3_mask"])
            with urlopen(f"http://127.0.0.1:{port}{out['stages']['m3_mask']}") as m_resp:
                self.assertEqual(m_resp.status, 200)
        finally:
            server.shutdown()
            server.server_close()
            if run_id:
                import shutil
                shutil.rmtree(repo_root / "outputs" / "web_runs" / run_id, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
