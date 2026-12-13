"""Run SandVision against a live USB/IP camera: py -m src.realtime --camera 0."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from .pipeline import LivePipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run real-time SandVision M2/M3 segmentation on a conveyor camera."
    )
    parser.add_argument("--camera", default="0", help="Camera index (0) or stream URL.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--methods", nargs="*", default=None,
                        help="Optional M3 methods, e.g. otsu adaptive_gaussian color.")
    parser.add_argument("--display", choices=("overlay", "mask", "enhanced"), default="overlay")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = int(args.camera) if str(args.camera).isdigit() else args.camera
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera/stream: {args.camera}")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    capture.set(cv2.CAP_PROP_FPS, args.fps)

    pipeline = LivePipeline(Path(args.repo_root), methods=args.methods)
    frame_index = 0
    smoothed_fps = 0.0
    previous = time.perf_counter()
    print("SandVision live inference started. Press Q or ESC to stop.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("Camera frame unavailable; stopping stream.")
                break

            result = pipeline.process(frame, frame_index)
            frame_index += 1
            instant_fps = 1.0 / max(time.perf_counter() - previous, 1e-9)
            previous = time.perf_counter()
            smoothed_fps = instant_fps if smoothed_fps == 0 else 0.85 * smoothed_fps + 0.15 * instant_fps

            if args.display == "mask":
                view = result.mask if result.mask is not None else frame
                if view.ndim == 2:
                    view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
            elif args.display == "enhanced":
                view = result.enhanced
            else:
                view = result.overlay

            cv2.putText(
                view,
                f"FPS {smoothed_fps:.1f} | {result.elapsed_ms:.1f} ms | "
                f"{result.status} | FG {result.foreground_percentage:.1f}%",
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                cv2.LINE_AA,
            )
            cv2.imshow("SandVision - Live Conveyor Inference", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
