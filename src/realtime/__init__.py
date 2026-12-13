"""Real-time camera inference for SandVision Modules 2 and 3.

The live path intentionally skips the paper-grid geometry and suppression stages.
It uses a fixed, externally calibrated camera/working-distance setup instead.
"""
from .pipeline import LiveFrameResult, LivePipeline, process_camera_frame

__all__ = ["LiveFrameResult", "LivePipeline", "process_camera_frame"]
