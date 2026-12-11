"""SandVision Module 1.1 acquisition package.

Public API for camera-agnostic image acquisition metadata and directory-based
frame reading.
"""

from .camera_metadata import (
    AcquisitionMetadata,
    Module0Lookup,
    compute_module0_image_id,
    extract_acquisition_metadata,
    extract_exif_metadata,
    load_module0_lookup,
)
from .image_reader import DirectoryImageSource, ImageFrame, ImageSource

__all__ = [
    "AcquisitionMetadata",
    "DirectoryImageSource",
    "ImageFrame",
    "ImageSource",
    "Module0Lookup",
    "compute_module0_image_id",
    "extract_acquisition_metadata",
    "extract_exif_metadata",
    "load_module0_lookup",
]
