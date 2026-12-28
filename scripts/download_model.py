#!/usr/bin/env python3
"""Download the YuNet face-detection model (SHA-256 verified).

Source: OpenCV Zoo, models/face_detection_yunet (MIT License).
Weights are intentionally not committed to this repository.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_blur_tool.core import default_model_path
from face_blur_tool.download import download_model

if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else default_model_path()
    download_model(target)
