"""Core face detection (OpenCV YuNet) and anonymisation routines."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
# YuNet is trained for faces roughly 10x10..300x300 px; detect on a
# downscaled copy of very large frames so big faces stay in range.
DETECT_MAX_SIDE = 1280


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    score: float

    def as_dict(self):
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h,
                "score": round(float(self.score), 4)}


def default_model_path() -> Path:
    env = os.environ.get("FACE_BLUR_MODEL")
    if env:
        return Path(env)
    return Path.cwd() / "models" / DEFAULT_MODEL_NAME


class FaceDetector:
    """Thin wrapper around cv2.FaceDetectorYN (YuNet)."""

    def __init__(self, model_path, score_threshold=0.6, nms_threshold=0.3):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run "
                "`python scripts/download_model.py` or pass --download-model."
            )
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV build lacks FaceDetectorYN; "
                               "install opencv-python-headless>=4.8.")
        self._det = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320),
            float(score_threshold), float(nms_threshold), 5000,
        )

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        h, w = image.shape[:2]
        scale = 1.0
        frame = image
        if max(w, h) > DETECT_MAX_SIDE:
            scale = DETECT_MAX_SIDE / max(w, h)
            frame = cv2.resize(image, (round(w * scale), round(h * scale)))
        fh, fw = frame.shape[:2]
        self._det.setInputSize((fw, fh))
        _, faces = self._det.detect(frame)
        boxes: list[FaceBox] = []
        if faces is None:
            return boxes
        for f in faces:
            x, y, bw, bh = (float(v) / scale for v in f[:4])
            boxes.append(FaceBox(int(round(x)), int(round(y)),
                                 int(round(bw)), int(round(bh)), float(f[-1])))
        return boxes


def _clip(box: FaceBox, width: int, height: int, padding: float):
    pad_x, pad_y = box.w * padding, box.h * padding
    x0 = max(0, int(box.x - pad_x)); y0 = max(0, int(box.y - pad_y))
    x1 = min(width, int(box.x + box.w + pad_x))
    y1 = min(height, int(box.y + box.h + pad_y))
    return x0, y0, x1, y1


def anonymise_roi(roi: np.ndarray, mode: str = "mosaic",
                  pixel_size: int = 16, blur_kernel: int = 51) -> np.ndarray:
    """Return an anonymised copy of a face ROI."""
    if roi.size == 0:
        return roi.copy()
    h, w = roi.shape[:2]
    if mode == "solid":
        return np.zeros_like(roi)
    if mode == "blur":
        k = max(3, int(blur_kernel) | 1)  # odd
        k = min(k, (min(h, w) // 2 * 2 - 1) if min(h, w) > 2 else 1)
        if k < 3:
            return np.zeros_like(roi)
        return cv2.GaussianBlur(roi, (k, k), 0)
    if mode == "mosaic":
        px = max(2, int(pixel_size))
        small_w, small_h = max(1, w // px), max(1, h // px)
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    raise ValueError(f"unknown mode: {mode!r} (use mosaic, blur or solid)")


def anonymise_image(image: np.ndarray, boxes, mode="mosaic", pixel_size=16,
                    blur_kernel=51, padding=0.15) -> np.ndarray:
    out = image.copy()
    height, width = image.shape[:2]
    for box in boxes:
        x0, y0, x1, y1 = _clip(box, width, height, padding)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = anonymise_roi(
                image[y0:y1, x0:x1], mode, pixel_size, blur_kernel)
    return out
