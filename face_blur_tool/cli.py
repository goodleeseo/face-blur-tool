"""Command-line interface: blur faces in an image or a video."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import __version__
from .core import FaceDetector, anonymise_image, default_model_path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="face-blur",
        description="Detect faces (OpenCV YuNet) and anonymise them with "
                    "mosaic, blur or a solid box. Works on images and videos.")
    p.add_argument("input", help="input image or video path")
    p.add_argument("output", help="output path (same kind as input)")
    p.add_argument("--mode", choices=["mosaic", "blur", "solid"],
                   default="mosaic", help="anonymisation style (default: mosaic)")
    p.add_argument("--pixel-size", type=int, default=16,
                   help="mosaic block size in pixels (default: 16)")
    p.add_argument("--blur-kernel", type=int, default=51,
                   help="Gaussian blur kernel size for --mode blur (default: 51)")
    p.add_argument("--score-threshold", type=float, default=0.6,
                   help="face detection confidence threshold (default: 0.6; "
                        "lower = more, possibly false, detections)")
    p.add_argument("--nms-threshold", type=float, default=0.3,
                   help="non-maximum suppression threshold (default: 0.3)")
    p.add_argument("--padding", type=float, default=0.15,
                   help="extra margin around each face, as a fraction of "
                        "face size (default: 0.15)")
    p.add_argument("--model", default=None,
                   help="path to YuNet ONNX model "
                        "(default: $FACE_BLUR_MODEL or ./models/...)")
    p.add_argument("--download-model", action="store_true",
                   help="download the model first if it is missing "
                        "(SHA-256 verified)")
    p.add_argument("--json", action="store_true",
                   help="print a JSON report (faces found per image/frame)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _ensure_model(path: Path, download: bool) -> Path:
    if path.is_file():
        return path
    if not download:
        return path  # FaceDetector raises a clear error
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    try:
        from download_model import download_model
    except ImportError:
        from face_blur_tool.download import download_model  # installed layout
    return download_model(path)


def process_image(det, src: Path, dst: Path, args) -> dict:
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"error: cannot read image: {src}")
    boxes = det.detect(img)
    out = anonymise_image(img, boxes, args.mode, args.pixel_size,
                          args.blur_kernel, args.padding)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), out):
        raise SystemExit(f"error: cannot write image: {dst}")
    return {"input": str(src), "output": str(dst), "faces": len(boxes),
            "boxes": [b.as_dict() for b in boxes]}


def process_video(det, src: Path, dst: Path, args) -> dict:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"error: cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"error: cannot create output video: {dst} "
                         "(try an .mp4 output path)")
    frames = 0
    faces_total = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            boxes = det.detect(frame)
            faces_total += len(boxes)
            writer.write(anonymise_image(frame, boxes, args.mode,
                                         args.pixel_size, args.blur_kernel,
                                         args.padding))
            frames += 1
    finally:
        cap.release()
        writer.release()
    return {"input": str(src), "output": str(dst), "frames": frames,
            "faces_total": faces_total,
            "note": "audio track is not preserved"}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    src, dst = Path(args.input), Path(args.output)
    if not src.is_file():
        print(f"error: input not found: {src}", file=sys.stderr)
        return 2
    model = _ensure_model(Path(args.model) if args.model
                          else default_model_path(), args.download_model)
    try:
        det = FaceDetector(model, args.score_threshold, args.nms_threshold)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    ext = src.suffix.lower()
    if ext in IMAGE_EXTS:
        report = process_image(det, src, dst, args)
    elif ext in VIDEO_EXTS:
        report = process_video(det, src, dst, args)
    else:
        print(f"error: unsupported file type: {ext}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(f"{report['input']} -> {report['output']}: "
              + (f"{report['faces']} face(s) anonymised"
                 if "faces" in report else
                 f"{report['frames']} frames, {report['faces_total']} "
                 "face detection(s) anonymised"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
