import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from face_blur_tool.cli import build_parser, main
from face_blur_tool.core import default_model_path
from face_blur_tool.download import sha256_of


def test_parser_defaults():
    args = build_parser().parse_args(["in.jpg", "out.jpg"])
    assert args.mode == "mosaic"
    assert args.pixel_size == 16
    assert args.score_threshold == 0.6


def test_missing_input_returns_2(tmp_path):
    assert main([str(tmp_path / "nope.jpg"), str(tmp_path / "o.jpg")]) == 2


def test_sha256_of(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert sha256_of(p) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


MODEL = Path(os.environ.get("FACE_BLUR_MODEL", default_model_path()))


@pytest.mark.skipif(not MODEL.is_file(),
                    reason="model not downloaded; run scripts/download_model.py")
def test_end_to_end_blank_image(tmp_path):
    """Full CLI run with the real model on a faceless image."""
    src = tmp_path / "blank.png"
    dst = tmp_path / "out.png"
    cv2.imwrite(str(src), np.full((240, 320, 3), 200, np.uint8))
    rc = main([str(src), str(dst), "--model", str(MODEL), "--json"])
    assert rc == 0
    assert dst.is_file()
    assert cv2.imread(str(dst)).shape == (240, 320, 3)
