import numpy as np
import pytest

from face_blur_tool.core import FaceBox, anonymise_image, anonymise_roi


def noisy(seed=0, h=120, w=120):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_mosaic_reduces_variance():
    roi = noisy()
    out = anonymise_roi(roi, "mosaic", pixel_size=16)
    assert out.shape == roi.shape
    assert out.var() < roi.var() * 0.5
    assert np.abs(out.astype(int) - roi.astype(int)).mean() > 5


def test_blur_reduces_variance():
    roi = noisy(1)
    out = anonymise_roi(roi, "blur", blur_kernel=51)
    assert out.var() < roi.var() * 0.5


def test_solid_is_black():
    out = anonymise_roi(noisy(2), "solid")
    assert out.max() == 0


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        anonymise_roi(noisy(3), "sparkles")


def test_anonymise_image_only_touches_face_region():
    img = noisy(4, 200, 200)
    box = FaceBox(50, 50, 60, 60, 0.99)
    out = anonymise_image(img, [box], "mosaic", 16, 51, padding=0.0)
    assert np.array_equal(out[:40, :40], img[:40, :40])   # untouched corner
    assert not np.array_equal(out[50:110, 50:110], img[50:110, 50:110])


def test_box_clipped_at_edges():
    img = noisy(5, 80, 80)
    box = FaceBox(-20, -20, 60, 60, 0.9)  # partly outside
    out = anonymise_image(img, [box], "mosaic", 8, 51, padding=0.2)
    assert out.shape == img.shape


def test_no_faces_returns_identical_copy():
    img = noisy(6, 50, 50)
    out = anonymise_image(img, [], "mosaic")
    assert np.array_equal(out, img)
    assert out is not img
