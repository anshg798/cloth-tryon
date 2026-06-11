"""
tests/test_validators.py
─────────────────────────
Unit tests for utils/validators.py — no GPU needed.
"""

import io
import pytest
from PIL import Image
from utils.validators import (
    validate_upload,
    validate_garment_type,
    clamp,
    ImageValidationError,
)


def _make_jpeg(w=200, h=300) -> bytes:
    img = Image.new("RGB", (w, h), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_png(w=200, h=300) -> bytes:
    img = Image.new("RGB", (w, h))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestValidateUpload:
    def test_valid_jpeg_passes(self):
        data = _make_jpeg()
        img, w, h = validate_upload(data, "image/jpeg")
        assert w == 200 and h == 300

    def test_valid_png_passes(self):
        data = _make_png()
        img, w, h = validate_upload(data, "image/png")
        assert w == 200 and h == 300

    def test_invalid_mime_raises(self):
        with pytest.raises(ImageValidationError, match="unsupported type"):
            validate_upload(_make_jpeg(), "application/pdf")

    def test_file_too_large_raises(self):
        data = _make_jpeg()
        with pytest.raises(ImageValidationError, match="exceeds"):
            validate_upload(data, "image/jpeg", max_bytes=100)

    def test_corrupt_bytes_raises(self):
        with pytest.raises(ImageValidationError, match="decoded"):
            validate_upload(b"not an image at all", "image/jpeg")

    def test_too_small_image_raises(self):
        tiny = _make_jpeg(w=10, h=10)
        with pytest.raises(ImageValidationError, match="too small"):
            validate_upload(tiny, "image/jpeg")


class TestValidateGarmentType:
    def test_valid_types(self):
        for t in ("upper", "lower", "full"):
            assert validate_garment_type(t) == t

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError):
            validate_garment_type("shoes")


class TestClamp:
    def test_within_range(self):
        assert clamp(3.0, 1.0, 5.0) == 3.0

    def test_below_min(self):
        assert clamp(0.0, 1.0, 5.0) == 1.0

    def test_above_max(self):
        assert clamp(10.0, 1.0, 5.0) == 5.0
