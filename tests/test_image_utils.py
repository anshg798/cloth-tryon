"""
tests/test_image_utils.py
──────────────────────────
Unit tests for utils/image_utils.py — no GPU, no model weights needed.
"""

import io
import pytest
from PIL import Image
from utils.image_utils import (
    load_image,
    resize_and_crop,
    resize_with_padding,
    dilate_mask,
    apply_mask_to_image,
    image_to_bytes,
    image_to_base64,
    blend_result,
)


def _solid_image(w=200, h=300, color=(100, 150, 200)) -> Image.Image:
    return Image.new("RGB", (w, h), color=color)


def _solid_mask(w=200, h=300, fill=255) -> Image.Image:
    return Image.new("L", (w, h), fill)


# ── load_image ────────────────────────────────────────────────────────────────

class TestLoadImage:
    def test_load_from_bytes(self):
        img = _solid_image()
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        result = load_image(buf.getvalue())
        assert result.mode == "RGB"
        assert result.size == (200, 300)

    def test_rgba_converted_to_rgb(self):
        rgba = Image.new("RGBA", (100, 100), (255, 0, 0, 128))
        buf = io.BytesIO()
        rgba.save(buf, format="PNG")
        result = load_image(buf.getvalue())
        assert result.mode == "RGB"

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError):
            load_image(12345)


# ── resize_and_crop ───────────────────────────────────────────────────────────

class TestResizeAndCrop:
    def test_output_size_exact(self):
        img = _solid_image(400, 600)
        result = resize_and_crop(img, 768, 1024)
        assert result.size == (768, 1024)

    def test_square_image(self):
        img = _solid_image(500, 500)
        result = resize_and_crop(img, 768, 1024)
        assert result.size == (768, 1024)

    def test_wide_image(self):
        img = _solid_image(1920, 200)
        result = resize_and_crop(img, 768, 1024)
        assert result.size == (768, 1024)


# ── resize_with_padding ───────────────────────────────────────────────────────

class TestResizeWithPadding:
    def test_output_size_exact(self):
        img = _solid_image(300, 400)
        result = resize_with_padding(img, 768, 1024)
        assert result.size == (768, 1024)

    def test_no_distortion(self):
        """After padding, the image content should be centred."""
        img = Image.new("RGB", (100, 100), color=(255, 0, 0))
        result = resize_with_padding(img, 200, 300, pad_color=(0, 0, 0))
        # The centre column should contain red pixels
        centre_x, centre_y = 100, 150
        px = result.getpixel((centre_x, centre_y))
        assert px == (255, 0, 0)


# ── mask helpers ──────────────────────────────────────────────────────────────

class TestMaskHelpers:
    def test_dilate_increases_white_area(self):
        # Start with a small white square in a black mask
        mask = Image.new("L", (100, 100), 0)
        from PIL import ImageDraw
        ImageDraw.Draw(mask).rectangle([40, 40, 60, 60], fill=255)
        dilated = dilate_mask(mask, pixels=5)
        original_white = sum(1 for p in mask.getdata() if p > 127)
        dilated_white  = sum(1 for p in dilated.getdata() if p > 127)
        assert dilated_white > original_white

    def test_apply_mask_fills_region(self):
        img  = _solid_image(100, 100, color=(200, 200, 200))
        mask = Image.new("L", (100, 100), 255)   # all white → all filled
        result = apply_mask_to_image(img, mask, fill_color=(0, 0, 0))
        assert result.getpixel((50, 50)) == (0, 0, 0)


# ── encode / decode ───────────────────────────────────────────────────────────

class TestEncode:
    def test_image_to_bytes_png(self):
        img = _solid_image()
        data = image_to_bytes(img, "PNG")
        assert isinstance(data, bytes)
        assert len(data) > 0
        # Should be decodable back to an image
        roundtrip = Image.open(io.BytesIO(data))
        assert roundtrip.size == img.size

    def test_image_to_base64_is_string(self):
        img = _solid_image()
        b64 = image_to_base64(img)
        assert isinstance(b64, str)
        import base64
        decoded = base64.b64decode(b64)
        assert len(decoded) > 0


# ── blend_result ──────────────────────────────────────────────────────────────

class TestBlendResult:
    def test_output_is_rgb(self):
        original = _solid_image(200, 200, color=(0, 0, 255))
        result   = _solid_image(200, 200, color=(255, 0, 0))
        mask     = _solid_mask(200, 200, fill=255)
        blended  = blend_result(original, result, mask, feather=0)
        assert blended.mode == "RGB"
        assert blended.size == (200, 200)

    def test_full_mask_uses_result_pixels(self):
        original = _solid_image(100, 100, color=(0, 0, 255))
        result   = _solid_image(100, 100, color=(255, 0, 0))
        mask     = _solid_mask(100, 100, fill=255)
        blended  = blend_result(original, result, mask, feather=0)
        # With full white mask and no feather, result should dominate
        px = blended.getpixel((50, 50))
        assert px[0] > px[2], "Red channel should dominate over blue"
