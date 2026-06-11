"""
utils/image_utils.py
─────────────────────
Helper functions for image loading, resizing, padding, and post-processing.
Used by the pipeline and the API layer.
"""

import io
import base64
from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image, ImageOps, ImageFilter


# ── Load ──────────────────────────────────────────────────────────────────────

def load_image(source: Union[str, bytes, Path]) -> Image.Image:
    """
    Load a PIL Image from a file path, raw bytes, or base64-encoded string.
    Always returns an RGB image.
    """
    if isinstance(source, (str, Path)):
        img = Image.open(str(source))
    elif isinstance(source, bytes):
        img = Image.open(io.BytesIO(source))
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def load_from_base64(b64_string: str) -> Image.Image:
    """Decode a base64 string to a PIL Image."""
    # Strip data URI prefix if present (e.g. "data:image/jpeg;base64,...")
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    raw = base64.b64decode(b64_string)
    return load_image(raw)


# ── Resize / Crop ─────────────────────────────────────────────────────────────

def resize_and_crop(
    img: Image.Image,
    target_w: int,
    target_h: int,
) -> Image.Image:
    """
    Resize the image so that the short side fills the target dimension,
    then centre-crop to exactly (target_w, target_h).
    Preserves aspect ratio with no empty borders.
    """
    src_w, src_h = img.size
    scale = max(target_w / src_w, target_h / src_h)
    new_w = int(src_w * scale)
    new_h = int(src_h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)

    left = (new_w - target_w) // 2
    top  = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


def resize_with_padding(
    img: Image.Image,
    target_w: int,
    target_h: int,
    pad_color: Tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """
    Resize the image to fit inside (target_w, target_h) while preserving
    aspect ratio, then pad with pad_color to reach the exact target size.
    """
    img.thumbnail((target_w, target_h), Image.LANCZOS)
    padded = Image.new("RGB", (target_w, target_h), pad_color)
    offset_x = (target_w - img.width)  // 2
    offset_y = (target_h - img.height) // 2
    padded.paste(img, (offset_x, offset_y))
    return padded


# ── Mask helpers ──────────────────────────────────────────────────────────────

def dilate_mask(mask: Image.Image, pixels: int = 10) -> Image.Image:
    """
    Expand a binary mask outward by `pixels` pixels using morphological dilation.
    Helps to avoid hard clothing-boundary artefacts.
    """
    # MaxFilter radius must be odd
    size = pixels * 2 + 1
    return mask.filter(ImageFilter.MaxFilter(size=size))


def erode_mask(mask: Image.Image, pixels: int = 5) -> Image.Image:
    """Shrink a binary mask inward by `pixels` pixels."""
    size = pixels * 2 + 1
    return mask.filter(ImageFilter.MinFilter(size=size))


def smooth_mask_edges(mask: Image.Image, radius: int = 3) -> Image.Image:
    """Apply a Gaussian blur to soften binary mask edges."""
    return mask.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_mask_to_image(
    image: Image.Image,
    mask: Image.Image,
    fill_color: Tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """
    Replace pixels where mask is white (>127) with fill_color.
    Returns the masked image as RGB.
    """
    image_arr = np.array(image.convert("RGB"))
    mask_arr  = np.array(mask.convert("L"))

    result = image_arr.copy()
    result[mask_arr > 127] = fill_color
    return Image.fromarray(result)


# ── Encode ────────────────────────────────────────────────────────────────────

def image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    """Encode a PIL Image to raw bytes."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, optimize=(fmt.upper() == "PNG"))
    return buf.getvalue()


def image_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL Image to a base64 string (no data URI prefix)."""
    return base64.b64encode(image_to_bytes(img, fmt)).decode("utf-8")


# ── Validate ──────────────────────────────────────────────────────────────────

def validate_image_bytes(data: bytes, max_bytes: int = 10 * 1024 * 1024) -> None:
    """
    Raise ValueError if:
      - data is not a valid image
      - data exceeds max_bytes
    """
    if len(data) > max_bytes:
        raise ValueError(
            f"Image size {len(data) / 1024 / 1024:.1f} MB exceeds "
            f"limit of {max_bytes / 1024 / 1024:.0f} MB."
        )
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()   # raises if file is corrupt
    except Exception as exc:
        raise ValueError(f"Invalid or corrupt image: {exc}") from exc


# ── Composite ─────────────────────────────────────────────────────────────────

def blend_result(
    original: Image.Image,
    result: Image.Image,
    mask: Image.Image,
    feather: int = 8,
) -> Image.Image:
    """
    Composite result onto original using the mask.
    Feathering softens the boundary so the try-on blends naturally.

    original : person image (background)
    result   : generated try-on image
    mask     : region that was replaced (white = generated area)
    feather  : Gaussian blur radius applied to the mask for soft edges
    """
    orig   = original.convert("RGBA")
    res    = result.convert("RGBA")
    m      = mask.convert("L")

    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(feather))

    # Use the mask as an alpha channel to composite
    composite = Image.composite(res, orig, m)
    return composite.convert("RGB")
