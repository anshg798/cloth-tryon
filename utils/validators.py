"""
utils/validators.py
────────────────────
Input validation helpers shared between the API layer and tests.
"""

import io
from typing import Tuple

from PIL import Image


ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024   # 10 MB
MIN_DIMENSION_PX   = 64
MAX_DIMENSION_PX   = 4096


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails validation."""


def validate_upload(
    data: bytes,
    mime_type: str,
    field_name: str = "image",
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> Tuple[Image.Image, int, int]:
    """
    Validate raw image bytes from an upload.

    Returns (pil_image, width, height) on success.
    Raises ImageValidationError on any failure.
    """
    # 1. MIME type
    if mime_type not in ALLOWED_MIME_TYPES:
        raise ImageValidationError(
            f"'{field_name}' has unsupported type '{mime_type}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_MIME_TYPES))}."
        )

    # 2. File size
    if len(data) > max_bytes:
        mb = len(data) / 1024 / 1024
        limit_mb = max_bytes / 1024 / 1024
        raise ImageValidationError(
            f"'{field_name}' is {mb:.1f} MB, exceeds {limit_mb:.0f} MB limit."
        )

    # 3. Decodable as an image
    try:
        img = Image.open(io.BytesIO(data))
        img.load()   # force full decode (catches truncated files)
    except Exception as exc:
        raise ImageValidationError(
            f"'{field_name}' could not be decoded as an image: {exc}"
        ) from exc

    # 4. Dimension sanity check
    w, h = img.size
    if w < MIN_DIMENSION_PX or h < MIN_DIMENSION_PX:
        raise ImageValidationError(
            f"'{field_name}' is too small ({w}×{h}px). "
            f"Minimum: {MIN_DIMENSION_PX}×{MIN_DIMENSION_PX}px."
        )
    if w > MAX_DIMENSION_PX or h > MAX_DIMENSION_PX:
        raise ImageValidationError(
            f"'{field_name}' is too large ({w}×{h}px). "
            f"Maximum: {MAX_DIMENSION_PX}×{MAX_DIMENSION_PX}px."
        )

    return img, w, h


def validate_garment_type(value: str) -> str:
    allowed = {"upper", "lower", "full"}
    if value not in allowed:
        raise ValueError(
            f"garment_type must be one of {sorted(allowed)}, got '{value}'."
        )
    return value


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a numeric value to [lo, hi]."""
    return max(lo, min(value, hi))
