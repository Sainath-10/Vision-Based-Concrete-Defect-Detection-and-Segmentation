"""Validation helpers for uploaded images and videos."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}


class ValidationError(ValueError):
    """Raised for invalid or unsupported user input."""


def validate_image_bytes(
    data: bytes,
    filename: str = "image",
    *,
    max_bytes: int | None = None,
    max_pixels: int | None = None,
) -> Image.Image:
    """Validate encoded image bytes and return a fully loaded RGB image."""
    if not data:
        raise ValidationError("The image file is empty.")

    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationError(
            f"Unsupported image format '{suffix}'. Supported formats: JPG, JPEG, PNG."
        )
    if max_bytes is not None and len(data) > max_bytes:
        raise ValidationError(
            f"Image is too large ({len(data) / (1024 * 1024):.1f} MB). "
            f"Maximum allowed size is {max_bytes / (1024 * 1024):.1f} MB."
        )

    try:
        with Image.open(BytesIO(data)) as probe:
            width, height = probe.size
            if width <= 0 or height <= 0:
                raise ValidationError("Image has invalid dimensions.")
            if max_pixels is not None and width * height > max_pixels:
                raise ValidationError(
                    f"Image dimensions {width}x{height} exceed the "
                    f"{max_pixels:,}-pixel limit."
                )
            probe.verify()

        with Image.open(BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
        return image
    except ValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(f"The file is not a valid or readable image: {exc}") from exc


def validate_image_file(path: str | Path, **kwargs) -> Image.Image:
    file_path = Path(path)
    if not file_path.is_file():
        raise ValidationError(f"Image file not found: {file_path}")
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise ValidationError(f"Could not read image file: {exc}") from exc
    return validate_image_bytes(data, file_path.name, **kwargs)


def validate_video_path(path: str | Path, *, max_bytes: int | None = None) -> Path:
    """Validate extension and basic file properties before OpenCV opens it."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValidationError(f"Video file not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValidationError(
            f"Unsupported video format '{suffix}'. Supported formats: MP4, MOV, AVI."
        )
    size = file_path.stat().st_size
    if size == 0:
        raise ValidationError("The video file is empty.")
    if max_bytes is not None and size > max_bytes:
        raise ValidationError(
            f"Video is too large ({size / (1024 * 1024):.1f} MB). "
            f"Maximum allowed size is {max_bytes / (1024 * 1024):.1f} MB."
        )
    return file_path
