"""Image loading, metadata and artifact helpers used by image and video paths."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image

from utils.file_utils import ensure_dir
from utils.validation import validate_image_file


def load_image(path: str | Path, **validation_kwargs: Any) -> Image.Image:
    return validate_image_file(path, **validation_kwargs)


def save_png(image: Image.Image, path: str | Path) -> Path:
    output = Path(path)
    ensure_dir(output.parent)
    image.convert("RGB").save(output, format="PNG")
    return output


def image_metadata(image: Image.Image) -> dict[str, Any]:
    return {
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }
