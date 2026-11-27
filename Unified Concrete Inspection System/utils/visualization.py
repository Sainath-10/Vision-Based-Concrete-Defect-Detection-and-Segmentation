"""Visualization helpers shared by the pipeline and the UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def add_banner(
    image: Image.Image,
    lines: list[str],
    *,
    color: tuple[int, int, int] = (31, 41, 55),
    padding: int = 12,
) -> Image.Image:
    """Add a readable colored banner above the image."""
    base = image.convert("RGB")
    font = _font(max(14, min(28, base.width // 28 or 14)))
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    line_heights = []
    widths = []
    for line in lines:
        box = probe.textbbox((0, 0), line, font=font)
        widths.append(box[2] - box[0])
        line_heights.append(box[3] - box[1])
    height = padding * 2 + sum(line_heights) + padding * (len(lines) - 1) + 10
    width = max(base.width, max(widths, default=0) + padding * 2)

    canvas = Image.new("RGB", (width, base.height + height), (255, 255, 255))
    canvas.paste(base, ((width - base.width) // 2, height))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, width, height], fill=color)
    y = padding
    for line, line_height in zip(lines, line_heights):
        draw.text((padding, y), line, font=font, fill=(255, 255, 255))
        y += line_height + padding
    return canvas


def segmentation_overlay(
    image: Image.Image,
    mask: np.ndarray | Image.Image,
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a colored crack mask over the image at original resolution."""
    base = image.convert("RGB")
    if isinstance(mask, np.ndarray):
        mask_image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    else:
        mask_image = mask.convert("L")
    if mask_image.size != base.size:
        mask_image = mask_image.resize(base.size, Image.NEAREST)
    colored = Image.new("RGB", base.size, color)
    highlight = Image.composite(colored, base, mask_image)
    return Image.blend(base, highlight, alpha=alpha)


def binary_mask_image(mask: np.ndarray, size: tuple[int, int] | None = None) -> Image.Image:
    """White-on-black visualization of a binary crack mask."""
    array = (mask.astype(np.uint8) * 255)
    image = Image.fromarray(array, mode="L").convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.NEAREST)
    return image


def side_by_side(
    images: list[Image.Image],
    labels: list[str] | None = None,
    *,
    gap: int = 12,
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Compose images horizontally with optional captions."""
    prepared = [image.convert("RGB") for image in images]
    widths = [image.width for image in prepared]
    heights = [image.height for image in prepared]
    caption_height = 34 if labels else 0
    total_width = sum(widths) + gap * (len(prepared) - 1)
    total_height = max(heights) + caption_height
    canvas = Image.new("RGB", (total_width, total_height), background)
    draw = ImageDraw.Draw(canvas)
    x = 0
    font = _font(18)
    for index, image in enumerate(prepared):
        y = caption_height + (max(heights) - image.height) // 2
        canvas.paste(image, (x, y))
        if labels and index < len(labels):
            draw.text((x + 8, 8), labels[index], fill=(31, 41, 55), font=font)
        x += image.width + gap
    return canvas
