"""Generate the bundled short test videos from the real test images.

The source images are CODEBRIM / DeepCrack examples copied into
``testing_data/images``. Each video applies a slow pan/zoom to simulate a
handheld inspection pass. These are *generated* review clips, not third-party
footage and not new photographs.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT / "images"
VIDEOS = ROOT / "videos"
WIDTH, HEIGHT, FPS = 640, 480, 12


def _cover(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    scale = max(WIDTH / image.width, HEIGHT / image.height)
    resized = image.resize(
        (max(WIDTH, int(round(image.width * scale))), max(HEIGHT, int(round(image.height * scale)))),
        Image.LANCZOS,
    )
    left = (resized.width - WIDTH) // 2
    top = (resized.height - HEIGHT) // 2
    return resized.crop((left, top, left + WIDTH, top + HEIGHT))


def _pan_frame(image: Image.Image, progress: float) -> np.ndarray:
    """Slow zoom-in plus horizontal drift, always returning 640x480."""
    zoom = 1.04 + 0.10 * progress
    extra_w = image.width * (zoom - 1.0)
    extra_h = image.height * (zoom - 1.0)
    left = extra_w * (0.25 + 0.35 * progress)
    top = extra_h * 0.45
    box = (
        int(round(left)),
        int(round(top)),
        int(round(left + image.width / zoom)),
        int(round(top + image.height / zoom)),
    )
    cropped = image.crop(box).resize((WIDTH, HEIGHT), Image.BILINEAR)
    return cv2.cvtColor(np.asarray(cropped), cv2.COLOR_RGB2BGR)


def make_video(name: str, files: list[str], seconds_per_image: float = 2.4) -> Path:
    output = VIDEOS / name
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (WIDTH, HEIGHT)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV mp4v VideoWriter could not be opened.")
    try:
        for filename in files:
            source = _cover(Image.open(IMAGES / filename))
            frame_count = max(1, int(round(FPS * seconds_per_image)))
            for index in range(frame_count):
                progress = index / max(1, frame_count - 1)
                writer.write(_pan_frame(source, progress))
    finally:
        writer.release()
    return output


def main() -> None:
    VIDEOS.mkdir(parents=True, exist_ok=True)
    clips = {
        "crack_inspection_01.mp4": [
            "crack_01.jpg",
            "crack_03.jpg",
            "crack_02.jpg",
        ],
        "crack_closeup_01.mp4": [
            "crack_02.jpg",
            "crack_01.jpg",
        ],
        "defect_inspection_01.mp4": [
            "spalling_01.jpg",
            "efflorescence_01.jpg",
            "exposed_rebar_01.jpg",
            "rust_01.jpg",
        ],
        "defect_free_inspection_01.mp4": [
            "defect_free_01.jpg",
            "defect_free_02.jpg",
        ],
    }
    for name, files in clips.items():
        path = make_video(name, files)
        capture = cv2.VideoCapture(str(path))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or FPS
        capture.release()
        print(f"{name}: {frames / fps:.1f}s, {frames} frames, {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
