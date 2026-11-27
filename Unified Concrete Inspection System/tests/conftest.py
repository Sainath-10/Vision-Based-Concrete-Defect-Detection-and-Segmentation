"""Shared fixtures for the multi-class-first inspection system."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.inspection_pipeline import InspectionPipeline  # noqa: E402
from utils.config import load_config  # noqa: E402

TEST_IMAGES = ROOT / "testing_data" / "images"
TEST_VIDEOS = ROOT / "testing_data" / "videos"

SAMPLE_IMAGES = {
    "normal": TEST_IMAGES / "defect_free_01.jpg",
    "normal_textured": TEST_IMAGES / "defect_free_02.jpg",
    "crack": TEST_IMAGES / "crack_01.jpg",
    "crack_hairline": TEST_IMAGES / "crack_02.jpg",
    "spalling": TEST_IMAGES / "spalling_01.jpg",
    "efflorescence": TEST_IMAGES / "efflorescence_01.jpg",
    "exposed": TEST_IMAGES / "exposed_rebar_01.jpg",
    "rust": TEST_IMAGES / "rust_01.jpg",
    "mixed": TEST_IMAGES / "mixed_defects_01.jpg",
}


@pytest.fixture(scope="session")
def config(tmp_path_factory) -> dict:
    cfg = load_config()
    base = tmp_path_factory.mktemp("inspection_outputs")
    cfg["paths"]["images_dir"] = str(base / "images")
    cfg["paths"]["videos_dir"] = str(base / "videos")
    cfg["paths"]["reports_dir"] = str(base / "reports")
    return cfg


@pytest.fixture(scope="session")
def pipeline(config) -> InspectionPipeline:
    return InspectionPipeline(config)


@pytest.fixture(scope="session")
def sample_images() -> dict[str, Path]:
    return SAMPLE_IMAGES


@pytest.fixture(scope="session")
def test_videos_dir() -> Path:
    return TEST_VIDEOS


def _load(path: Path) -> Image.Image:
    if not path.is_file():
        pytest.skip(f"Bundled test image is unavailable: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


@pytest.fixture(scope="session")
def normal_image(sample_images) -> Image.Image:
    return _load(sample_images["normal"])


@pytest.fixture(scope="session")
def crack_image(sample_images) -> Image.Image:
    return _load(sample_images["crack_hairline"])


@pytest.fixture(scope="session")
def spalling_image(sample_images) -> Image.Image:
    return _load(sample_images["spalling"])


@pytest.fixture(scope="session")
def exposed_image(sample_images) -> Image.Image:
    return _load(sample_images["exposed"])
