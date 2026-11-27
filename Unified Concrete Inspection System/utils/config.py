"""Plain Python settings for the inspection system.

There is no YAML file and no logging configuration. Edit this file to change a
checkpoint path, threshold or video limit.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent


def load_config() -> dict[str, Any]:
    """Return the application settings."""
    return {
        "project": {
            "name": "Concrete Structural Health Monitoring",
            "subtitle": "Concrete surface inspection",
            "version": "2.1.0",
        },
        "paths": {
            "multiclass_checkpoint": str(
                BASE_DIR.parent
                / "Multi-Class Defect Classification"
                / "models"
                / "construction_defect_model.pth"
            ),
            "segmentation_checkpoint": str(
                BASE_DIR.parent / "Crack Segmentation" / "crack_segmentation_model_unet.keras"
            ),
            "images_dir": str(BASE_DIR / "outputs" / "images"),
            "videos_dir": str(BASE_DIR / "outputs" / "videos"),
            "reports_dir": str(BASE_DIR / "outputs" / "reports"),
            "testing_images_dir": str(BASE_DIR / "testing_data" / "images"),
            "testing_videos_dir": str(BASE_DIR / "testing_data" / "videos"),
        },
        "device": {
            "preference": os.environ.get("CSI_DEVICE", "auto"),
        },
        "multiclass": {
            "input_size": [224, 224],
            "threshold": 0.5,
            "classes": [
                "Crack",
                "Spallation",
                "Efflorescence",
                "ExposedBars",
                "CorrosionStain",
                "Background",
            ],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "segmentation": {
            "input_size": [256, 256],
            "threshold": 0.3,
            "min_crack_pixels": 50,
            "overlay_color": [220, 38, 38],
            "overlay_alpha": 0.55,
        },
        "pipeline": {
            "segmentation_trigger_class": "Crack",
            "max_image_pixels": 40_000_000,
            "max_upload_mb": 100,
        },
        "video": {
            "max_duration_seconds": 600,
            "max_processed_frames": 1800,
            "max_upload_mb": 500,
        },
        "_base_dir": str(BASE_DIR),
    }


def select_device(config: dict[str, Any]) -> "torch.device":
    """Choose CUDA when available, otherwise CPU."""
    import torch

    preference = str(config.get("device", {}).get("preference", "auto")).lower()
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
