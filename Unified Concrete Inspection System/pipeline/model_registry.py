"""Lazy, process-wide model registry for the two active models."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from pipeline.crack_segmenter import CrackSegmenter
from pipeline.errors import ModelLoadError
from pipeline.multiclass_classifier import MulticlassClassifier
from utils.config import select_device


class ModelRegistry:
    """Load each checkpoint at most once, on first use."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.device = select_device(config)
        self._lock = threading.RLock()
        self._multiclass: MulticlassClassifier | None = None
        self._segmenter: CrackSegmenter | None = None

    @property
    def multiclass(self) -> MulticlassClassifier:
        with self._lock:
            if self._multiclass is None:
                cfg = self.config["multiclass"]
                self._multiclass = MulticlassClassifier(
                    self.config["paths"]["multiclass_checkpoint"],
                    self.device,
                    expected_classes=cfg["classes"],
                    input_size=cfg["input_size"],
                    mean=cfg["mean"],
                    std=cfg["std"],
                    threshold=cfg["threshold"],
                )
            return self._multiclass

    @property
    def segmenter(self) -> CrackSegmenter:
        with self._lock:
            if self._segmenter is None:
                cfg = self.config["segmentation"]
                self._segmenter = CrackSegmenter(
                    self.config["paths"]["segmentation_checkpoint"],
                    input_size=cfg["input_size"],
                    threshold=cfg["threshold"],
                    min_crack_pixels=cfg["min_crack_pixels"],
                )
            return self._segmenter

    def checkpoint_status(self) -> dict[str, dict[str, Any]]:
        """Check availability without triggering a model load."""
        checks = {
            "multiclass": self.config["paths"]["multiclass_checkpoint"],
            "segmentation": self.config["paths"]["segmentation_checkpoint"],
        }
        return {
            name: {"path": str(path), "exists": Path(path).is_file()}
            for name, path in checks.items()
        }

    def model_status(self) -> dict[str, bool]:
        return {
            "multiclass": self._multiclass is not None,
            "segmentation": self._segmenter is not None,
        }

    def ensure_available(self) -> None:
        missing = [
            name
            for name, status in self.checkpoint_status().items()
            if not status["exists"]
        ]
        if missing:
            raise ModelLoadError(f"Missing model checkpoints: {', '.join(missing)}")
