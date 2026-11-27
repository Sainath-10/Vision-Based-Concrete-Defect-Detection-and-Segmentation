"""MobileNetV2 U-Net crack segmentation wrapper (TensorFlow/Keras).

The saved model already contains MobileNetV2 preprocessing, so the input must
be RGB in [0, 1] at 256x256, exactly as in the original evaluation notebook.
TensorFlow is imported lazily so the PyTorch classifiers can be used without it.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from pipeline.errors import InferenceError, ModelLoadError


class CrackSegmenter:
    """Lazy-loading segmentation model with the original 0.3 threshold."""

    name = "Crack segmentation (MobileNetV2 U-Net)"

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        input_size: Sequence[int] = (256, 256),
        threshold: float = 0.3,
        min_crack_pixels: int = 50,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.threshold = float(threshold)
        self.min_crack_pixels = int(min_crack_pixels)
        self._model = None

        if not self.checkpoint_path.is_file():
            raise ModelLoadError(f"Segmentation checkpoint not found: {self.checkpoint_path}")

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        try:
            from tensorflow import keras
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                "TensorFlow is required for crack segmentation but could not be imported: "
                f"{exc}"
            ) from exc

        try:
            self._model = keras.models.load_model(str(self.checkpoint_path), compile=False)
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"Could not load segmentation checkpoint: {exc}") from exc

    def preprocess(self, image: Image.Image) -> np.ndarray:
        resized = image.convert("RGB").resize(self.input_size, Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        return np.expand_dims(array, axis=0)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        self._ensure_loaded()
        try:
            batch = self.preprocess(image)
            started = time.perf_counter()
            prediction = self._model.predict(batch, verbose=0)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Crack segmentation failed: {exc}") from exc

        probability_map = np.asarray(prediction)
        if probability_map.ndim == 4:
            probability_map = probability_map[0, :, :, 0]
        elif probability_map.ndim == 3:
            probability_map = probability_map[:, :, 0]
        elif probability_map.ndim != 2:
            raise InferenceError(
                f"Unexpected segmentation output shape: {np.asarray(prediction).shape}"
            )

        mask = probability_map >= self.threshold
        crack_pixels = int(mask.sum())
        total_pixels = int(mask.size)

        return {
            "mask": mask,
            "probability_map": probability_map.astype(np.float32),
            "crack_pixel_count": crack_pixels,
            "total_pixels": total_pixels,
            "crack_pixel_percentage": round(100.0 * crack_pixels / total_pixels, 4),
            "has_crack": crack_pixels > self.min_crack_pixels,
            "threshold": self.threshold,
            "min_crack_pixels": self.min_crack_pixels,
            "mean_probability": round(float(probability_map.mean()), 6),
            "max_probability": round(float(probability_map.max()), 6),
            "inference_time_ms": round(elapsed_ms, 2),
            "model": self.name,
        }
