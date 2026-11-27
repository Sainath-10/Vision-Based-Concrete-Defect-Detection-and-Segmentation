"""Multi-label concrete defect classifier wrapper.

The original checkpoint was trained with BCEWithLogitsLoss, so the six outputs
are independent sigmoid probabilities and do not sum to one. The checkpoint's
own ``classes`` list is treated as the source of truth.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from pipeline.errors import InferenceError, ModelLoadError


class MulticlassDefectNet(nn.Module):
    """ResNet-18 with the 512 -> 256 -> num_classes head from the original code."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MulticlassClassifier:
    """Load the real multi-label checkpoint and expose sigmoid probabilities."""

    name = "Multi-label defect classifier (ResNet-18)"

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: torch.device,
        *,
        expected_classes: Sequence[str] | None = None,
        input_size: Sequence[int] = (224, 224),
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
        threshold: float = 0.5,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.threshold = float(threshold)

        if not self.checkpoint_path.is_file():
            raise ModelLoadError(f"Multi-class checkpoint not found: {self.checkpoint_path}")

        try:
            checkpoint = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=False
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"Could not read multi-class checkpoint: {exc}") from exc

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
            checkpoint_classes = [str(item) for item in checkpoint.get("classes", [])]
            self.checkpoint_epoch = checkpoint.get("epoch")
            self.checkpoint_val_loss = checkpoint.get("best_val_loss")
        else:
            state = checkpoint
            checkpoint_classes = []
            self.checkpoint_epoch = None
            self.checkpoint_val_loss = None

        if not checkpoint_classes:
            if not expected_classes:
                raise ModelLoadError(
                    "Checkpoint has no class list and no expected classes were configured."
                )
            checkpoint_classes = [str(item) for item in expected_classes]

        if expected_classes is not None and list(expected_classes) != checkpoint_classes:
            raise ModelLoadError(
                "Configured classes do not match the checkpoint. "
                f"Config: {list(expected_classes)}; checkpoint: {checkpoint_classes}."
            )

        if "backbone.fc.4.weight" in state:
            checkpoint_classes_count = int(state["backbone.fc.4.weight"].shape[0])
        else:
            checkpoint_classes_count = len(checkpoint_classes)
        if checkpoint_classes_count != len(checkpoint_classes):
            raise ModelLoadError(
                "Checkpoint output dimension does not match its class list "
                f"({checkpoint_classes_count} vs {len(checkpoint_classes)})."
            )

        self.classes = checkpoint_classes
        self.model = MulticlassDefectNet(len(self.classes))
        try:
            self.model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ModelLoadError(
                f"Multi-class checkpoint is incompatible with the expected ResNet-18 head: {exc}"
            ) from exc

        self.model.to(self.device).eval()
        self.target_layer = self.model.backbone.layer4[-1]
        self.transform = transforms.Compose(
            [
                transforms.Resize(self.input_size),
                transforms.ToTensor(),
                transforms.Normalize(list(mean), list(std)),
            ]
        )

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        try:
            tensor = self.preprocess(image)
            self._sync()
            started = time.perf_counter()
            logits = self.model(tensor)
            probabilities = torch.sigmoid(logits.reshape(-1)).cpu().tolist()
            self._sync()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Multi-class classification failed: {exc}") from exc

        probability_map = {
            class_name: round(float(probability), 6)
            for class_name, probability in zip(self.classes, probabilities)
        }
        active_defects = [
            class_name
            for class_name in self.classes
            if class_name != "Background"
            and probability_map[class_name] >= self.threshold
        ]

        if active_defects:
            prediction = max(active_defects, key=lambda name: probability_map[name])
            confidence = probability_map[prediction]
        else:
            prediction = "Background"
            confidence = probability_map.get("Background", 0.0)

        return {
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "probabilities": probability_map,
            "active_defects": active_defects,
            "threshold": self.threshold,
            "inference_time_ms": round(elapsed_ms, 2),
            "device": str(self.device),
            "model": self.name,
            "labeling": "multi-label sigmoid; probabilities are independent and do not sum to 1",
        }
