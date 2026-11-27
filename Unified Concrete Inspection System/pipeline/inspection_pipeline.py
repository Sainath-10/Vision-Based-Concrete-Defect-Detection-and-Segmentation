"""Multi-class-first concrete inspection pipeline.

Routing is deliberately simple and matches the project specification:

    image -> multi-class classifier -> if predicted class is Crack -> segmentation

No binary screening stage is used. Segmentation is never run for Spalling,
Efflorescence, Exposed Rebars, Rust or Normal.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipeline.image_processor import image_metadata, save_png
from pipeline.model_registry import ModelRegistry
from pipeline.report_generator import ReportGenerator
from utils.config import load_config
from utils.file_utils import ensure_dir, make_id, relative_to
from utils.labels import (
    STATUS_DEFECT,
    STATUS_ERROR,
    STATUS_NORMAL,
    display_name,
    status_for,
    status_headline,
)
from utils.visualization import add_banner, binary_mask_image, segmentation_overlay

MODEL_NAMES = {
    "classification": "Multi-class defect classifier (ResNet-18)",
    "segmentation": "Crack segmentation (MobileNetV2 U-Net)",
}


@dataclass
class InspectionResult:
    """A report plus in-memory visuals and absolute artifact paths."""

    report: dict[str, Any]
    visuals: dict[str, Image.Image] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)
    inspection_dir: Path | None = None
    report_path: Path | None = None


class InspectionPipeline:
    """Connect the original classifier and segmenter without modifying them."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()
        self.base_dir = Path(self.config["_base_dir"])
        self.registry = ModelRegistry(self.config)
        self.reports = ReportGenerator(self.config)

    def _relative(self, path: str | Path) -> str:
        return relative_to(path, self.base_dir)

    def _save_image(self, image: Image.Image, path: Path) -> Path:
        return save_png(image, path)

    def _error_report(
        self,
        inspection_id: str,
        image: Image.Image,
        filename: str,
        source_type: str,
        stages: dict[str, Any],
        errors: list[dict[str, Any]],
        total_ms: float,
    ) -> dict[str, Any]:
        return {
            "inspection_id": inspection_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_type": source_type,
            "filename": filename,
            "image_name": filename,
            "image_metadata": image_metadata(image),
            "overall_status": STATUS_ERROR,
            "status_label": "CLASSIFICATION ERROR",
            "summary": "The multi-class model did not complete; no defect result is available.",
            "classification": {
                "performed": False,
                "error": errors[-1]["message"] if errors else "Classification failed.",
            },
            "segmentation": {
                "performed": False,
                "reason": "Skipped because classification failed.",
            },
            "stages": stages,
            "errors": errors,
            "models_used": [],
            "models_skipped": list(MODEL_NAMES.values()),
            "total_inference_time_ms": round(total_ms, 2),
        }

    def inspect(
        self,
        image: Image.Image,
        filename: str = "image.png",
        *,
        save: bool = True,
        output_dir: str | Path | None = None,
        source_type: str = "image",
    ) -> InspectionResult:
        """Run one image through classification and, only for Crack, segmentation."""
        if not isinstance(image, Image.Image):
            raise TypeError("inspect() expects a PIL.Image.Image.")
        image = image.convert("RGB")

        inspection_id = make_id("INS")
        inspection_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(self.config["paths"]["images_dir"]) / inspection_id
        )
        if save:
            ensure_dir(inspection_dir)

        stages: dict[str, Any] = {
            "classification": {"status": "not_run"},
            "segmentation": {"status": "not_run"},
        }
        errors: list[dict[str, Any]] = []
        visuals: dict[str, Image.Image] = {"original": image}
        artifacts: dict[str, Path] = {}
        started = time.perf_counter()

        # --------------------------------------------------------- classification
        try:
            classification = self.registry.multiclass.predict(image)
            stages["classification"] = {"status": "completed"}
        except Exception as exc:  # noqa: BLE001
            stages["classification"] = {"status": "failed", "error": str(exc)}
            errors.append(
                {"stage": "classification", "error_type": type(exc).__name__, "message": str(exc)}
            )
            total_ms = (time.perf_counter() - started) * 1000.0
            report = self._error_report(
                inspection_id, image, filename, source_type, stages, errors, total_ms
            )
            annotated = add_banner(
                image,
                ["CLASSIFICATION ERROR", "No classification result was produced."],
                color=(127, 29, 29),
            )
            visuals["annotated"] = annotated
            if save:
                artifacts["original"] = self._save_image(image, inspection_dir / "original.png")
                artifacts["annotated"] = self._save_image(
                    annotated, inspection_dir / "annotated.png"
                )
            return self._persist(report, visuals, artifacts, inspection_id, save, inspection_dir)

        predicted_class = str(classification["prediction"])
        status = status_for(predicted_class)
        headline = status_headline(predicted_class)

        # ----------------------------------------------------------- segmentation
        segmentation_payload: dict[str, Any] | None = None
        trigger_class = self.config.get("pipeline", {}).get(
            "segmentation_trigger_class", "Crack"
        )
        if predicted_class == trigger_class:
            try:
                segmentation_payload = self.registry.segmenter.predict(image)
                stages["segmentation"] = {"status": "completed"}
            except Exception as exc:  # noqa: BLE001
                stages["segmentation"] = {"status": "failed", "error": str(exc)}
                errors.append(
                    {
                        "stage": "segmentation",
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )
        else:
            stages["segmentation"] = {
                "status": "skipped",
                "reason": (
                    f"Segmentation runs only when the predicted class is {trigger_class}; "
                    f"the classifier predicted {display_name(predicted_class)}."
                ),
            }

        segmentation_report: dict[str, Any] = {"performed": False}
        segmentation_visual: Image.Image | None = None
        mask_visual: Image.Image | None = None
        if segmentation_payload is not None:
            mask = segmentation_payload["mask"]
            mask_full = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
                image.size, Image.NEAREST
            )
            segmentation_visual = segmentation_overlay(
                image,
                mask,
                color=tuple(self.config["segmentation"].get("overlay_color", (220, 38, 38))),
                alpha=float(self.config["segmentation"].get("overlay_alpha", 0.55)),
            )
            mask_visual = binary_mask_image(mask, image.size)
            segmentation_report = {
                "performed": True,
                "trigger_class": trigger_class,
                "crack_pixel_percentage": segmentation_payload["crack_pixel_percentage"],
                "crack_pixel_count": segmentation_payload["crack_pixel_count"],
                "total_pixels": segmentation_payload["total_pixels"],
                "has_crack": segmentation_payload["has_crack"],
                "threshold": segmentation_payload["threshold"],
                "min_crack_pixels": segmentation_payload["min_crack_pixels"],
                "mean_probability": segmentation_payload["mean_probability"],
                "max_probability": segmentation_payload["max_probability"],
                "inference_time_ms": segmentation_payload["inference_time_ms"],
                "output_resolution": list(self.config["segmentation"]["input_size"]),
            }
            if save:
                mask_path = self._save_image(mask_full, inspection_dir / "mask.png")
                overlay_path = self._save_image(
                    segmentation_visual, inspection_dir / "overlay.png"
                )
                visual_path = self._save_image(
                    mask_visual, inspection_dir / "mask_visualization.png"
                )
                segmentation_report.update(
                    {
                        "mask_path": self._relative(mask_path),
                        "overlay_path": self._relative(overlay_path),
                        "mask_visualization_path": self._relative(visual_path),
                    }
                )
                artifacts.update(
                    {
                        "mask": mask_path,
                        "overlay": overlay_path,
                        "mask_visualization": visual_path,
                    }
                )
            visuals["mask"] = mask_full
            visuals["mask_visualization"] = mask_visual
            visuals["segmentation_overlay"] = segmentation_visual
        elif stages["segmentation"]["status"] == "skipped":
            segmentation_report["reason"] = stages["segmentation"]["reason"]
        else:
            segmentation_report["reason"] = stages["segmentation"].get(
                "error", "Segmentation did not complete."
            )

        total_ms = (time.perf_counter() - started) * 1000.0
        confidence = float(classification["confidence"])

        annotation_base = segmentation_visual or image
        annotated = add_banner(
            annotation_base,
            [
                headline,
                (
                    f"{display_name(predicted_class)}  |  {confidence:.1%} confidence"
                    f"  |  {total_ms:.0f} ms"
                ),
            ],
            color=(21, 128, 61) if status == STATUS_NORMAL else (185, 28, 28),
        )
        visuals["annotated"] = annotated

        if save:
            artifacts["original"] = self._save_image(image, inspection_dir / "original.png")
            artifacts["annotated"] = self._save_image(
                annotated, inspection_dir / "annotated.png"
            )

        classification_report = {
            "performed": True,
            **classification,
            "predicted_class": predicted_class,
            "display_label": display_name(predicted_class),
            "display_probabilities": {
                display_name(name): value
                for name, value in classification["probabilities"].items()
            },
        }
        if status == STATUS_NORMAL:
            summary = (
                "No defect class exceeded the 0.50 threshold; the image is classified as Normal."
            )
        else:
            summary = (
                f"{display_name(predicted_class)} was the highest-scoring active defect."
            )
            if segmentation_report["performed"]:
                summary += (
                    f" Crack pixels cover {segmentation_report['crack_pixel_percentage']:.2f}% "
                    "of the segmentation output."
                )

        report = {
            "inspection_id": inspection_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_type": source_type,
            "filename": filename,
            "image_name": filename,
            "image_metadata": image_metadata(image),
            "overall_status": status,
            "status_label": headline,
            "summary": summary,
            "classification": classification_report,
            "segmentation": segmentation_report,
            "stages": stages,
            "errors": errors,
            "models_used": [
                MODEL_NAMES[key]
                for key in ("classification", "segmentation")
                if stages[key]["status"] == "completed"
            ],
            "models_skipped": [
                MODEL_NAMES[key]
                for key in ("classification", "segmentation")
                if stages[key]["status"] != "completed"
            ],
            "total_inference_time_ms": round(total_ms, 2),
        }

        return self._persist(report, visuals, artifacts, inspection_id, save, inspection_dir)

    def _persist(
        self,
        report: dict[str, Any],
        visuals: dict[str, Image.Image],
        artifacts: dict[str, Path],
        inspection_id: str,
        save: bool,
        inspection_dir: Path,
    ) -> InspectionResult:
        if not save:
            return InspectionResult(report=report, visuals=visuals, artifacts=artifacts)

        report["output_directory"] = self._relative(inspection_dir)
        report["report_path"] = self._relative(inspection_dir / "report.json")
        report_path = self.reports.save(report, inspection_dir)
        artifacts["report"] = report_path
        return InspectionResult(
            report=report,
            visuals=visuals,
            artifacts=artifacts,
            inspection_dir=inspection_dir,
            report_path=report_path,
        )
