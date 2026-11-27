"""Report persistence and schema validation for the multi-class-first pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.file_utils import ensure_dir, write_json
from utils.labels import ALLOWED_STATUSES

REQUIRED_REPORT_FIELDS = (
    "inspection_id",
    "timestamp",
    "source_type",
    "filename",
    "classification",
    "segmentation",
    "overall_status",
    "total_inference_time_ms",
)


class ReportGenerator:
    """Write each inspection JSON into its own folder and the reports index."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.base_dir = Path(config["_base_dir"])
        self.reports_dir = Path(config["paths"]["reports_dir"])

    def save(self, report: dict[str, Any], inspection_dir: str | Path) -> Path:
        directory = ensure_dir(inspection_dir)
        report_path = write_json(report, directory / "report.json")
        write_json(report, ensure_dir(self.reports_dir) / f"{report['inspection_id']}.json")
        return report_path

    @staticmethod
    def validate(report: dict[str, Any]) -> list[str]:
        """Return a list of schema problems; empty means valid."""
        problems = [
            f"missing field: {field}" for field in REQUIRED_REPORT_FIELDS if field not in report
        ]
        status = report.get("overall_status")
        if status not in ALLOWED_STATUSES:
            problems.append(f"invalid overall_status: {status}")

        classification = report.get("classification")
        if not isinstance(classification, dict):
            problems.append("classification must be an object")
        elif classification.get("performed"):
            for field in ("predicted_class", "display_label", "confidence", "probabilities"):
                if field not in classification:
                    problems.append(f"classification missing field: {field}")
            probabilities = classification.get("probabilities")
            if probabilities is not None and not isinstance(probabilities, dict):
                problems.append("classification.probabilities must be an object")

        segmentation = report.get("segmentation")
        if not isinstance(segmentation, dict):
            problems.append("segmentation must be an object")
        elif not isinstance(segmentation.get("performed"), bool):
            problems.append("segmentation.performed must be a boolean")

        if report.get("source_type") not in {"image", "video_frame"}:
            problems.append(f"invalid source_type: {report.get('source_type')}")
        return problems
