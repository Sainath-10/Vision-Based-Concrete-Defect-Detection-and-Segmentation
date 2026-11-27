"""Tests for the image report schema and persistence."""

from __future__ import annotations

from pathlib import Path

from pipeline.report_generator import REQUIRED_REPORT_FIELDS, ReportGenerator
from utils.file_utils import read_json


def test_saved_report_matches_schema(pipeline, normal_image, config):
    result = pipeline.inspect(normal_image, "report_test.png", save=True)
    payload = read_json(result.report_path)

    for field in REQUIRED_REPORT_FIELDS:
        assert field in payload, field
    assert ReportGenerator.validate(payload) == []
    assert payload["overall_status"] == "NORMAL"
    assert payload["source_type"] == "image"
    assert payload["filename"] == "report_test.png"
    assert payload["classification"]["display_label"] == "Normal"
    assert payload["segmentation"]["performed"] is False
    assert payload["total_inference_time_ms"] > 0
    assert payload["timestamp"].endswith("+00:00")
    assert result.report_path.is_file()
    assert (Path(config["paths"]["reports_dir"]) / f"{payload['inspection_id']}.json").is_file()


def test_crack_report_contains_segmentation_paths(pipeline, crack_image):
    result = pipeline.inspect(crack_image, "crack_paths.png", save=True)
    report = result.report
    assert report["overall_status"] == "DEFECT_DETECTED"
    assert report["classification"]["predicted_class"] == "Crack"
    assert report["segmentation"]["performed"] is True
    assert report["segmentation"]["mask_path"].endswith("mask.png")
    assert report["segmentation"]["overlay_path"].endswith("overlay.png")
    assert report["output_directory"]
    assert report["report_path"].endswith("report.json")


def test_report_contains_all_six_probabilities(pipeline, normal_image):
    report = pipeline.inspect(normal_image, "probabilities.png", save=False).report
    assert set(report["classification"]["probabilities"]) == {
        "Crack",
        "Spallation",
        "Efflorescence",
        "ExposedBars",
        "CorrosionStain",
        "Background",
    }
    assert set(report["classification"]["display_probabilities"]) == {
        "Crack",
        "Spalling",
        "Efflorescence",
        "Exposed Rebars",
        "Rust",
        "Normal",
    }


def test_validate_rejects_bad_status_and_bad_performed_flag():
    problems = ReportGenerator.validate(
        {
            "inspection_id": "x",
            "timestamp": "2026-01-01T00:00:00+00:00",
            "source_type": "image",
            "filename": "x.png",
            "overall_status": "MAYBE",
            "classification": {"performed": False},
            "segmentation": {"performed": "no"},
            "total_inference_time_ms": 1.0,
        }
    )
    assert any("invalid overall_status" in problem for problem in problems)
    assert any("segmentation.performed" in problem for problem in problems)
