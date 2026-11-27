"""Tests for multi-class-first routing and conditional segmentation."""

from __future__ import annotations

import pytest

from pipeline.report_generator import ReportGenerator


def test_normal_image_skips_segmentation(pipeline, normal_image):
    result = pipeline.inspect(normal_image, "normal.png", save=False)
    report = result.report
    assert report["overall_status"] == "NORMAL"
    assert report["classification"]["predicted_class"] == "Background"
    assert report["classification"]["display_label"] == "Normal"
    assert report["stages"]["classification"]["status"] == "completed"
    assert report["stages"]["segmentation"]["status"] == "skipped"
    assert report["segmentation"]["performed"] is False
    assert "only when the predicted class is Crack" in report["segmentation"]["reason"]
    assert "mask" not in result.visuals
    assert "segmentation_overlay" not in result.visuals
    assert result.artifacts == {}
    assert ReportGenerator.validate(report) == []


def test_crack_image_runs_classification_and_segmentation(pipeline, crack_image):
    result = pipeline.inspect(crack_image, "crack.png", save=False)
    report = result.report
    assert report["classification"]["predicted_class"] == "Crack"
    assert report["overall_status"] == "DEFECT_DETECTED"
    assert report["stages"]["classification"]["status"] == "completed"
    assert report["stages"]["segmentation"]["status"] == "completed"
    assert report["segmentation"]["performed"] is True
    assert report["segmentation"]["crack_pixel_percentage"] >= 0
    assert "mask" in result.visuals
    assert "segmentation_overlay" in result.visuals
    assert report["errors"] == []
    assert ReportGenerator.validate(report) == []


def test_other_defect_skips_segmentation(pipeline, spalling_image):
    result = pipeline.inspect(spalling_image, "spalling.png", save=False)
    report = result.report
    assert report["classification"]["predicted_class"] == "Spallation"
    assert report["overall_status"] == "DEFECT_DETECTED"
    assert report["stages"]["segmentation"]["status"] == "skipped"
    assert report["segmentation"]["performed"] is False
    assert "Spalling" in report["segmentation"]["reason"]
    assert "mask" not in result.visuals


def test_exposed_rebar_is_not_treated_as_crack(pipeline, exposed_image):
    report = pipeline.inspect(exposed_image, "exposed.png", save=False).report
    assert report["classification"]["predicted_class"] == "ExposedBars"
    assert report["classification"]["display_label"] == "Exposed Rebars"
    assert report["segmentation"]["performed"] is False


@pytest.mark.parametrize(
    ("key", "expected"),
    [("efflorescence", "Efflorescence"), ("rust", "CorrosionStain")],
)
def test_remaining_defect_classes_skip_segmentation(pipeline, sample_images, key, expected):
    from PIL import Image

    image = Image.open(sample_images[key]).convert("RGB")
    report = pipeline.inspect(image, f"{key}.png", save=False).report
    assert report["classification"]["predicted_class"] == expected
    assert report["overall_status"] == "DEFECT_DETECTED"
    assert report["segmentation"]["performed"] is False


def test_ui_label_and_colour_contract():
    from utils.labels import DEFECT_CLASSES, color_for, display_name

    assert display_name("Background") == "Normal"
    assert color_for("Background") == "#15803d"
    assert all(color_for(name) == "#b42318" for name in DEFECT_CLASSES)


def test_pipeline_rejects_non_image(pipeline):
    with pytest.raises(TypeError):
        pipeline.inspect("not an image", "bad.png")


def test_saved_crack_result_writes_all_artifacts(pipeline, crack_image):
    result = pipeline.inspect(crack_image, "saved_crack.png", save=True)
    assert result.inspection_dir is not None
    assert result.report_path is not None
    assert result.report_path.is_file()
    for key in ("original", "annotated", "mask", "overlay", "report"):
        assert key in result.artifacts, key
        assert result.artifacts[key].is_file(), key
    assert ReportGenerator.validate(result.report) == []


def test_saved_normal_result_has_no_mask_artifact(pipeline, normal_image):
    result = pipeline.inspect(normal_image, "saved_normal.png", save=True)
    assert result.artifacts["original"].is_file()
    assert result.artifacts["annotated"].is_file()
    assert result.artifacts["report"].is_file()
    assert "mask" not in result.artifacts
    assert "overlay" not in result.artifacts
