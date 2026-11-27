"""Verify the real checkpoint contracts and original preprocessing."""

from __future__ import annotations

import numpy as np

from pipeline.report_generator import ReportGenerator


def test_checkpoint_files_exist(pipeline):
    status = pipeline.registry.checkpoint_status()
    assert set(status) == {"multiclass", "segmentation"}
    for name, entry in status.items():
        assert entry["exists"], f"Missing checkpoint: {name} at {entry['path']}"
    pipeline.registry.ensure_available()


def test_multiclass_classes_come_from_checkpoint(pipeline, crack_image):
    assert pipeline.registry.multiclass.classes == [
        "Crack",
        "Spallation",
        "Efflorescence",
        "ExposedBars",
        "CorrosionStain",
        "Background",
    ]
    payload = pipeline.registry.multiclass.predict(crack_image)
    assert set(payload["probabilities"]) == set(pipeline.registry.multiclass.classes)
    assert all(0.0 <= value <= 1.0 for value in payload["probabilities"].values())
    assert payload["prediction"] in payload["probabilities"]
    assert 0.0 <= payload["confidence"] <= 1.0


def test_multiclass_is_multilabel_not_softmax(pipeline, crack_image):
    payload = pipeline.registry.multiclass.predict(crack_image)
    assert "do not sum" in payload["labeling"]
    assert abs(sum(payload["probabilities"].values()) - 1.0) > 1e-4
    active = [
        name
        for name, value in payload["probabilities"].items()
        if name != "Background" and value >= payload["threshold"]
    ]
    assert payload["active_defects"] == active
    if payload["prediction"] != "Background":
        assert payload["prediction"] in active


def test_classifier_preprocessing_shape(pipeline, normal_image):
    tensor = pipeline.registry.multiclass.preprocess(normal_image)
    assert tuple(tensor.shape) == (1, 3, 224, 224)
    assert tensor.device.type == pipeline.registry.multiclass.device.type


def test_segmenter_produces_mask_and_probability_map(pipeline, crack_image):
    payload = pipeline.registry.segmenter.predict(crack_image)
    mask = payload["mask"]
    probabilities = payload["probability_map"]
    assert mask.shape == (256, 256)
    assert probabilities.shape == (256, 256)
    assert mask.dtype == np.bool_
    assert 0.0 <= payload["crack_pixel_percentage"] <= 100.0
    assert payload["crack_pixel_count"] == int(mask.sum())
    assert payload["total_pixels"] == 256 * 256
    assert payload["inference_time_ms"] >= 0


def test_report_schema_validator(pipeline, normal_image):
    result = pipeline.inspect(normal_image, "schema.png", save=False)
    assert ReportGenerator.validate(result.report) == []


def test_report_schema_validator_detects_missing_fields():
    problems = ReportGenerator.validate({})
    assert len(problems) >= 8
    assert any("missing field" in problem for problem in problems)
    assert any("overall_status" in problem for problem in problems)
