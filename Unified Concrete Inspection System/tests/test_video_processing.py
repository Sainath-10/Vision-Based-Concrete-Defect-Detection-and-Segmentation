"""Tests for sampled video inspection and annotated video generation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from pipeline.errors import VideoProcessingError
from utils.file_utils import read_json
from utils.validation import ValidationError
from utils.video_processor import probe_video, process_video


@pytest.fixture()
def synthetic_normal_video(tmp_path, normal_image) -> Path:
    path = tmp_path / "normal.mp4"
    frame = np.asarray(normal_image.resize((320, 240)))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("OpenCV mp4v writer is unavailable on this machine.")
    for _ in range(20):
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


@pytest.fixture()
def sampling_video(tmp_path) -> Path:
    """Six seconds at 10 fps, every frame the same light surface."""
    path = tmp_path / "sampling.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    if not writer.isOpened():
        pytest.skip("OpenCV mp4v writer is unavailable on this machine.")
    frame = np.full((240, 320, 3), 180, dtype=np.uint8)
    for _ in range(60):
        writer.write(frame)
    writer.release()
    return path


class _StubPipeline:
    """Deterministic stand-in that records which frames the models would inspect."""

    def __init__(self, config, normal_after: int | None = None) -> None:
        self.config = config
        self.calls: list[str] = []
        self.normal_after = normal_after

    def inspect(self, image, filename="frame.png", *, save=False, source_type="image"):
        self.calls.append(filename)
        is_crack = self.normal_after is None or len(self.calls) <= self.normal_after
        mask = np.zeros((image.height, image.width), dtype=np.uint8)
        if is_crack:
            mask[20:80, 20:100] = 1
        return SimpleNamespace(
            report={
                "classification": {
                    "predicted_class": "Crack" if is_crack else "Background",
                    "confidence": 0.9 if is_crack else 0.8,
                    "inference_time_ms": 1.0,
                },
                "segmentation": {
                    "performed": is_crack,
                    "crack_pixel_percentage": 1.5 if is_crack else None,
                    "inference_time_ms": 1.0,
                },
                "overall_status": "DEFECT_DETECTED" if is_crack else "NORMAL",
                "errors": [],
            },
            visuals={
                "mask": Image.fromarray(mask * 255, mode="L"),
                "segmentation_overlay": image,
            },
        )


def _red_ratio(frame: np.ndarray) -> float:
    red = frame[:, :, 2].astype(int)
    green = frame[:, :, 1].astype(int)
    return float(np.mean((red > 140) & (red > green + 40)))


def _decode_all(path: Path) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), f"Output video could not be opened: {path}"
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames.append(frame)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    return frames, fps


def test_probe_video(synthetic_normal_video):
    metadata = probe_video(synthetic_normal_video)
    assert metadata["filename"] == "normal.mp4"
    assert metadata["width"] == 320
    assert metadata["height"] == 240
    assert metadata["fps"] == pytest.approx(10.0, rel=0.05)
    assert metadata["frame_count"] == 20
    assert metadata["duration_seconds"] == pytest.approx(2.0, rel=0.05)


def test_probe_rejects_invalid_file(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_text("not a video")
    with pytest.raises((VideoProcessingError, ValidationError)):
        probe_video(path)


def test_frame_limit_is_reported(pipeline, synthetic_normal_video, tmp_path):
    pipeline.config["video"]["max_processed_frames"] = 10
    try:
        with pytest.raises(VideoProcessingError, match="processing limit"):
            process_video(
                synthetic_normal_video,
                pipeline,
                output_root=tmp_path / "videos",
            )
    finally:
        pipeline.config["video"]["max_processed_frames"] = 1800


def test_normal_video_writes_playable_annotated_video(
    pipeline, synthetic_normal_video, tmp_path
):
    progress = []

    def on_progress(done, total, index, status):
        progress.append((done, total, index, status))

    summary = process_video(
        synthetic_normal_video,
        pipeline,
        output_root=tmp_path / "videos",
        progress_callback=on_progress,
    )
    assert summary["frames_processed"] == 20
    assert summary["total_frames"] == 20
    assert summary["frames_inspected"] == 20
    assert summary["frames_classified"] == 20
    assert summary["settings"]["sampling_mode"] == "every_frame"
    assert summary["settings"]["sampling_interval_seconds"] is None
    assert summary["normal_frames"] == 20
    assert summary["crack_frames"] == 0
    assert summary["crack_frames_segmented"] == 0
    assert summary["class_distribution"]["Normal"] == 20
    assert summary["cancelled"] is False
    assert summary["crack_frames_zip"] is None
    assert progress and progress[-1][0] == 20

    summary_path = Path(summary["summary_path"])
    assert summary_path.is_file()
    payload = read_json(summary_path)
    assert payload["video_id"] == summary["video_id"]

    for frame in summary["frames"]:
        assert frame["predicted_class"] == "Background"
        assert frame["display_label"] == "Normal"
        assert frame["segmentation_performed"] is False
        assert frame["classification_inference_time_ms"] >= 0

    assert summary["annotated_video_path"]
    annotated = Path(summary["annotated_video_path"])
    assert annotated.is_file() and annotated.stat().st_size > 0
    info = summary["annotated_video"]
    assert info["width"] == 320 and info["height"] == 240
    assert info["fps"] == pytest.approx(10.0, rel=0.05)
    assert info["frame_count"] == pytest.approx(20, abs=2)

    frames, fps = _decode_all(annotated)
    assert len(frames) == pytest.approx(20, abs=2)
    assert fps == pytest.approx(10.0, rel=0.05)
    assert frames[0].shape[:2] == (240, 320)


def test_crack_video_marks_crack_frames(pipeline, test_videos_dir, tmp_path):
    video = test_videos_dir / "crack_closeup_01.mp4"
    if not video.is_file():
        pytest.skip("Bundled crack test video is unavailable.")
    source = probe_video(video)
    summary = process_video(
        video,
        pipeline,
        output_root=tmp_path / "videos",
    )
    assert summary["frames_processed"] == source["frame_count"]
    assert summary["crack_frames"] >= 1
    assert summary["crack_frames_segmented"] == summary["crack_frames"]
    assert summary["crack_frames_zip"]
    zip_path = Path(summary["crack_frames_zip"])
    assert zip_path.is_file() and zip_path.stat().st_size > 0

    crack_frames = [frame for frame in summary["frames"] if frame["predicted_class"] == "Crack"]
    for frame in crack_frames:
        assert frame["segmentation_performed"] is True
        assert frame["segmentation_inference_time_ms"] >= 0
        assert frame["mask_path"].endswith("mask.png")
        assert frame["overlay_path"].endswith("overlay.png")
        assert Path(frame["annotated_path"]).is_file()

    non_crack_frames = [
        frame for frame in summary["frames"] if frame["predicted_class"] != "Crack"
    ]
    for frame in non_crack_frames:
        assert frame["segmentation_performed"] is False

    assert summary["annotated_video_path"]
    annotated = Path(summary["annotated_video_path"])
    assert annotated.is_file() and annotated.stat().st_size > 0
    info = summary["annotated_video"]
    assert info["width"] == source["width"]
    assert info["height"] == source["height"]
    assert info["fps"] == pytest.approx(source["fps"], rel=0.05)
    assert info["duration_seconds"] == pytest.approx(source["duration_seconds"], rel=0.1)

    frames, fps = _decode_all(annotated)
    assert len(frames) == pytest.approx(source["frame_count"], abs=2)
    assert fps == pytest.approx(source["fps"], rel=0.05)

    # The crack overlay is red and must be present on crack frames but is derived
    # from the segmentation mask, so it covers only part of the frame.
    crack_entries = [i for i, frame in enumerate(summary["frames"]) if frame["predicted_class"] == "Crack"]
    sample = frames[min(crack_entries[0], len(frames) - 1)]
    red_ratio = float(
        np.mean(
            (sample[:, :, 2].astype(int) > 140)
            & (sample[:, :, 2].astype(int) > sample[:, :, 1].astype(int) + 40)
        )
    )
    assert 0.0 < red_ratio < 0.9


@pytest.mark.parametrize(
    ("interval", "expected"),
    [(1.0, 6), (2.0, 3), (5.0, 2)],
)
def test_sampling_interval_controls_model_runs(
    config, sampling_video, tmp_path, interval, expected
):
    stub = _StubPipeline(config)
    summary = process_video(
        sampling_video,
        stub,
        output_root=tmp_path / f"videos_{interval}",
        sampling_interval_seconds=interval,
    )

    step = max(1, int(round(interval * 10.0)))
    inspected_frames = [frame["frame_number"] for frame in summary["frames"]]
    assert inspected_frames == list(range(0, 60, step))
    assert len(stub.calls) == expected
    assert summary["frames_inspected"] == expected
    assert summary["frames_classified"] == expected
    assert summary["total_frames"] == 60
    assert summary["frames_processed"] == 60
    assert summary["settings"]["sampling_interval_seconds"] == interval
    assert summary["settings"]["sampling_mode"] == "interval"
    assert summary["crack_frames"] == expected
    assert summary["crack_frames_segmented"] == expected

    info = summary["annotated_video"]
    assert info["fps"] == pytest.approx(10.0, rel=0.05)
    assert info["frame_count"] == pytest.approx(60, abs=2)
    assert info["duration_seconds"] == pytest.approx(6.0, rel=0.05)


def test_held_mask_keeps_overlay_between_inspections(config, sampling_video, tmp_path):
    stub = _StubPipeline(config)
    summary = process_video(
        sampling_video,
        stub,
        output_root=tmp_path / "videos_hold",
        sampling_interval_seconds=2.0,
    )
    frames, fps = _decode_all(Path(summary["annotated_video_path"]))
    assert len(frames) == pytest.approx(60, abs=2)
    assert fps == pytest.approx(10.0, rel=0.05)

    # Frame 10 sits between inspections at frames 0 and 20 but must still carry
    # the held crack mask from the previous inspection.
    assert 0.01 < _red_ratio(frames[10]) < 0.3
    assert 0.01 < _red_ratio(frames[19]) < 0.3


def test_normal_inspection_clears_held_mask(config, sampling_video, tmp_path):
    stub = _StubPipeline(config, normal_after=1)
    summary = process_video(
        sampling_video,
        stub,
        output_root=tmp_path / "videos_clear",
        sampling_interval_seconds=2.0,
    )
    frames, _ = _decode_all(Path(summary["annotated_video_path"]))
    assert _red_ratio(frames[10]) > 0.01
    assert _red_ratio(frames[40]) < 0.005


def test_video_cancellation(pipeline, synthetic_normal_video, tmp_path):
    summary = process_video(
        synthetic_normal_video,
        pipeline,
        output_root=tmp_path / "videos",
        cancel_callback=lambda: True,
    )
    assert summary["cancelled"] is True
    assert summary["frames_processed"] == 0
    assert Path(summary["summary_path"]).is_file()
