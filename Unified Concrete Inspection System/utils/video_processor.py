"""Video metadata, sampled frame inspection and annotated video generation.

Inspections can run on every frame or at a fixed interval (for example one
frame every two seconds). Every source frame is still written to the annotated
video at the source resolution and frame rate; between inspections the most
recent segmentation mask and classification label are held over the footage.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from pipeline.errors import VideoProcessingError
from pipeline.inspection_pipeline import InspectionPipeline
from utils.file_utils import ensure_dir, make_id, relative_to, write_json, zip_paths
from utils.labels import DEFECT_CLASSES, color_for, display_name
from utils.validation import validate_video_path


def probe_video(path: str | Path) -> dict[str, Any]:
    """Read metadata and verify that at least one frame can be decoded."""
    video_path = validate_video_path(path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise VideoProcessingError(f"OpenCV could not open the video: {video_path.name}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise VideoProcessingError("The video contains no decodable frames.")
    finally:
        capture.release()

    fps_valid = math.isfinite(fps) and fps > 0
    safe_fps = fps if fps_valid else 25.0
    duration = frame_count / safe_fps if frame_count > 0 else None
    return {
        "filename": video_path.name,
        "fps": round(safe_fps, 3),
        "fps_reported": round(fps, 3) if fps_valid else None,
        "frame_count": frame_count if frame_count > 0 else None,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 2) if duration is not None else None,
        "size_bytes": video_path.stat().st_size,
        "fps_estimated": not fps_valid,
    }


def sampling_step(fps: float, sampling_interval_seconds: float | None) -> int:
    """Return the frame step for an interval, or 1 when every frame is inspected."""
    if not sampling_interval_seconds or sampling_interval_seconds <= 0:
        return 1
    safe_fps = fps if math.isfinite(fps) and fps > 0 else 25.0
    return max(1, int(round(float(sampling_interval_seconds) * safe_fps)))


def expected_inspections(frame_count: int | None, fps: float, step: int) -> int | None:
    """Estimate how many model inspections a clip will require."""
    if not frame_count or step <= 0:
        return None
    return math.ceil(int(frame_count) / step)


def _timestamp_label(seconds: float) -> str:
    minutes, remaining = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes):02d}:{remaining:04.1f}"


def _hex_to_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return (blue, green, red)


def _ffmpeg_executable() -> str | None:
    """Return a usable FFmpeg binary, preferring the bundled imageio-ffmpeg build."""
    try:
        import imageio_ffmpeg

        executable = imageio_ffmpeg.get_ffmpeg_exe()
        if executable:
            return executable
    except (ImportError, RuntimeError, OSError):
        pass
    return shutil.which("ffmpeg")


def _draw_frame_label(frame: np.ndarray, text: str, color_bgr: tuple[int, int, int]) -> None:
    """Draw a compact class/timestamp strip without changing the frame size."""
    height, width = frame.shape[:2]
    scale = max(0.42, min(0.72, width / 1100.0))
    thickness = max(1, int(round(scale * 2)))
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    bar_height = min(height, text_height + baseline + 12)
    cv2.rectangle(frame, (0, 0), (min(width, text_width + 20), bar_height), color_bgr, -1)
    cv2.putText(
        frame,
        text,
        (10, text_height + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _blend_mask(
    frame: np.ndarray,
    mask: np.ndarray | None,
    color_bgr: tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    """Blend a held binary mask over a frame, keeping the frame size unchanged."""
    if mask is None:
        return frame
    pixels = mask > 0
    if not pixels.any():
        return frame
    if pixels.shape != frame.shape[:2]:
        pixels = (
            cv2.resize(
                pixels.astype(np.uint8),
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    overlay = frame.copy()
    overlay[pixels] = color_bgr
    return cv2.addWeighted(
        overlay, max(0.0, min(1.0, alpha)), frame, 1.0 - max(0.0, min(1.0, alpha)), 0.0
    )


def _validate_output_video(path: Path) -> dict[str, Any]:
    """Open the encoded file and confirm that frames can actually be decoded."""
    if not path.is_file() or path.stat().st_size == 0:
        raise VideoProcessingError("The annotated video file was not created.")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoProcessingError("The annotated video could not be opened for validation.")
    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise VideoProcessingError("The annotated video contains no decodable frames.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(frame.shape[1])
        height = int(frame.shape[0])
    finally:
        capture.release()

    fps_valid = math.isfinite(fps) and fps > 0
    return {
        "path": str(path),
        "width": width,
        "height": height,
        "fps": round(fps, 3) if fps_valid else None,
        "frame_count": frame_count if frame_count > 0 else None,
        "duration_seconds": round(frame_count / fps, 2) if fps_valid and frame_count else None,
        "size_bytes": path.stat().st_size,
    }


class _AnnotatedVideoWriter:
    """Encode BGR frames to H.264 MP4 through FFmpeg, falling back to OpenCV."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float) -> None:
        self.path = path
        self.size = size
        self.fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        self.codec = "mp4v"
        self.error: str | None = None
        self._process: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None

        executable = _ffmpeg_executable()
        if executable:
            command = [
                executable,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{size[0]}x{size[1]}",
                "-r",
                f"{self.fps}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ]
            try:
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self.codec = "h264"
            except OSError:
                self._process = None

        if self._process is None:
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size
            )
            if not writer.isOpened():
                raise VideoProcessingError(
                    "Could not open a video writer for the annotated output."
                )
            self._writer = writer

    def write(self, frame: np.ndarray) -> None:
        if self.error:
            return
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        if self._process is not None:
            try:
                self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
            except (BrokenPipeError, OSError, ValueError) as exc:
                self.error = f"FFmpeg stopped accepting frames: {exc}"
        elif self._writer is not None:
            self._writer.write(frame)

    def close(self) -> str | None:
        if self._process is not None:
            try:
                if self._process.stdin is not None:
                    self._process.stdin.close()
            except OSError:
                pass
            stderr = b""
            if self._process.stderr is not None:
                stderr = self._process.stderr.read()
            return_code = self._process.wait()
            if return_code != 0 and not self.error:
                detail = stderr.decode("utf-8", errors="replace").strip()[:400]
                self.error = f"FFmpeg exited with code {return_code}: {detail}"
        if self._writer is not None:
            self._writer.release()
        if self.error:
            try:
                self.path.unlink()
            except OSError:
                pass
        return self.error


def process_video(
    video_path: str | Path,
    pipeline: InspectionPipeline,
    *,
    output_root: str | Path | None = None,
    display_name_override: str | None = None,
    sampling_interval_seconds: float | None = None,
    progress_callback: Callable[[int, int, int, str], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Inspect sampled frames and write every source frame to an annotated video.

    ``sampling_interval_seconds`` controls how often the models run (``None`` or
    ``0`` inspects every frame). The output keeps the source frame count, frame
    rate and duration; the last segmentation mask is held between inspections.
    """
    config = pipeline.config
    video_cfg = config.get("video", {})

    metadata = probe_video(video_path)
    max_duration = float(video_cfg.get("max_duration_seconds", 600))
    if metadata["duration_seconds"] and metadata["duration_seconds"] > max_duration:
        raise VideoProcessingError(
            f"Video duration {metadata['duration_seconds']:.0f}s exceeds the "
            f"{max_duration:.0f}s limit. Trim the video or raise video.max_duration_seconds."
        )
    max_processed = int(video_cfg.get("max_processed_frames", 1800))
    if metadata["frame_count"] and metadata["frame_count"] > max_processed:
        raise VideoProcessingError(
            f"Video contains {metadata['frame_count']:,} frames, above the "
            f"{max_processed:,}-frame processing limit. Trim the video or raise "
            "video.max_processed_frames."
        )

    base_dir = Path(config["_base_dir"])
    output_base = Path(output_root) if output_root else Path(config["paths"]["videos_dir"])
    video_id = make_id("VID")
    output_dir = ensure_dir(output_base / video_id)
    frames_dir = ensure_dir(output_dir / "frames")
    annotated_output = output_dir / "annotated.mp4"

    trigger_class = config.get("pipeline", {}).get("segmentation_trigger_class", "Crack")
    overlay_color = tuple(config.get("segmentation", {}).get("overlay_color", (220, 38, 38)))
    overlay_alpha = float(config.get("segmentation", {}).get("overlay_alpha", 0.55))
    overlay_bgr = (
        int(overlay_color[2]),
        int(overlay_color[1]),
        int(overlay_color[0]),
    )
    interval = (
        float(sampling_interval_seconds)
        if sampling_interval_seconds and sampling_interval_seconds > 0
        else None
    )
    fps = float(metadata["fps"])
    step = sampling_step(fps, interval)
    total_expected = int(metadata["frame_count"] or 0)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise VideoProcessingError(f"Could not open video: {Path(video_path).name}")

    frames: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    class_counts = {display_name(name): 0 for name in [*DEFECT_CLASSES, "Background"]}
    crack_frame_dirs: set[Path] = set()
    writer: _AnnotatedVideoWriter | None = None
    annotated_info: dict[str, Any] | None = None
    annotated_error: str | None = None
    cancelled = False
    segmented_frames = 0
    index = 0
    current_mask: np.ndarray | None = None
    current_label = "Awaiting inspection"
    current_confidence = 0.0
    current_color = _hex_to_bgr("#475569")
    started = time.perf_counter()

    try:
        while True:
            if cancel_callback is not None and cancel_callback():
                cancelled = True
                break

            ok, bgr = capture.read()
            if not ok or bgr is None:
                break

            timestamp = index / fps
            is_inspection = index % step == 0
            status = "SKIPPED"

            if writer is None:
                writer = _AnnotatedVideoWriter(
                    annotated_output, (bgr.shape[1], bgr.shape[0]), fps
                )

            if is_inspection:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frame_image = Image.fromarray(rgb)
                try:
                    result = pipeline.inspect(
                        frame_image,
                        filename=f"frame_{index:06d}.png",
                        save=False,
                        source_type="video_frame",
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(
                        {
                            "frame_index": index,
                            "timestamp_seconds": round(timestamp, 3),
                            "stage": "inspection",
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    )
                    current_mask = None
                    current_label = "Inspection error"
                    current_confidence = 0.0
                    current_color = _hex_to_bgr("#475569")
                    error_frame = bgr.copy()
                    _draw_frame_label(
                        error_frame,
                        f"{_timestamp_label(timestamp)}  Inspection error",
                        (90, 100, 107),
                    )
                    writer.write(error_frame)
                    if progress_callback:
                        progress_callback(index + 1, total_expected, index, "ERROR")
                    index += 1
                    continue

                report = result.report
                classification = report.get("classification", {})
                segmentation = report.get("segmentation", {})
                predicted = str(classification.get("predicted_class", "Unknown"))
                label = display_name(predicted)
                confidence = classification.get("confidence")
                confidence_value = (
                    float(confidence) if isinstance(confidence, (int, float)) else 0.0
                )
                class_counts[label] = class_counts.get(label, 0) + 1
                status = str(report.get("overall_status", ""))

                is_crack = predicted == trigger_class
                segmentation_performed = bool(is_crack and segmentation.get("performed"))
                if segmentation_performed:
                    segmented_frames += 1
                    mask_visual = result.visuals.get("mask")
                    current_mask = (
                        np.asarray(mask_visual) if mask_visual is not None else None
                    )
                else:
                    current_mask = None
                current_label = label
                current_confidence = confidence_value
                current_color = _hex_to_bgr(color_for(predicted))

                for error in report.get("errors") or []:
                    errors.append(
                        {
                            "frame_index": index,
                            "timestamp_seconds": round(timestamp, 3),
                            "stage": error.get("stage", "inspection"),
                            "message": error.get("message", "Unknown frame error."),
                        }
                    )

                frame_dir = frames_dir / f"frame_{index:06d}"
                original_path: Path | None = None
                annotated_path: Path | None = None
                mask_path: Path | None = None
                overlay_path: Path | None = None
                annotated_bgr = _blend_mask(bgr.copy(), current_mask, overlay_bgr, overlay_alpha)
                _draw_frame_label(
                    annotated_bgr,
                    f"{_timestamp_label(timestamp)}  {label}  {confidence_value:.1%}",
                    current_color,
                )
                writer.write(annotated_bgr)
                if report.get("overall_status") == "DEFECT_DETECTED":
                    ensure_dir(frame_dir)
                    original_path = frame_dir / "original.png"
                    annotated_path = frame_dir / "annotated.png"
                    Image.fromarray(rgb).save(original_path)
                    Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)).save(
                        annotated_path
                    )
                    if segmentation_performed:
                        mask_visual = result.visuals.get("mask")
                        overlay_visual = result.visuals.get("segmentation_overlay")
                        if mask_visual is not None:
                            mask_path = frame_dir / "mask.png"
                            mask_visual.save(mask_path)
                        if overlay_visual is not None:
                            overlay_path = frame_dir / "overlay.png"
                            overlay_visual.save(overlay_path)
                    if is_crack:
                        crack_frame_dirs.add(frame_dir)

                frames.append(
                    {
                        "frame_number": index,
                        "timestamp_seconds": round(timestamp, 3),
                        "timestamp_label": _timestamp_label(timestamp),
                        "predicted_class": predicted,
                        "display_label": label,
                        "confidence": confidence,
                        "classification_inference_time_ms": classification.get(
                            "inference_time_ms"
                        ),
                        "segmentation_performed": segmentation_performed,
                        "segmentation_inference_time_ms": segmentation.get(
                            "inference_time_ms"
                        ),
                        "crack_pixel_percentage": segmentation.get(
                            "crack_pixel_percentage"
                        ),
                        "overall_status": report.get("overall_status"),
                        "report_path": None,
                        "original_path": relative_to(original_path, base_dir)
                        if original_path
                        else None,
                        "annotated_path": relative_to(annotated_path, base_dir)
                        if annotated_path
                        else None,
                        "mask_path": relative_to(mask_path, base_dir) if mask_path else None,
                        "overlay_path": relative_to(overlay_path, base_dir)
                        if overlay_path
                        else None,
                    }
                )
            else:
                # Between inspections, carry the last mask/label over the frame so
                # the annotated video keeps the original timing and frame count.
                annotated_bgr = _blend_mask(bgr.copy(), current_mask, overlay_bgr, overlay_alpha)
                _draw_frame_label(
                    annotated_bgr,
                    f"{_timestamp_label(timestamp)}  {current_label}  "
                    f"{current_confidence:.1%}",
                    current_color,
                )
                writer.write(annotated_bgr)

            if progress_callback:
                progress_callback(index + 1, total_expected, index, status)
            index += 1
    finally:
        capture.release()
        if writer is not None:
            annotated_error = writer.close()
            if annotated_error is None:
                try:
                    annotated_info = _validate_output_video(annotated_output)
                    annotated_info["codec"] = writer.codec
                    annotated_info["browser_compatible"] = writer.codec == "h264"
                except VideoProcessingError as exc:
                    annotated_error = str(exc)
                    annotated_info = None

    total_frames = index
    crack_frames = [frame for frame in frames if frame["predicted_class"] == trigger_class]
    normal_frames = [frame for frame in frames if frame["predicted_class"] == "Background"]

    crack_zip_path: Path | None = None
    if crack_frame_dirs:
        files = [
            path
            for directory in sorted(crack_frame_dirs)
            for path in directory.rglob("*")
            if path.is_file()
        ]
        crack_zip_path = output_dir / "crack_frames.zip"
        zip_paths(files, crack_zip_path, base=output_dir)

    if annotated_error:
        errors.append({"stage": "annotated_video", "message": annotated_error})

    total_ms = (time.perf_counter() - started) * 1000.0
    summary = {
        "video_id": video_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_type": "video",
        "video_name": display_name_override or Path(video_path).name,
        "source_path": str(Path(video_path).resolve()),
        "metadata": metadata,
        "settings": {
            "sampling_interval_seconds": interval,
            "sampling_mode": "interval" if interval else "every_frame",
            "frame_step": step,
            "output_fps": fps,
            "annotated_video": True,
        },
        "total_frames": total_frames,
        "frames_processed": total_frames,
        "frames_inspected": len(frames),
        "frames_classified": len(frames),
        "crack_frames": len(crack_frames),
        "crack_frames_segmented": segmented_frames,
        "normal_frames": len(normal_frames),
        "other_defect_frames": len(frames) - len(crack_frames) - len(normal_frames),
        "class_distribution": class_counts,
        "cancelled": cancelled,
        "frames": frames,
        "errors": errors,
        "annotated_video_path": relative_to(annotated_output, base_dir)
        if annotated_info
        else None,
        "annotated_video": annotated_info,
        "annotated_video_error": annotated_error,
        "crack_frames_zip": relative_to(crack_zip_path, base_dir) if crack_zip_path else None,
        "output_directory": relative_to(output_dir, base_dir),
        "total_processing_time_ms": round(total_ms, 2),
    }
    summary_path = output_dir / "summary.json"
    summary["summary_path"] = relative_to(summary_path, base_dir)
    write_json(summary, summary_path)
    write_json(summary, Path(config["paths"]["reports_dir"]) / f"{video_id}_summary.json")
    return summary
