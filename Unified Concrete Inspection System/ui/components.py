"""Streamlit display helpers. Inference never happens in this module."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from utils.labels import DEFECT_CLASSES, color_for, display_name

STATUS_CLASS = {"NORMAL": "normal", "DEFECT_DETECTED": "defect", "ERROR": "error"}

VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
}


# --------------------------------------------------------------------------- chrome
def render_app_header(page_title: str, compute_label: str) -> None:
    """Compact application header shared by both workspaces."""
    st.markdown(
        '<div class="app-header">'
        '<div class="app-header-left">'
        '<div class="app-eyebrow">Concrete Defect Detection <span>/</span> Structural Inspection</div>'
        f"<h1>{html.escape(page_title)}</h1>"
        "</div>"
        '<div class="app-header-right">'
        '<div class="app-id">CSI · v2.1</div>'
        '<div class="status-pill"><span class="status-dot"></span>'
        f"Local inference · {html.escape(compute_label)}</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    st.markdown(
        '<div class="side-brand">'
        '<span class="side-mark">CD</span>'
        '<span class="side-brand-copy">'
        '<span class="side-name">Concrete Defect Detection</span>'
        '<span class="side-sub">Structural inspection system</span>'
        "</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_info(config: dict[str, Any], compute_label: str) -> None:
    version = html.escape(str(config.get("project", {}).get("version", "—")))
    max_frames = int(config.get("video", {}).get("max_processed_frames", 0))
    max_minutes = int(config.get("video", {}).get("max_duration_seconds", 0)) // 60
    st.markdown(
        '<div class="side-label">Inspection pipeline</div>'
        '<div class="side-flow">'
        '<div class="side-step"><span>01</span><div><strong>Multi-class model</strong>'
        '<em>ResNet-18 · 224 × 224</em></div></div>'
        '<div class="side-step"><span>02</span><div><strong>Crack segmentation</strong>'
        '<em>U-Net · 256 × 256 · Crack only</em></div></div>'
        '<div class="side-step"><span>03</span><div><strong>Report &amp; export</strong>'
        '<em>JSON · PNG · frames</em></div></div>'
        "</div>"
        '<div class="side-label">System</div>'
        '<div class="side-meta">'
        f'<div><span>Build</span><strong>{version}</strong></div>'
        f'<div><span>Compute</span><strong>{html.escape(compute_label)}</strong></div>'
        '<div><span>Routing</span><strong>Multi-class first</strong></div>'
        "</div>"
        '<div class="side-label">Video limits</div>'
        '<div class="side-meta">'
        f'<div><span>Frames</span><strong>{max_frames:,}</strong></div>'
        f'<div><span>Duration</span><strong>{max_minutes} min</strong></div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_section(index: str, title: str, note: str = "") -> None:
    note_html = f'<div class="section-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        '<div class="section-head">'
        f'<span class="section-index">{html.escape(index)}</span>'
        f'<div class="section-title"><h2>{html.escape(title)}</h2>{note_html}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_panel_label(label: str, meta: str = "") -> None:
    meta_html = f'<span class="panel-label-meta">{html.escape(meta)}</span>' if meta else ""
    st.markdown(
        f'<div class="panel-label"><span>{html.escape(label)}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def render_meta_panel(items: list[tuple[str, Any]]) -> None:
    """Compact grid of technical key/value pairs."""
    cells = "".join(
        '<div class="meta-cell">'
        f'<div class="meta-key">{html.escape(str(key))}</div>'
        f'<div class="meta-value">{html.escape(str(value))}</div>'
        "</div>"
        for key, value in items
    )
    st.markdown(f'<div class="meta-panel">{cells}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- images
def _fit_preview(image: Image.Image, max_size: tuple[int, int]) -> Image.Image:
    """Return a display copy only; never resize the inference image."""
    preview = image.convert("RGB").copy()
    preview.thumbnail(max_size, Image.LANCZOS)
    return preview


def _preview_from_path(path: Path, max_size: tuple[int, int]) -> Image.Image | None:
    try:
        with Image.open(path) as image:
            return _fit_preview(image, max_size)
    except (OSError, ValueError):
        return None


def render_image_preview(image: Image.Image, caption: str) -> None:
    """Show a constrained preview without changing the source image."""
    preview = _fit_preview(image, (720, 440))
    st.image(preview, caption=caption, use_column_width=True)


def _show_image(image: Image.Image | None, caption: str) -> None:
    if image is None:
        return
    preview = _fit_preview(image, (620, 460))
    st.image(preview, caption=caption, use_column_width=True)


def render_status_banner(report: dict[str, Any]) -> None:
    status = str(report.get("overall_status", "ERROR"))
    css_class = STATUS_CLASS.get(status, "error")
    classification = report.get("classification", {})
    predicted = classification.get("predicted_class", "")
    confidence = classification.get("confidence")
    total_ms = report.get("total_inference_time_ms")

    meta_parts = []
    if isinstance(confidence, (int, float)):
        meta_parts.append(f"Confidence <strong>{float(confidence):.2%}</strong>")
    if isinstance(total_ms, (int, float)):
        meta_parts.append(f"Inference <strong>{float(total_ms):,.0f} ms</strong>")

    if status == "ERROR":
        title = "Inspection failed"
        meta = ""
        copy = "The inspection could not be completed."
    elif status == "NORMAL":
        title = "Normal"
        meta = (
            f'<div class="result-meta">{" · ".join(meta_parts)}</div>' if meta_parts else ""
        )
        copy = "No visible defect was identified in this inspection."
    else:
        label = display_name(str(predicted))
        title = f"{label} detected"
        meta = (
            f'<div class="result-meta">{" · ".join(meta_parts)}</div>' if meta_parts else ""
        )
        copy = f"Detected defect: {label}."

    st.markdown(
        f'<div class="result-panel {css_class}">'
        '<div class="result-kicker">Inspection result</div>'
        f'<div class="result-title">{html.escape(title)}</div>'
        f"{meta}"
        f'<div class="result-copy">{html.escape(copy)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_probability_chart(classification: dict[str, Any]) -> None:
    probabilities = classification.get("probabilities") or {}
    if not probabilities:
        st.caption("No class scores are available for this inspection.")
        return
    ordered = sorted(
        probabilities.items(),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    # Each row is emitted as a single, unindented line: Markdown would otherwise
    # treat the indented multi-line markup as a literal code block.
    rows = "".join(
        '<div class="score-row">'
        '<div class="score-label">'
        f"<span>{html.escape(display_name(class_name))}</span>"
        f'<span class="score-value">{max(0.0, min(1.0, float(value))) * 100.0:.1f}%</span>'
        "</div>"
        '<div class="score-track">'
        f'<div class="score-fill" style="width:{max(0.0, min(1.0, float(value))) * 100.0:.2f}%;'
        f'background:{color_for(class_name)};"></div>'
        "</div>"
        "</div>"
        for class_name, value in ordered
    )
    st.markdown(
        f'<div class="scores-panel">{rows}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- video
def render_video_player(path: str | Path, caption: str | None = None) -> None:
    """Play a video from its bytes so the MIME type is explicit."""
    file_path = Path(path)
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        st.error(f"Could not open the video for playback: {exc}")
        return
    st.video(
        data,
        format=VIDEO_MIME_TYPES.get(file_path.suffix.lower(), "video/mp4"),
    )
    if caption:
        st.caption(caption)


def _download(path: str | Path | None, label: str, mime: str, key: str) -> None:
    if not path:
        return
    file_path = Path(path)
    if not file_path.is_file():
        return
    st.download_button(
        label,
        data=file_path.read_bytes(),
        file_name=file_path.name,
        mime=mime,
        key=key,
    )


def interval_label(seconds: Any) -> str:
    """Human label for the inspection interval (0/None means every frame)."""
    try:
        value = float(seconds or 0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        return "Every frame"
    rounded = int(value) if abs(value - round(value)) < 1e-6 else value
    unit = "second" if rounded == 1 else "seconds"
    return f"1 frame every {rounded} {unit}"


def interval_short_label(seconds: Any) -> str:
    """Compact interval label for metrics."""
    try:
        value = float(seconds or 0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        return "Every frame"
    rounded = int(value) if abs(value - round(value)) < 1e-6 else value
    return f"1 / {rounded} s"


def _elapsed_label(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)) or seconds < 0:
        return "—"
    if seconds < 60:
        return f"{float(seconds):.1f} s"
    minutes, remainder = divmod(float(seconds), 60.0)
    return f"{int(minutes)}m {remainder:04.1f}s"


def _duration_label(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)) or seconds <= 0:
        return "—"
    minutes, remaining = divmod(float(seconds), 60.0)
    return f"{int(minutes)}:{remaining:04.1f}"


def _render_class_distribution(summary: dict[str, Any]) -> None:
    counts = summary.get("class_distribution") or {}
    order = [*DEFECT_CLASSES, "Background"]
    maximum = max((int(counts.get(display_name(name), 0)) for name in order), default=0)
    total = sum(int(counts.get(display_name(name), 0)) for name in order)
    rows = []
    for class_name in order:
        label = display_name(class_name)
        count = int(counts.get(label, 0))
        width = (count / maximum * 100.0) if maximum else 0.0
        share = (count / total * 100.0) if total else 0.0
        rows.append(
            '<div class="dist-row">'
            f'<div class="dist-name">{html.escape(label)}</div>'
            '<div class="dist-track">'
            f'<div class="dist-fill" style="width:{width:.1f}%;'
            f'background:{color_for(class_name)};"></div>'
            "</div>"
            f'<div class="dist-count">{count}</div>'
            f'<div class="dist-share">{share:.0f}%</div>'
            "</div>"
        )
    st.markdown(f'<div class="dist-panel">{"".join(rows)}</div>', unsafe_allow_html=True)
    if total:
        st.caption(f"{total:,} inspected frames · share of inspections")


def render_video_timeline(summary: dict[str, Any]) -> None:
    """Frame inspection timeline built from the actual sampled frames."""
    frames = summary.get("frames") or []
    metadata = summary.get("metadata") or {}
    annotated = summary.get("annotated_video") or {}
    duration = annotated.get("duration_seconds") or metadata.get("duration_seconds")
    if not frames or not isinstance(duration, (int, float)) or duration <= 0:
        st.caption("No inspection markers are available.")
        return

    markers = []
    for frame in frames:
        timestamp = float(frame.get("timestamp_seconds") or 0)
        left = max(0.0, min(100.0, timestamp / float(duration) * 100.0))
        predicted = frame.get("predicted_class")
        if predicted == "Crack":
            marker_class = "crack"
        elif frame.get("overall_status") == "DEFECT_DETECTED":
            marker_class = "defect"
        else:
            marker_class = "normal"
        tooltip = (
            f"{frame.get('timestamp_label', '')} · {frame.get('display_label', '')} · "
            f"{float(frame.get('confidence') or 0):.1%}"
        )
        markers.append(
            f'<span class="tl-mark {marker_class}" style="left:{left:.2f}%" '
            f'title="{html.escape(tooltip)}"></span>'
        )

    total_frames = int(summary.get("total_frames") or metadata.get("frame_count") or 0)
    st.markdown(
        '<div class="timeline">'
        '<div class="timeline-head">'
        f"<span>{len(frames):,} model inspections</span>"
        f"<span>{total_frames:,} source frames</span>"
        "</div>"
        f'<div class="timeline-track">{"".join(markers)}</div>'
        '<div class="timeline-axis">'
        "<span>00:00.0</span>"
        f"<span>{_duration_label(duration)}</span>"
        "</div>"
        '<div class="timeline-legend">'
        '<span><i class="lg crack"></i>Crack</span>'
        '<span><i class="lg defect"></i>Other defect</span>'
        '<span><i class="lg normal"></i>Normal</span>'
        '<span class="tl-note">one marker per inspected frame</span>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- results
def render_image_result(result: Any) -> None:
    """Render one inspection with segmentation only for Crack predictions."""
    report = result.report
    classification = report.get("classification", {})
    segmentation = report.get("segmentation", {})
    predicted = classification.get("predicted_class", "")
    artifacts = result.artifacts

    render_section("02", "Inspection Result", report.get("filename") or "")
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        render_status_banner(report)
        meta_items: list[tuple[str, Any]] = [
            ("Inspection ID", report.get("inspection_id", "—")),
            ("Source", report.get("image_name", "—")),
            (
                "Segmentation",
                "Performed" if segmentation.get("performed") else "Not required",
            ),
        ]
        if isinstance(report.get("total_inference_time_ms"), (int, float)):
            meta_items.append(
                ("Total inference", f"{float(report['total_inference_time_ms']):,.0f} ms")
            )
        render_meta_panel(meta_items)
    with right:
        render_panel_label("Class Confidence", "all six model classes")
        render_probability_chart(classification)

    if report.get("errors"):
        with st.expander("Processing errors"):
            for error in report["errors"]:
                st.write(f"{error.get('stage')}: {error.get('message')}")

    if predicted == "Crack":
        render_section(
            "03",
            "Segmentation Analysis",
            "Crack mask computed at the original image resolution",
        )
        if segmentation.get("performed"):
            columns = st.columns(2, gap="large")
            with columns[0]:
                render_panel_label("Original surface")
                _show_image(result.visuals.get("original"), "Original")
            with columns[1]:
                render_panel_label("Crack overlay")
                _show_image(result.visuals.get("segmentation_overlay"), "Overlay")
            crack_area = segmentation.get("crack_pixel_percentage")
            mask_pixels = segmentation.get("crack_pixel_count")
            metrics = st.columns(3)
            metrics[0].metric(
                "Crack area",
                f"{float(crack_area):.2f}%" if isinstance(crack_area, (int, float)) else "—",
            )
            metrics[1].metric(
                "Mask pixels",
                f"{int(mask_pixels):,}" if isinstance(mask_pixels, (int, float)) else "—",
            )
            metrics[2].metric(
                "Mask threshold",
                f"{float(segmentation.get('threshold')):.2f}"
                if isinstance(segmentation.get("threshold"), (int, float))
                else "—",
            )
            if segmentation.get("has_crack") is False:
                st.caption("No crack pixels passed the segmentation threshold.")
        else:
            st.warning("Crack segmentation could not be completed.")
    elif segmentation.get("reason"):
        st.caption(str(segmentation["reason"]))

    with st.expander("Reports and artifact downloads"):
        download_columns = st.columns(4)
        with download_columns[0]:
            _download(
                artifacts.get("report"),
                "JSON report",
                "application/json",
                f"report_{report['inspection_id']}",
            )
        with download_columns[1]:
            _download(
                artifacts.get("annotated"),
                "Annotated image",
                "image/png",
                f"annotated_{report['inspection_id']}",
            )
        if segmentation.get("performed"):
            with download_columns[2]:
                _download(
                    artifacts.get("mask_visualization"),
                    "Crack mask",
                    "image/png",
                    f"mask_{report['inspection_id']}",
                )
            with download_columns[3]:
                _download(
                    artifacts.get("overlay"),
                    "Crack overlay",
                    "image/png",
                    f"overlay_{report['inspection_id']}",
                )


def render_video_result(summary: dict[str, Any], base_dir: Path) -> None:
    """Render the inspection summary, sampled frames, findings and exports."""
    metadata = summary.get("metadata") or {}
    settings = summary.get("settings") or {}
    frames = summary.get("frames") or []
    defect_frames = [
        frame for frame in frames if frame.get("overall_status") == "DEFECT_DETECTED"
    ]
    crack_frames = [frame for frame in frames if frame.get("predicted_class") == "Crack"]
    processing_seconds = float(summary.get("total_processing_time_ms") or 0) / 1000.0
    total_frames = int(
        summary.get("total_frames") or metadata.get("frame_count") or 0
    )
    inspected = int(summary.get("frames_inspected") or summary.get("frames_classified") or 0)
    frequency = interval_label(settings.get("sampling_interval_seconds"))
    frame_step = int(settings.get("frame_step") or 1)
    stride_note = (
        "every source frame"
        if frame_step <= 1
        else f"one model inspection per {frame_step:,} source frames"
    )

    render_section(
        "04",
        "Inspection Results",
        f"{summary.get('video_name', '—')} · {summary.get('video_id', '')}",
    )

    first_row = st.columns(4)
    first_row[0].metric("Total video frames", f"{total_frames:,}")
    first_row[1].metric("Frames inspected", f"{inspected:,}")
    first_row[2].metric("Crack detections", f"{int(summary.get('crack_frames') or 0):,}")
    first_row[3].metric(
        "Segmented frames", f"{int(summary.get('crack_frames_segmented') or 0):,}"
    )
    second_row = st.columns(4)
    second_row[0].metric("Duration", _duration_label(metadata.get("duration_seconds")))
    second_row[1].metric("Sampling", interval_short_label(settings.get("sampling_interval_seconds")))
    second_row[2].metric("Processing time", _elapsed_label(processing_seconds))
    source_fps = metadata.get("fps")
    second_row[3].metric(
        "Source frame rate",
        f"{float(source_fps):.1f} fps" if isinstance(source_fps, (int, float)) else "—",
    )
    st.caption(
        f"Inspection frequency: {frequency} · {stride_note} · only sampled frames are "
        "inspected and shown; the source clip is not rewritten"
    )

    if summary.get("cancelled"):
        st.warning("Processing stopped before every frame was read.")
    if summary.get("errors"):
        with st.expander(f"Processing errors ({len(summary['errors'])})"):
            for error in summary["errors"]:
                location = error.get("timestamp_seconds")
                prefix = f"[{location:.1f} s] " if isinstance(location, (int, float)) else ""
                st.write(f"{prefix}{error.get('stage')}: {error.get('message')}")

    render_section("05", "Frame Review", "Annotated frames rendered from the segmentation mask")
    preview_frames = defect_frames or frames
    if preview_frames:
        frame_columns = st.columns(3)
        for index, frame in enumerate(preview_frames[:12]):
            column = frame_columns[index % 3]
            relative = frame.get("annotated_path") or frame.get("original_path")
            preview_path = base_dir / relative if relative else None
            preview = (
                _preview_from_path(preview_path, (420, 280))
                if preview_path and preview_path.is_file()
                else None
            )
            caption = (
                f"{frame.get('timestamp_label', '')} · {frame.get('display_label', '—')} · "
                f"{float(frame.get('confidence') or 0):.1%}"
            )
            if frame.get("predicted_class") == "Crack":
                caption += (
                    f" · crack area {float(frame.get('crack_pixel_percentage') or 0):.2f}%"
                )
            with column:
                if preview is not None:
                    st.image(preview, caption=caption, use_column_width=True)
                else:
                    st.caption(caption)
        if len(preview_frames) > 12:
            st.caption(f"Showing 12 of {len(preview_frames)} saved frames.")
    else:
        st.caption("No defect frames were saved for this inspection.")

    render_section("06", "Detection Analysis", "Class totals and inspection timing")
    analysis_columns = st.columns(2, gap="large")
    with analysis_columns[0]:
        render_panel_label("Class Distribution", f"{inspected:,} inspected frames")
        _render_class_distribution(summary)
    with analysis_columns[1]:
        render_panel_label("Inspection Timeline", "one marker per inspection")
        render_video_timeline(summary)

    render_section("07", "Inspection Findings", "Crack frames and sampled-frame log")
    findings_tab, log_tab, export_tab = st.tabs(
        ["Crack findings", "Inspected frame log", "Exports"]
    )
    with findings_tab:
        if crack_frames:
            st.dataframe(
                [
                    {
                        "Time": frame.get("timestamp_label"),
                        "Frame": frame.get("frame_number"),
                        "Confidence": f"{float(frame.get('confidence') or 0):.1%}",
                        "Crack area %": frame.get("crack_pixel_percentage"),
                    }
                    for frame in crack_frames
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Annotated frames are shown in Frame Review above.")
        else:
            st.caption("No Crack predictions among the inspected frames.")

    with log_tab:
        st.dataframe(
            [
                {
                    "Frame": frame.get("frame_number"),
                    "Time": frame.get("timestamp_label"),
                    "Detected": frame.get("display_label"),
                    "Confidence": f"{float(frame.get('confidence') or 0):.1%}",
                    "Segmented": "Yes" if frame.get("segmentation_performed") else "No",
                    "Crack area %": frame.get("crack_pixel_percentage"),
                }
                for frame in frames
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"{inspected:,} frames were inspected. No clip is played back; the sampled "
            "frame findings are the review artefact."
        )

    with export_tab:
        download_columns = st.columns(2)
        summary_path = (
            base_dir / summary["summary_path"] if summary.get("summary_path") else None
        )
        zip_path = (
            base_dir / summary["crack_frames_zip"]
            if summary.get("crack_frames_zip")
            else None
        )
        with download_columns[0]:
            _download(
                summary_path,
                "Video summary (JSON)",
                "application/json",
                f"summary_{summary.get('video_id')}",
            )
        with download_columns[1]:
            _download(
                zip_path,
                "Crack frames (ZIP)",
                "application/zip",
                f"crack_zip_{summary.get('video_id')}",
            )
        if not zip_path:
            st.caption("No crack frame archive is available for this inspection.")
