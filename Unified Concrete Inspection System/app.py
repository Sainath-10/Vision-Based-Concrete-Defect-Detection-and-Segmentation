"""Concrete inspection application."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import streamlit as st

from pipeline.errors import VideoProcessingError
from pipeline.inspection_pipeline import InspectionPipeline
from ui.components import (
    render_app_header,
    render_image_preview,
    render_image_result,
    render_meta_panel,
    render_panel_label,
    render_sidebar_brand,
    render_sidebar_info,
    render_section,
    render_video_result,
)
from ui.styles import apply_styles
from utils.config import load_config
from utils.file_utils import ensure_dir, human_size
from utils.validation import (
    ValidationError,
    validate_image_bytes,
    validate_video_path,
)
from utils.video_processor import (
    expected_inspections,
    probe_video,
    process_video,
    sampling_step,
)

st.set_page_config(
    page_title="Concrete Defect Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_styles()

CONFIG = load_config()
BASE_DIR = Path(CONFIG["_base_dir"])

SAMPLING_OPTIONS: dict[str, float] = {
    "Every frame": 0.0,
    "Every 1 second": 1.0,
    "Every 2 seconds": 2.0,
    "Every 3 seconds": 3.0,
    "Every 5 seconds": 5.0,
}
DEFAULT_SAMPLING = "Every 1 second"


@st.cache_resource(show_spinner="Loading inspection models…")
def get_pipeline() -> InspectionPipeline:
    return InspectionPipeline(CONFIG)


@st.cache_data(show_spinner=False)
def compute_label() -> str:
    try:
        import torch

        return "CUDA" if torch.cuda.is_available() else "CPU"
    except Exception:  # noqa: BLE001
        return "CPU"


def _max_image_bytes() -> int:
    return int(CONFIG["pipeline"].get("max_upload_mb", 100)) * 1024 * 1024


def _max_pixels() -> int:
    return int(CONFIG["pipeline"].get("max_image_pixels", 40_000_000))


def _signature(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def _run_image(image, filename: str, state_key: str) -> None:
    try:
        pipeline = get_pipeline()
        with st.spinner("Inspecting image…"):
            result = pipeline.inspect(image, filename)
        st.session_state[state_key] = result
    except Exception as exc:  # noqa: BLE001
        st.session_state.pop(state_key, None)
        st.error(f"Inspection failed: {exc}")


def _show_image_result(state_key: str) -> None:
    result = st.session_state.get(state_key)
    if result is not None:
        render_image_result(result)


def _video_workflow(
    video_path: Path,
    display_name: str,
    state_key: str,
) -> None:
    """Render the video workspace: input, configuration, processing and results."""
    try:
        validate_video_path(
            video_path,
            max_bytes=int(CONFIG["video"].get("max_upload_mb", 500)) * 1024 * 1024,
        )
        metadata = probe_video(video_path)
    except (ValidationError, VideoProcessingError, OSError) as exc:
        st.error(str(exc))
        return

    source_token = hashlib.sha1(str(video_path.resolve()).encode("utf-8")).hexdigest()[:16]
    source_key = f"{state_key}_source"
    if st.session_state.get(source_key) != source_token:
        st.session_state[source_key] = source_token
        st.session_state.pop(state_key, None)

    # ---------------------------------------------------------------- input
    render_section("01", "Video Input", "Source footage and technical metadata")
    input_columns = st.columns([1.35, 1], gap="large")
    with input_columns[0]:
        render_panel_label("Source Frame", "00:00.0")
        capture = cv2.VideoCapture(str(video_path))
        ok, frame = capture.read()
        capture.release()
        if ok and frame is not None:
            st.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                caption=display_name,
                use_column_width=True,
            )
        else:
            st.caption("The first frame could not be decoded.")
    with input_columns[1]:
        render_panel_label("Source File", "uploaded")
        frame_count = (
            f"{metadata['frame_count']:,}"
            if metadata["frame_count"]
            else "Unavailable"
        )
        render_meta_panel(
            [
                ("File", display_name),
                (
                    "Resolution",
                    f"{metadata['width']} × {metadata['height']}",
                ),
                ("Duration", f"{metadata['duration_seconds'] or 0:.1f} s"),
                ("Frame rate", f"{metadata['fps']:.1f} fps"),
                ("Total frames", frame_count),
                ("Size", human_size(metadata["size_bytes"])),
            ]
        )

    # ---------------------------------------------------------- configuration
    render_section(
        "02",
        "Inspection Configuration",
        "How often the models inspect frames",
    )
    config_columns = st.columns([1, 1.75], gap="large")
    with config_columns[0]:
        selected_label = st.selectbox(
            "Frame Sampling Interval",
            options=list(SAMPLING_OPTIONS),
            index=list(SAMPLING_OPTIONS).index(DEFAULT_SAMPLING),
            help=(
                "How often the classification and segmentation models run. Only sampled "
                "frames are classified and shown; the source clip is not rewritten."
            ),
        )
    interval = SAMPLING_OPTIONS[selected_label]
    step = sampling_step(metadata["fps"], interval)
    inspections = expected_inspections(metadata["frame_count"], metadata["fps"], step)
    with config_columns[1]:
        render_meta_panel(
            [
                (
                    "Model inspections",
                    f"≈ {inspections:,}" if inspections is not None else "—",
                ),
                (
                    "Source frames",
                    f"{metadata['frame_count']:,}"
                    if metadata["frame_count"]
                    else "Unavailable",
                ),
                ("Source frame rate", f"{metadata['fps']:.1f} fps"),
                ("Output", "Sampled-frame findings"),
            ]
        )
        st.caption(
            "The interval controls how often the models inspect frames. Only sampled "
            "frames are classified, and only sampled Crack frames are segmented and "
            "shown as annotated frames; no output video is displayed for review."
        )

    # ------------------------------------------------------------- processing
    render_section(
        "03",
        "Processing",
        "Sequential frame read · classification · Crack segmentation · frame findings",
    )
    if st.button("Inspect Video", type="primary", key=f"{state_key}_run"):
        try:
            pipeline = get_pipeline()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not load the inspection models: {exc}")
            return
        st.session_state.pop(state_key, None)
        progress = st.progress(0.0)
        status_line = st.empty()
        status_labels = {
            "NORMAL": "Normal",
            "DEFECT_DETECTED": "Defect detected",
            "ERROR": "Inspection error",
            "SKIPPED": "Holding last overlay",
        }
        inspected_count = 0

        def on_progress(done: int, total: int, index: int, status: str) -> None:
            nonlocal inspected_count
            if status != "SKIPPED":
                inspected_count += 1
            progress.progress(min(1.0, done / total) if total else 0.0)
            total_label = f"{total:,}" if total else "?"
            remaining = max(0, total - done) if total else 0
            label = status_labels.get(status, "Inspecting")
            status_line.caption(
                f"Frame {done:,} of {total_label} · {remaining:,} remaining · "
                f"{label} · {inspected_count:,} inspections"
            )

        try:
            with st.spinner("Inspecting sampled frames…"):
                summary = process_video(
                    video_path,
                    pipeline,
                    display_name_override=display_name,
                    sampling_interval_seconds=interval if interval > 0 else None,
                    progress_callback=on_progress,
                )
            st.session_state[state_key] = summary
        except Exception as exc:  # noqa: BLE001
            st.error(f"Video processing failed: {exc}")
            return
        progress.empty()
        status_line.empty()
    else:
        st.caption(
            f"This run will inspect {inspections:,} frames"
            if inspections is not None
            else "This run will inspect frames at the selected interval"
        )

    summary = st.session_state.get(state_key)
    if summary:
        render_video_result(summary, BASE_DIR)


# --------------------------------------------------------------------------- pages
def render_image_page() -> None:
    render_app_header("Image Inspection", compute_label())
    render_section(
        "01",
        "Image Input",
        "JPG · JPEG · PNG · single-frame surface inspection",
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="image_upload",
        help="JPG, JPEG or PNG",
    )

    if uploaded is None:
        render_meta_panel(
            [
                ("Accepted formats", "JPG · JPEG · PNG"),
                ("Max file size", f"{_max_image_bytes() // (1024 * 1024)} MB"),
                ("Classification", "Six-class defect model"),
                ("Segmentation", "Crack predictions only"),
            ]
        )
        st.caption("Choose an image to begin.")
        return

    data = uploaded.getvalue()
    filename = uploaded.name
    token = f"upload:{_signature(data)}"

    try:
        image = validate_image_bytes(
            data,
            filename,
            max_bytes=_max_image_bytes(),
            max_pixels=_max_pixels(),
        )
    except ValidationError as exc:
        st.error(str(exc))
        return

    if st.session_state.get("image_token") != token:
        st.session_state["image_token"] = token
        st.session_state.pop("image_result", None)

    preview_columns = st.columns([1.45, 1], gap="large")
    with preview_columns[0]:
        render_panel_label("Image Preview", filename)
        render_image_preview(image, filename)
    with preview_columns[1]:
        render_panel_label("Source File", "uploaded")
        render_meta_panel(
            [
                ("File name", filename),
                ("Dimensions", f"{image.width} × {image.height} px"),
                ("File size", human_size(len(data))),
                ("Megapixels", f"{image.width * image.height / 1_000_000:.2f} MP"),
            ]
        )
        if st.button("Inspect Image", type="primary", key="run_image"):
            _run_image(image, filename, "image_result")
        st.caption(
            "The multi-class model runs first. Crack segmentation runs only when the "
            "predicted class is Crack."
        )

    _show_image_result("image_result")


def render_video_page() -> None:
    render_app_header("Video Inspection", compute_label())
    render_section(
        "01",
        "Video Input",
        "MP4 · MOV · AVI · sampled frame inspection",
    )

    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "mov", "avi"],
        key="video_upload",
        help="MP4, MOV or AVI",
    )

    if uploaded is None:
        render_meta_panel(
            [
                ("Accepted formats", "MP4 · MOV · AVI"),
                ("Max file size", f"{int(CONFIG['video'].get('max_upload_mb', 500))} MB"),
                ("Classification", "Every inspected frame"),
                ("Segmentation", "Crack predictions only"),
            ]
        )
        st.caption("Choose a video to configure sampling and begin.")
        return

    data = uploaded.getvalue()
    suffix = Path(uploaded.name).suffix.lower()
    token = _signature(data)[:18]
    upload_dir = ensure_dir(Path(CONFIG["paths"]["videos_dir"]) / "_uploads")
    video_path = upload_dir / f"{token}{suffix}"
    try:
        if not video_path.is_file() or video_path.stat().st_size != len(data):
            video_path.write_bytes(data)
    except OSError as exc:
        st.error(f"Could not store the uploaded video: {exc}")
        return
    _video_workflow(video_path, uploaded.name, "uploaded_video_summary")


# --------------------------------------------------------------------------- shell
with st.sidebar:
    render_sidebar_brand()
    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Image Inspection", "Video Inspection"],
        label_visibility="collapsed",
    )
    render_sidebar_info(CONFIG, compute_label())

if page == "Video Inspection":
    render_video_page()
else:
    render_image_page()
