"""Smoke tests for the two-page navigation and upload-only inputs."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_two_pages_render_without_exceptions():
    app = AppTest.from_file("app.py", default_timeout=180)
    app.run()
    assert not app.exception, [str(item.value) for item in app.exception]
    assert app.radio[0].options == ["Image Inspection", "Video Inspection"]

    for page in ("Image Inspection", "Video Inspection"):
        app.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {[str(item.value) for item in app.exception]}"


def test_image_page_only_uploads_and_shows_no_sample_selector():
    app = AppTest.from_file("app.py", default_timeout=180)
    app.run()
    assert not app.exception, [str(item.value) for item in app.exception]
    assert len(app.get("file_uploader")) == 1
    assert len(app.selectbox) == 0


def test_video_page_only_uploads_and_shows_no_sample_selector():
    app = AppTest.from_file("app.py", default_timeout=180)
    app.run()

    app.radio[0].set_value("Video Inspection").run()
    assert not app.exception, [str(item.value) for item in app.exception]
    assert len(app.get("file_uploader")) == 1
    # Sampling is configured after a video is provided, not chosen from samples.
    assert len(app.selectbox) == 0
