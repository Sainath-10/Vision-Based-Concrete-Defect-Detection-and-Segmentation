"""Shared pipeline errors with explicit context."""

from __future__ import annotations


class InspectionError(RuntimeError):
    """Base class for expected inspection failures."""


class ModelLoadError(InspectionError):
    """A model checkpoint or framework dependency could not be loaded."""


class InferenceError(InspectionError):
    """A model failed during inference."""


class VideoProcessingError(InspectionError):
    """A video could not be validated, decoded or processed."""
