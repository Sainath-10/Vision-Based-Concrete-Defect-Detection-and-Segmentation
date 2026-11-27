"""Model class order, UI labels and the defect/normal colour system.

The checkpoint class order is part of the model contract and must never be
reordered. Only display labels are changed for the UI: the model's
``Background`` class is shown as **Normal**.
"""

from __future__ import annotations

MODEL_CLASSES = [
    "Crack",
    "Spallation",
    "Efflorescence",
    "ExposedBars",
    "CorrosionStain",
    "Background",
]

DISPLAY_NAMES = {
    "Crack": "Crack",
    "Spallation": "Spalling",
    "Efflorescence": "Efflorescence",
    "ExposedBars": "Exposed Rebars",
    "CorrosionStain": "Rust",
    "Background": "Normal",
}

DEFECT_CLASSES = [name for name in MODEL_CLASSES if name != "Background"]

# All defects share the same red identity; Normal is green.
CLASS_COLORS = {
    "Crack": "#b42318",
    "Spallation": "#b42318",
    "Efflorescence": "#b42318",
    "ExposedBars": "#b42318",
    "CorrosionStain": "#b42318",
    "Background": "#15803d",
}

STATUS_NORMAL = "NORMAL"
STATUS_DEFECT = "DEFECT_DETECTED"
STATUS_ERROR = "ERROR"
ALLOWED_STATUSES = {STATUS_NORMAL, STATUS_DEFECT, STATUS_ERROR}


def display_name(class_name: str) -> str:
    """Return the natural UI label while preserving the model's internal name."""
    return DISPLAY_NAMES.get(class_name, class_name)


def is_defect(class_name: str) -> bool:
    return class_name in DEFECT_CLASSES


def status_for(class_name: str) -> str:
    return STATUS_DEFECT if is_defect(class_name) else STATUS_NORMAL


def status_headline(class_name: str) -> str:
    """Return the red/green headline used by the UI and generated banners."""
    if class_name == "Background":
        return "NORMAL"
    return f"{display_name(class_name).upper()} DETECTED"


def color_for(class_name: str) -> str:
    return CLASS_COLORS.get(class_name, "#475569")
