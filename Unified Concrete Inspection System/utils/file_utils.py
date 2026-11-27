"""Small filesystem and serialization utilities used across the system."""

from __future__ import annotations

import json
import math
import re
import shutil
import uuid
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def make_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}"


def sanitize_filename(name: str, default: str = "image") -> str:
    stem = Path(name or default).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return stem or default


def to_jsonable(value: Any) -> Any:
    """Recursively convert model outputs into JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    return value


def write_json(data: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    ensure_dir(output.parent)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(data), handle, indent=2, ensure_ascii=False)
    return output


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def relative_to(path: str | Path, base: str | Path) -> str:
    target = Path(path).resolve()
    root = Path(base).resolve()
    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return target.as_posix()


def copy_file(source: str | Path, destination: str | Path) -> Path:
    target = Path(destination)
    ensure_dir(target.parent)
    shutil.copy2(source, target)
    return target


def zip_paths(paths: Iterable[str | Path], zip_path: str | Path, base: str | Path) -> Path:
    """Create a ZIP archive preserving paths relative to ``base``."""
    archive = Path(zip_path)
    ensure_dir(archive.parent)
    root = Path(base).resolve()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for item in paths:
            item_path = Path(item).resolve()
            if not item_path.is_file():
                continue
            try:
                arcname = item_path.relative_to(root).as_posix()
            except ValueError:
                arcname = item_path.name
            handle.write(item_path, arcname)
    return archive


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
