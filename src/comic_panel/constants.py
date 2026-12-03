"""Shared constants and path resolvers for Suikire."""

import os
from pathlib import Path

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
SUPPORTED_ARCHIVE_EXTENSIONS: set[str] = {".cbz", ".zip", ".cbr"}
CACHE_SCHEMA_VERSION: int = 2
DEFAULT_PORT: int = 8000
DEFAULT_DETECTOR: str = "rfdetr"
SUPPORTED_DETECTORS: set[str] = {"rfdetr", "yolo"}
DEFAULT_RFDETR_CONF: float = 0.40
DEFAULT_YOLO_CONF: float = 0.01
DEFAULT_CONF: float = DEFAULT_RFDETR_CONF
RFDETR_HF_REPO: str = "forkger/manga-panel-rfdetr"
RFDETR_HF_FILENAME: str = "manga-panel-rfdetr-med-576.onnx"
MIN_PANEL_SIZE: int = 40  # minimum width or height in pixels


def get_cache_dir() -> Path:
    """Return the root cache directory (overridable via SUIKIRE_CACHE_DIR)."""
    env_dir = os.environ.get("SUIKIRE_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "suikire"


def resolve_default_conf(detector: str = DEFAULT_DETECTOR) -> float:
    """Return the default confidence threshold for the given detector backend."""
    if detector == "rfdetr":
        return DEFAULT_RFDETR_CONF
    if detector == "yolo":
        return DEFAULT_YOLO_CONF
    supported = ", ".join(sorted(SUPPORTED_DETECTORS))
    raise ValueError(f"Unsupported detector '{detector}'. Supported: {supported}")


def resolve_model_path(
    explicit: Path | None = None,
    detector: str = DEFAULT_DETECTOR,
) -> Path:
    """Resolve model weights path for the given detector backend.

    For ``rfdetr``: explicit -> ``SUIKIRE_MODEL_PATH`` -> global cache models dir.
    For ``yolo``: explicit -> ``SUIKIRE_MODEL_PATH`` -> ``./best.pt`` -> global cache models dir.
    """
    if detector not in SUPPORTED_DETECTORS:
        supported = ", ".join(sorted(SUPPORTED_DETECTORS))
        raise ValueError(f"Unsupported detector '{detector}'. Supported: {supported}")

    if explicit is not None:
        return explicit

    env_path = os.environ.get("SUIKIRE_MODEL_PATH")
    if env_path:
        return Path(env_path)

    if detector == "rfdetr":
        return get_cache_dir() / "models" / RFDETR_HF_FILENAME

    local_model = Path("best.pt")
    if local_model.is_file():
        return local_model

    return get_cache_dir() / "models" / "best.pt"
