"""Shared constants and path resolvers for Suikire."""

import os
from pathlib import Path

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
SUPPORTED_ARCHIVE_EXTENSIONS: set[str] = {".cbz", ".zip", ".cbr"}
CACHE_SCHEMA_VERSION: int = 1
DEFAULT_PORT: int = 8000
DEFAULT_CONF: float = 0.01
MIN_PANEL_SIZE: int = 40  # minimum width or height in pixels


def get_cache_dir() -> Path:
    """Return the root cache directory (overridable via SUIKIRE_CACHE_DIR)."""
    env_dir = os.environ.get("SUIKIRE_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "suikire"


def resolve_model_path(explicit: Path | None = None) -> Path:
    """Resolve YOLO weights path: explicit -> env -> ./best.pt -> global cache."""
    if explicit is not None:
        return explicit

    env_path = os.environ.get("SUIKIRE_MODEL_PATH")
    if env_path:
        return Path(env_path)

    local_model = Path("best.pt")
    if local_model.is_file():
        return local_model

    return get_cache_dir() / "models" / "best.pt"
