"""Shared constants for the Comic Panel Reader."""

from pathlib import Path

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
MODEL_PATH: Path = Path("best.pt")
CACHE_DIR: Path = Path(".cache")
DEFAULT_PORT: int = 8000
DEFAULT_CONF: float = 0.01
MIN_PANEL_SIZE: int = 40  # minimum width or height in pixels
