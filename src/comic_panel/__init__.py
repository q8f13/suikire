"""Suikire — manga/comic panel-by-panel reader with YOLO panel detection."""

__version__ = "0.1.0"

from comic_panel.constants import (
    CACHE_DIR,
    DEFAULT_CONF,
    DEFAULT_PORT,
    IMAGE_EXTENSIONS,
    MIN_PANEL_SIZE,
    MODEL_PATH,
)
from comic_panel.types import CacheEntry, PageResult, Panel

__all__ = [
    "__version__",
    "Panel",
    "PageResult",
    "CacheEntry",
    "IMAGE_EXTENSIONS",
    "MODEL_PATH",
    "CACHE_DIR",
    "DEFAULT_PORT",
    "DEFAULT_CONF",
    "MIN_PANEL_SIZE",
]
