"""Suikire — manga/comic panel-by-panel reader with RF-DETR & YOLO panel detection."""

__version__ = "0.1.0"

from comic_panel.constants import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_CONF,
    DEFAULT_DETECTOR,
    DEFAULT_PORT,
    DEFAULT_RFDETR_CONF,
    DEFAULT_YOLO_CONF,
    IMAGE_EXTENSIONS,
    MIN_PANEL_SIZE,
    RFDETR_HF_FILENAME,
    RFDETR_HF_REPO,
    SUPPORTED_ARCHIVE_EXTENSIONS,
    SUPPORTED_DETECTORS,
    get_cache_dir,
    resolve_default_conf,
    resolve_model_path,
)
from comic_panel.types import CacheEntry, PageResult, Panel

__all__ = [
    "__version__",
    "Panel",
    "PageResult",
    "CacheEntry",
    "CACHE_SCHEMA_VERSION",
    "IMAGE_EXTENSIONS",
    "SUPPORTED_ARCHIVE_EXTENSIONS",
    "DEFAULT_PORT",
    "DEFAULT_DETECTOR",
    "SUPPORTED_DETECTORS",
    "DEFAULT_RFDETR_CONF",
    "DEFAULT_YOLO_CONF",
    "DEFAULT_CONF",
    "RFDETR_HF_REPO",
    "RFDETR_HF_FILENAME",
    "MIN_PANEL_SIZE",
    "get_cache_dir",
    "resolve_default_conf",
    "resolve_model_path",
]
