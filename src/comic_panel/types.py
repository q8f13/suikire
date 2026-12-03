"""Type definitions for Suikire."""

from dataclasses import dataclass

from comic_panel.constants import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_CONF,
    DEFAULT_DETECTOR,
)


@dataclass
class Panel:
    """A detected comic panel in kumiko-compatible xywh format.

    Fields:
        x, y, w, h: Bounding box in xywh pixel coordinates.
        conf: Detector confidence score (0.0-1.0). For fallback panels, this is 0.0.
    """

    x: int
    y: int
    w: int
    h: int
    conf: float = 0.0


@dataclass
class PageResult:
    """Panel detection result for a single page.

    Matches kumiko JSON contract: {filename, size: [w, h], panels: [[x,y,w,h], ...]}
    """

    filename: str
    size: list[int]
    panels: list[Panel]


@dataclass
class CacheEntry:
    """Cache metadata with model hash, detector, confidence, and schema version."""

    model_hash: str
    pages: list[PageResult]
    created_at: str
    conf: float = DEFAULT_CONF
    schema_version: int = CACHE_SCHEMA_VERSION
    detector: str = DEFAULT_DETECTOR
