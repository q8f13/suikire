"""JSON cache module with detector, model-hash, confidence, and schema invalidation."""

import json
import math
import os
from pathlib import Path

from comic_panel.constants import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_CONF,
    DEFAULT_DETECTOR,
    get_cache_dir,
)
from comic_panel.extract import compute_file_hash
from comic_panel.types import CacheEntry, PageResult, Panel


def get_cache_path(
    archive_path: Path,
    archive_hash: str | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Get the cache file path for a comic archive."""
    resolved_hash = archive_hash or compute_file_hash(archive_path)
    base_cache_dir = cache_dir if cache_dir is not None else get_cache_dir()
    return base_cache_dir / resolved_hash / "cache.json"


def load_cache(
    archive_path: Path,
    model_hash: str,
    conf: float = DEFAULT_CONF,
    archive_hash: str | None = None,
    cache_dir: Path | None = None,
    detector: str = DEFAULT_DETECTOR,
) -> CacheEntry | None:
    """Load cached panel data if valid.

    Returns None if no cache exists, the schema version, detector, model hash,
    or confidence threshold don't match, or the archive file doesn't exist.
    """
    if not archive_path.is_file():
        return None

    cache_path = get_cache_path(
        archive_path, archive_hash=archive_hash, cache_dir=cache_dir
    )
    if not cache_path.exists():
        return None

    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Cache root must be a JSON object")

        if data.get("schema_version") != CACHE_SCHEMA_VERSION:
            return None

        if data.get("detector") != detector:
            return None

        if data.get("model_hash") != model_hash:
            return None

        cached_conf = data.get("conf")
        if cached_conf is None or not math.isclose(
            float(cached_conf), conf, rel_tol=1e-6, abs_tol=1e-9
        ):
            return None

        pages = []
        for p in data["pages"]:
            panels = [Panel(**panel) for panel in p["panels"]]
            pages.append(
                PageResult(
                    filename=p["filename"],
                    size=p["size"],
                    panels=panels,
                )
            )

        return CacheEntry(
            model_hash=data["model_hash"],
            pages=pages,
            created_at=data["created_at"],
            conf=float(cached_conf),
            schema_version=int(data["schema_version"]),
            detector=str(data["detector"]),
        )
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, ValueError):
        cache_path.unlink(missing_ok=True)
        return None


def save_cache(
    archive_path: Path,
    entry: CacheEntry,
    archive_hash: str | None = None,
    cache_dir: Path | None = None,
) -> None:
    """Save panel data to cache with atomic write.

    Writes to a .tmp file first, then atomically renames to cache.json.
    """
    cache_path = get_cache_path(
        archive_path, archive_hash=archive_hash, cache_dir=cache_dir
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "schema_version": entry.schema_version,
        "detector": entry.detector,
        "model_hash": entry.model_hash,
        "conf": entry.conf,
        "pages": [
            {
                "filename": p.filename,
                "size": p.size,
                "panels": [
                    {
                        "x": panel.x,
                        "y": panel.y,
                        "w": panel.w,
                        "h": panel.h,
                        "conf": panel.conf,
                    }
                    for panel in p.panels
                ],
            }
            for p in entry.pages
        ],
        "created_at": entry.created_at,
    }

    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(cache_path))
