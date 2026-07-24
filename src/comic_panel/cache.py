"""JSON cache module with model-hash invalidation and atomic writes."""

import datetime
import hashlib
import json
import os
from pathlib import Path

from comic_panel.constants import CACHE_DIR
from comic_panel.types import CacheEntry, PageResult, Panel


def get_cache_path(cbz_path: Path) -> Path:
    """Get the cache file path for a CBZ file."""
    cbz_hash = hashlib.sha256(cbz_path.read_bytes()).hexdigest()
    return CACHE_DIR / cbz_hash / "cache.json"


def load_cache(cbz_path: Path, model_hash: str) -> CacheEntry | None:
    """Load cached panel data if valid.

    Returns None if no cache exists, model hash doesn't match,
    or the CBZ file doesn't exist.

    Args:
        cbz_path: Path to the CBZ file.
        model_hash: Current SHA-256 hash of the YOLO model.

    Returns:
        CacheEntry if cache is valid, None otherwise.
    """
    if not cbz_path.is_file():
        return None

    cache_path = get_cache_path(cbz_path)
    if not cache_path.exists():
        return None

    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Corrupt cache: delete and return None
        cache_path.unlink(missing_ok=True)
        return None

    if data.get("model_hash") != model_hash:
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
    )


def save_cache(cbz_path: Path, entry: CacheEntry) -> None:
    """Save panel data to cache with atomic write.

    Writes to a .tmp file first, then atomically renames to cache.json.
    """
    cache_path = get_cache_path(cbz_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "model_hash": entry.model_hash,
        "pages": [
            {
                "filename": p.filename,
                "size": p.size,
                "panels": [
                    {
                        "x": panel.x, "y": panel.y,
                        "w": panel.w, "h": panel.h,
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
