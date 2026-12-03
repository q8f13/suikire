"""Tests for JSON cache module."""

import datetime
import json
from pathlib import Path

from comic_panel.cache import get_cache_path, load_cache, save_cache
from comic_panel.types import CacheEntry, PageResult, Panel


def _sample_entry(
    model_hash: str, conf: float = 0.25, schema_version: int = 1
) -> CacheEntry:
    return CacheEntry(
        model_hash=model_hash,
        pages=[
            PageResult(
                filename="test.jpg",
                size=[800, 600],
                panels=[Panel(0, 0, 800, 600, conf=0.9)],
            )
        ],
        created_at=datetime.datetime.now().isoformat(),
        conf=conf,
        schema_version=schema_version,
    )


def test_save_and_load_roundtrip(test_cbz_path: Path):
    mh = "a" * 64
    save_cache(test_cbz_path, _sample_entry(mh, conf=0.25))
    loaded = load_cache(test_cbz_path, mh, conf=0.25)
    assert loaded is not None
    assert loaded.model_hash == mh
    assert loaded.conf == 0.25
    assert len(loaded.pages) == 1
    assert loaded.pages[0].filename == "test.jpg"


def test_model_hash_mismatch(test_cbz_path: Path):
    save_cache(test_cbz_path, _sample_entry("a" * 64, conf=0.25))
    assert load_cache(test_cbz_path, "b" * 64, conf=0.25) is None


def test_conf_mismatch_invalidates_cache(test_cbz_path: Path):
    mh = "a" * 64
    save_cache(test_cbz_path, _sample_entry(mh, conf=0.25))
    assert load_cache(test_cbz_path, mh, conf=0.5) is None


def test_schema_version_mismatch_invalidates_cache(test_cbz_path: Path):
    mh = "a" * 64
    save_cache(test_cbz_path, _sample_entry(mh, conf=0.25, schema_version=999))
    assert load_cache(test_cbz_path, mh, conf=0.25) is None


def test_corrupt_cache_is_deleted_and_returns_none(test_cbz_path: Path):
    cache_path = get_cache_path(test_cbz_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("{not valid json", encoding="utf-8")

    assert load_cache(test_cbz_path, "a" * 64, conf=0.25) is None
    assert not cache_path.exists()


def test_legacy_cache_missing_fields_returns_none(test_cbz_path: Path):
    cache_path = get_cache_path(test_cbz_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"model_hash": "a" * 64, "pages": []}), encoding="utf-8"
    )

    assert load_cache(test_cbz_path, "a" * 64, conf=0.25) is None


def test_missing_cache_returns_none():
    assert load_cache(Path("tests/fixtures/nonexistent.cbz"), "a" * 64, conf=0.25) is None


def test_atomic_write_no_tmp_left(test_cbz_path: Path):
    save_cache(test_cbz_path, _sample_entry("a" * 64, conf=0.25))
    cache_path = get_cache_path(test_cbz_path)
    tmp_files = list(cache_path.parent.glob("*.tmp"))
    assert len(tmp_files) == 0, f"Stale tmp files: {tmp_files}"
