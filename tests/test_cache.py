"""Tests for JSON cache module."""
from pathlib import Path
import datetime
from comic_panel.cache import load_cache, save_cache, get_cache_path
from comic_panel.types import CacheEntry, PageResult, Panel


def test_save_and_load_roundtrip():
    cbz = Path("tests/fixtures/minimal.cbz")
    mh = "a" * 64
    entry = CacheEntry(
        model_hash=mh,
        pages=[PageResult(filename="test.jpg", size=[800, 600], panels=[Panel(0, 0, 800, 600)])],
        created_at=datetime.datetime.now().isoformat(),
    )
    save_cache(cbz, entry)
    loaded = load_cache(cbz, mh)
    assert loaded is not None
    assert loaded.model_hash == mh
    assert len(loaded.pages) == 1
    assert loaded.pages[0].filename == "test.jpg"


def test_model_hash_mismatch():
    cbz = Path("tests/fixtures/minimal.cbz")
    loaded = load_cache(cbz, "b" * 64)
    assert loaded is None


def test_missing_cache_returns_none():
    assert load_cache(Path("tests/fixtures/nonexistent.cbz"), "a" * 64) is None


def test_atomic_write_no_tmp_left():
    cbz = Path("tests/fixtures/minimal.cbz")
    cache_path = get_cache_path(cbz)
    tmp_files = list(cache_path.parent.glob("*.tmp")) if cache_path.parent.exists() else []
    assert len(tmp_files) == 0, f"Stale tmp files: {tmp_files}"
