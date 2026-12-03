"""Test infrastructure for comic_panel."""

from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def isolated_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect SUIKIRE_CACHE_DIR to an isolated temporary directory for every test."""
    cache_dir = tmp_path / "suikire_cache"
    monkeypatch.setenv("SUIKIRE_CACHE_DIR", str(cache_dir))
    return cache_dir


@pytest.fixture
def test_cbz_path() -> Path:
    """Path to the minimal CBZ fixture."""
    return Path(__file__).parent / "fixtures" / "minimal.cbz"


@pytest.fixture
def test_cbr_path() -> Path:
    """Path to the minimal CBR fixture."""
    return Path(__file__).parent / "fixtures" / "minimal.cbr"
