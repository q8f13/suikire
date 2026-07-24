"""Test infrastructure for comic_panel."""

from pathlib import Path
import pytest


@pytest.fixture
def test_cbz_path() -> Path:
    """Path to the minimal test CBZ fixture."""
    return Path(__file__).parent / "fixtures" / "minimal.cbz"
