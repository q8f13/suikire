"""Tests for panel detection, overlap removal, and reading-order sorting."""

from pathlib import Path

import pytest

from comic_panel.detect import (
    _remove_overlapping,
    compute_model_hash,
    detect_panels,
    sort_panels,
)
from comic_panel.types import Panel


def test_sort_panels_ltr_and_rtl_grid():
    tl = Panel(x=10, y=10, w=200, h=200, conf=0.9)
    tr = Panel(x=230, y=10, w=200, h=200, conf=0.9)
    bl = Panel(x=10, y=230, w=200, h=200, conf=0.9)
    br = Panel(x=230, y=230, w=200, h=200, conf=0.9)

    shuffled = [br, tl, bl, tr]
    assert sort_panels(shuffled, rtl=False) == [tl, tr, bl, br]
    assert sort_panels(shuffled, rtl=True) == [tr, tl, br, bl]


def test_sort_panels_single_and_empty():
    assert sort_panels([], rtl=False) == []
    p = Panel(0, 0, 100, 100, conf=0.8)
    assert sort_panels([p], rtl=True) == [p]


def test_remove_overlapping_keeps_higher_confidence():
    high = Panel(x=10, y=10, w=200, h=200, conf=0.95)
    low_dup = Panel(x=20, y=20, w=190, h=190, conf=0.40)
    separate = Panel(x=300, y=10, w=200, h=200, conf=0.80)

    kept = _remove_overlapping([low_dup, separate, high])
    assert high in kept
    assert separate in kept
    assert low_dup not in kept


@pytest.mark.slow
@pytest.mark.skipif(not Path("best.pt").is_file(), reason="best.pt not present")
def test_empty_pages_fallback(test_cbz_path: Path):
    from comic_panel.extract import extract_zip

    images = extract_zip(test_cbz_path)
    assert len(images) == 3
    results = detect_panels(images[:1], conf=0.95)
    assert len(results) == 1
    assert len(results[0].panels) >= 1
    for p in results[0].panels:
        assert p.w > 0 and p.h > 0
        assert p.x >= 0 and p.y >= 0


@pytest.mark.slow
@pytest.mark.skipif(not Path("best.pt").is_file(), reason="best.pt not present")
def test_panel_format_conversion():
    if Path("141.jpg").exists():
        results = detect_panels([Path("141.jpg")], conf=0.25)
        assert len(results) == 1
        for panel in results[0].panels:
            assert panel.w > 0
            assert panel.h > 0
            assert panel.x >= 0
            assert panel.y >= 0


@pytest.mark.slow
@pytest.mark.skipif(not Path("best.pt").is_file(), reason="best.pt not present")
def test_compute_model_hash():
    h = compute_model_hash()
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)
