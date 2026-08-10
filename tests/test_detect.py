"""Tests for YOLO detection module."""
from pathlib import Path
import pytest
from comic_panel.detect import detect_panels, compute_model_hash


def test_empty_pages_fallback():
    from comic_panel.extract import extract_zip
    images = extract_zip(Path("tests/fixtures/minimal.cbz"))
    assert len(images) == 3
    results = detect_panels(images[:1], conf=0.95)
    assert len(results) == 1
    assert len(results[0].panels) >= 1  # at minimum, full-page fallback
    for p in results[0].panels:
        assert p.w > 0 and p.h > 0
        assert p.x >= 0 and p.y >= 0


def test_panel_format_conversion():
    if Path("141.jpg").exists():
        results = detect_panels([Path("141.jpg")], conf=0.25)
        assert len(results) == 1
        for panel in results[0].panels:
            assert panel.w > 0
            assert panel.h > 0
            assert panel.x >= 0
            assert panel.y >= 0


def test_compute_model_hash():
    h = compute_model_hash()
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)
