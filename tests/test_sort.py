"""Tests for natural sort module."""
from pathlib import Path
from comic_panel.sort import natural_sort


def test_numeric_sort():
    paths = [Path("p10.jpg"), Path("p1.jpg"), Path("p2.jpg")]
    result = natural_sort(paths)
    names = [p.name for p in result]
    assert names == ["p1.jpg", "p2.jpg", "p10.jpg"]


def test_mixed_alpha():
    paths = [Path("ch1_p10.jpg"), Path("ch1_p2.jpg"), Path("ch1_p1.jpg")]
    result = natural_sort(paths)
    names = [p.name for p in result]
    assert names == ["ch1_p1.jpg", "ch1_p2.jpg", "ch1_p10.jpg"]


def test_unicode():
    paths = [Path("\u30ca\u30eb\u30c8_010.jpg"), Path("\u30ca\u30eb\u30c8_002.jpg")]
    result = natural_sort(paths)
    names = [p.name for p in result]
    assert names[0].endswith("_002.jpg")
    assert names[1].endswith("_010.jpg")


def test_empty_list():
    assert natural_sort([]) == []
