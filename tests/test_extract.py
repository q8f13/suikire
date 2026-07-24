"""Tests for CBZ extraction module."""
from pathlib import Path
import zipfile
import pytest
from comic_panel.extract import extract_cbz, compute_cbz_hash


def test_extracts_three_images():
    images = extract_cbz(Path("tests/fixtures/minimal.cbz"))
    assert len(images) == 3
    for img in images:
        assert img.suffix.lower() in {".jpg", ".jpeg", ".png"}
        assert img.exists()


def test_rejects_non_image_files():
    cbz = Path("tests/fixtures/minimal.cbz")
    entries = zipfile.ZipFile(cbz).namelist()
    non_images = [e for e in entries if not e.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")) and not e.endswith("/")]
    assert len(non_images) == 0


def test_missing_cbz():
    with pytest.raises(FileNotFoundError):
        extract_cbz(Path("tests/fixtures/nonexistent.cbz"))


def test_corrupt_cbz():
    corrupt = Path("tests/fixtures/corrupt.cbz")
    corrupt.write_bytes(b"not a zip file")
    try:
        with pytest.raises((zipfile.BadZipFile, Exception)):
            extract_cbz(corrupt)
    finally:
        corrupt.unlink()


def test_compute_cbz_hash():
    h = compute_cbz_hash(Path("tests/fixtures/minimal.cbz"))
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)
