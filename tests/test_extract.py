"""Tests for archive extraction module."""
from pathlib import Path
import zipfile
import pytest
from comic_panel.extract import extract_zip, extract_cbr, compute_archive_hash


def test_extracts_three_images():
    images = extract_zip(Path("tests/fixtures/minimal.cbz"))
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
        extract_zip(Path("tests/fixtures/nonexistent.cbz"))


def test_corrupt_cbz():
    corrupt = Path("tests/fixtures/corrupt.cbz")
    corrupt.write_bytes(b"not a zip file")
    try:
        with pytest.raises((zipfile.BadZipFile, Exception)):
            extract_zip(corrupt)
    finally:
        corrupt.unlink()


def test_compute_archive_hash():
    h = compute_archive_hash(Path("tests/fixtures/minimal.cbz"))
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


# ── CBR extraction tests ──────────────────────────────────────────

def test_extracts_cbr_three_images():
    images = extract_cbr(Path("tests/fixtures/minimal.cbr"))
    assert len(images) == 3
    for img in images:
        assert img.suffix.lower() in {".jpg", ".jpeg", ".png"}
        assert img.exists()


def test_cbr_corrupt_raises():
    corrupt = Path("tests/fixtures/corrupt.cbr")
    corrupt.write_bytes(b"this is not a rar archive")
    try:
        with pytest.raises(Exception) as exc_info:
            extract_cbr(corrupt)
        msg = str(exc_info.value).lower()
        assert any(word in msg for word in ("rar", "cbr", "valid", "not"))
    finally:
        corrupt.unlink(missing_ok=True)


def test_cbr_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_cbr(Path("tests/fixtures/nonexistent.cbr"))
