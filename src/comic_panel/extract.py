"""Archive extraction module — ZIP and RAR comic archive handling."""

import hashlib
import io
import zipfile
from collections.abc import Callable
from pathlib import Path

import rarfile
from natsort import natsorted, ns
from PIL import Image, ImageOps

from comic_panel.constants import (
    IMAGE_EXTENSIONS,
    SUPPORTED_ARCHIVE_EXTENSIONS,
    get_cache_dir,
)
from comic_panel.sort import natural_sort

_EXIF_ORIENTATION_TAG = 0x0112


def compute_file_hash(file_path: Path) -> str:
    """Compute streaming SHA-256 hash of a file."""
    with file_path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compute_archive_hash(archive_path: Path) -> str:
    """Compute SHA-256 hash of a comic archive file."""
    return compute_file_hash(archive_path)


def _flatten_entry_name(entry_name: str, used_names: set[str]) -> str:
    """Convert an archive entry path into a safe, collision-free flat filename."""
    parts = [
        part
        for part in entry_name.replace("\\", "/").split("/")
        if part and part not in (".", "..")
    ]
    candidate = parts[0] if len(parts) == 1 else "__".join(parts)

    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    stem = Path(candidate).stem
    suffix = Path(candidate).suffix
    counter = 1
    while f"{stem}_{counter}{suffix}" in used_names:
        counter += 1
    unique = f"{stem}_{counter}{suffix}"
    used_names.add(unique)
    return unique


def _write_image_bytes(raw: bytes, dest: Path) -> None:
    """Write image bytes losslessly unless EXIF orientation requires transpose."""
    needs_transpose = False
    with Image.open(io.BytesIO(raw)) as img:
        orientation = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
        if orientation != 1:
            needs_transpose = True
            transposed = ImageOps.exif_transpose(img)
            transposed.save(dest)

    if not needs_transpose:
        dest.write_bytes(raw)


def _extract_entries(
    archive_path: Path,
    entries: list[str],
    read_entry: Callable[[str], bytes],
    extract_dir: Path,
    empty_label: str,
) -> list[Path]:
    """Filter, natural-sort, flatten without collisions, and extract image entries."""
    image_entries = [
        e
        for e in entries
        if Path(e).suffix.lower() in IMAGE_EXTENSIONS and not e.endswith("/")
    ]
    if not image_entries:
        raise ValueError(f"{empty_label} contains no image files: {archive_path}")

    image_entries = natsorted(image_entries, alg=ns.IGNORECASE)
    extract_dir.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    used_names: set[str] = set()
    for entry_name in image_entries:
        flat_name = _flatten_entry_name(entry_name, used_names)
        dest = extract_dir / flat_name
        _write_image_bytes(read_entry(entry_name), dest)
        extracted.append(dest)

    return natural_sort(extracted)


def _get_extract_dir(
    archive_path: Path,
    archive_hash: str | None = None,
    cache_dir: Path | None = None,
) -> Path:
    resolved_hash = archive_hash or compute_archive_hash(archive_path)
    base_cache_dir = cache_dir if cache_dir is not None else get_cache_dir()
    return base_cache_dir / resolved_hash / "extracted"


def _cached_extracted_images(extract_dir: Path) -> list[Path] | None:
    if extract_dir.exists():
        images = [p for p in extract_dir.iterdir() if p.is_file()]
        if images:
            return natural_sort(images)
    return None


def extract_zip(
    archive_path: Path,
    archive_hash: str | None = None,
    cache_dir: Path | None = None,
) -> list[Path]:
    """Extract images from a ZIP-based comic archive (.cbz, .zip)."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive file not found: {archive_path}")

    extract_dir = _get_extract_dir(archive_path, archive_hash, cache_dir)
    cached = _cached_extracted_images(extract_dir)
    if cached is not None:
        return cached

    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            return _extract_entries(
                archive_path=archive_path,
                entries=zf.namelist(),
                read_entry=zf.read,
                extract_dir=extract_dir,
                empty_label="Archive",
            )
    except zipfile.BadZipFile:
        raise zipfile.BadZipFile(f"Not a valid CBZ/ZIP file: {archive_path}")


def extract_cbr(
    cbr_path: Path,
    archive_hash: str | None = None,
    cache_dir: Path | None = None,
) -> list[Path]:
    """Extract images from a CBR (RAR) comic archive."""
    if not cbr_path.is_file():
        raise FileNotFoundError(f"CBR file not found: {cbr_path}")

    extract_dir = _get_extract_dir(cbr_path, archive_hash, cache_dir)
    cached = _cached_extracted_images(extract_dir)
    if cached is not None:
        return cached

    try:
        with rarfile.RarFile(cbr_path, "r") as rf:
            return _extract_entries(
                archive_path=cbr_path,
                entries=rf.namelist(),
                read_entry=rf.read,
                extract_dir=extract_dir,
                empty_label="CBR",
            )
    except rarfile.BadRarFile:
        raise rarfile.BadRarFile(f"Not a valid CBR/RAR file: {cbr_path}")
    except rarfile.NotRarFile:
        raise rarfile.NotRarFile(f"Not a valid CBR/RAR file: {cbr_path}")
    except rarfile.RarCannotExec:
        raise RuntimeError(
            "unrar not found. Install unrar to read CBR archives. "
            "See README for platform-specific instructions."
        )
    except rarfile.PasswordRequired:
        raise rarfile.PasswordRequired(
            "CBR is password-protected and cannot be read."
        )


def extract_archive(
    archive_path: Path,
    archive_hash: str | None = None,
    cache_dir: Path | None = None,
) -> list[Path]:
    """Extract images from a comic archive, dispatching by file extension."""
    suffix = archive_path.suffix.lower()
    if suffix in {".cbz", ".zip"}:
        return extract_zip(archive_path, archive_hash=archive_hash, cache_dir=cache_dir)
    if suffix == ".cbr":
        return extract_cbr(archive_path, archive_hash=archive_hash, cache_dir=cache_dir)
    supported = ", ".join(sorted(SUPPORTED_ARCHIVE_EXTENSIONS))
    raise ValueError(
        f"Unsupported archive format: {archive_path.suffix}. Supported: {supported}"
    )
