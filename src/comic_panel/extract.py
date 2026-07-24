"""CBZ extraction module — ZIP-based comic archive handling."""

import hashlib
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from comic_panel.constants import CACHE_DIR, IMAGE_EXTENSIONS
from comic_panel.sort import natural_sort


def compute_cbz_hash(cbz_path: Path) -> str:
    """Compute SHA-256 hash of a CBZ file."""
    return hashlib.sha256(cbz_path.read_bytes()).hexdigest()


def extract_cbz(cbz_path: Path) -> list[Path]:
    """Extract images from a CBZ archive to a persistent cache directory.

    Extracts all image files to .cache/<sha256>/extracted/, flattening
    any subdirectory structure. Applies EXIF orientation correction.
    Returns paths sorted by natural order.

    Args:
        cbz_path: Path to the .cbz file.

    Returns:
        List of extracted image Path objects, sorted by natural order.

    Raises:
        FileNotFoundError: If CBZ doesn't exist.
        zipfile.BadZipFile: If file is not a valid ZIP.
        ValueError: If CBZ contains no valid image files.
    """
    if not cbz_path.is_file():
        raise FileNotFoundError(f"CBZ file not found: {cbz_path}")

    cbz_hash = compute_cbz_hash(cbz_path)
    extract_dir = CACHE_DIR / cbz_hash / "extracted"

    # Idempotent: skip if already extracted
    if extract_dir.exists():
        images = sorted(
            [p for p in extract_dir.iterdir() if p.is_file()],
            key=lambda p: p.name,
        )
        if images:
            return natural_sort(images)

    extract_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(cbz_path, "r") as zf:
            entries = zf.namelist()
            image_entries = [
                e
                for e in entries
                if Path(e).suffix.lower() in IMAGE_EXTENSIONS
                and not e.endswith("/")
            ]

            if not image_entries:
                raise ValueError(
                    f"CBZ contains no image files: {cbz_path}"
                )

            extracted = []
            for entry_name in image_entries:
                basename = Path(entry_name).name
                dest = extract_dir / basename
                with zf.open(entry_name) as src:
                    img = Image.open(src)
                    img = ImageOps.exif_transpose(img)
                    img.save(dest)
                extracted.append(dest)

            return natural_sort(extracted)

    except zipfile.BadZipFile:
        raise zipfile.BadZipFile(
            f"Not a valid CBZ/ZIP file: {cbz_path}"
        )
