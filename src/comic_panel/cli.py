"""CLI entry point for Suikire."""

import datetime
import threading
import webbrowser
from pathlib import Path

import typer
import uvicorn

from comic_panel.cache import load_cache, save_cache
from comic_panel.constants import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_CONF,
    DEFAULT_PORT,
    SUPPORTED_ARCHIVE_EXTENSIONS,
    resolve_model_path,
)
from comic_panel.detect import compute_model_hash, detect_panels, sort_panels
from comic_panel.extract import compute_archive_hash, extract_archive
from comic_panel.types import CacheEntry, PageResult

app = typer.Typer()


@app.command()
def main(
    archive_path: Path = typer.Argument(
        ..., help="Path to the comic archive (.cbz, .zip, .cbr)"
    ),
    conf: float = typer.Option(
        DEFAULT_CONF, "--conf", help="YOLO confidence threshold (0.0-1.0)"
    ),
    port: int = typer.Option(
        DEFAULT_PORT, "--port", help="Reader server port"
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Skip cache, force re-detection"
    ),
    rtl: bool = typer.Option(
        False, "--rtl", help="Right-to-left reading mode"
    ),
    model: Path | None = typer.Option(
        None, "--model", help="Path to YOLO model weights (.pt)"
    ),
    open_browser: bool = typer.Option(
        False, "--open/--no-open", help="Open the reader in your default browser"
    ),
) -> None:
    """Suikire — extract pages, detect panels, host local reader."""

    if not 0.0 <= conf <= 1.0:
        typer.echo(f"Error: --conf must be between 0.0 and 1.0, got {conf}", err=True)
        raise typer.Exit(code=1)

    if archive_path.suffix.lower() not in SUPPORTED_ARCHIVE_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_ARCHIVE_EXTENSIONS))
        typer.echo(
            f"Error: unsupported format '{archive_path.suffix}'. Supported: {supported}",
            err=True,
        )
        raise typer.Exit(code=1)

    if not archive_path.is_file():
        typer.echo(f"Error: archive file not found: {archive_path}", err=True)
        raise typer.Exit(code=1)

    resolved_model = resolve_model_path(model)
    if not resolved_model.is_file():
        typer.echo(
            f"Error: Model file not found: {resolved_model}. "
            "Pass --model, set SUIKIRE_MODEL_PATH, or place best.pt in the current directory.",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"Processing: {archive_path.name}")

    archive_hash = compute_archive_hash(archive_path)

    typer.echo("Extracting pages...")
    try:
        images = extract_archive(archive_path, archive_hash=archive_hash)
    except Exception as e:
        typer.echo(f"Error extracting archive: {e}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"  {len(images)} pages extracted")

    model_hash = compute_model_hash(resolved_model)

    if not no_cache:
        cached = load_cache(
            archive_path, model_hash, conf=conf, archive_hash=archive_hash
        )
        if cached is not None:
            typer.echo("  Using cached panel data")
            pages = cached.pages
        else:
            typer.echo("  No valid cache — running detection...")
            pages = _detect_and_cache(
                images, conf, archive_path, archive_hash, model_hash, resolved_model
            )
    else:
        typer.echo("  Cache disabled — running detection...")
        pages = _detect_and_cache(
            images, conf, archive_path, archive_hash, model_hash, resolved_model
        )

    sorted_pages = [
        PageResult(
            filename=page.filename,
            size=page.size,
            panels=sort_panels(page.panels, rtl=rtl),
        )
        for page in pages
    ]

    url = f"http://127.0.0.1:{port}"
    typer.echo(f"Starting reader on {url}")
    typer.echo("Press Ctrl+C to stop")

    import comic_panel.server as server

    server.pages_data = sorted_pages
    server.rtl_mode = rtl
    server.extraction_dir = images[0].parent if images else None

    if open_browser:
        timer = threading.Timer(0.5, webbrowser.open, args=[url])
        timer.daemon = True
        timer.start()

    try:
        uvicorn.run(
            server.app,
            host="127.0.0.1",
            port=port,
            log_level="info",
        )
    except OSError as e:
        if "in use" in str(e).lower() or "address" in str(e).lower():
            typer.echo(
                f"Error: Port {port} is already in use. Use --port to choose another.",
                err=True,
            )
        else:
            typer.echo(f"Error starting server: {e}", err=True)
        raise typer.Exit(code=1)


def _detect_and_cache(
    images: list[Path],
    conf: float,
    archive_path: Path,
    archive_hash: str,
    model_hash: str,
    model_path: Path,
) -> list[PageResult]:
    """Run detection with a progress bar and save results to cache."""
    with typer.progressbar(length=len(images), label="Detecting panels") as progress:
        pages = detect_panels(
            images,
            conf=conf,
            model_path=model_path,
            on_progress=lambda _done, _total: progress.update(1),
        )

    entry = CacheEntry(
        model_hash=model_hash,
        pages=pages,
        created_at=datetime.datetime.now().isoformat(),
        conf=conf,
        schema_version=CACHE_SCHEMA_VERSION,
    )
    save_cache(archive_path, entry, archive_hash=archive_hash)
    return pages


if __name__ == "__main__":
    app()
