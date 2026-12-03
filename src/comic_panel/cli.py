"""CLI entry point for Suikire."""

import datetime
import os
import threading
import webbrowser
from pathlib import Path

import typer
import uvicorn

from comic_panel.cache import load_cache, save_cache
from comic_panel.constants import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_DETECTOR,
    DEFAULT_PORT,
    RFDETR_HF_FILENAME,
    SUPPORTED_ARCHIVE_EXTENSIONS,
    SUPPORTED_DETECTORS,
    resolve_default_conf,
    resolve_model_path,
)
from comic_panel.detect import compute_model_hash, detect_panels, sort_panels
from comic_panel.detectors.rfdetr import ensure_rfdetr_model
from comic_panel.extract import compute_archive_hash, extract_archive
from comic_panel.types import CacheEntry, PageResult

SUPPORTED_DEVICES: set[str] = {"auto", "dml", "directml", "cuda", "rocm", "cpu"}

app = typer.Typer()


@app.command()
def main(
    archive_path: Path = typer.Argument(
        ..., help="Path to the comic archive (.cbz, .zip, .cbr)"
    ),
    detector: str = typer.Option(
        DEFAULT_DETECTOR,
        "--detector",
        help="Panel detector backend (rfdetr or yolo)",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Inference device for ONNX runtime (auto, dml, cuda, rocm, cpu)",
    ),
    conf: float | None = typer.Option(
        None,
        "--conf",
        help="Detection confidence threshold (0.0-1.0; defaults to 0.40 for rfdetr, 0.01 for yolo)",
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
        None, "--model", help="Path to model weights (.onnx for rfdetr, .pt for yolo)"
    ),
    open_browser: bool = typer.Option(
        False, "--open/--no-open", help="Open the reader in your default browser"
    ),
) -> None:
    """Suikire — extract pages, detect panels, host local reader."""

    detector = detector.strip().lower()
    if detector not in SUPPORTED_DETECTORS:
        supported = ", ".join(sorted(SUPPORTED_DETECTORS))
        typer.echo(
            f"Error: unsupported detector '{detector}'. Supported: {supported}",
            err=True,
        )
        raise typer.Exit(code=1)

    device = device.strip().lower()
    if device not in SUPPORTED_DEVICES:
        typer.echo(
            f"Error: unsupported device '{device}'. Choose from: auto, dml, cuda, rocm, cpu",
            err=True,
        )
        raise typer.Exit(code=1)

    resolved_conf = resolve_default_conf(detector) if conf is None else conf
    if not 0.0 <= resolved_conf <= 1.0:
        typer.echo(
            f"Error: --conf must be between 0.0 and 1.0, got {resolved_conf}", err=True
        )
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

    if detector == "rfdetr":
        if model is not None and not model.is_file():
            typer.echo(f"Error: Model file not found: {model}", err=True)
            raise typer.Exit(code=1)
        if model is None and not os.environ.get("SUIKIRE_MODEL_PATH"):
            expected_model = resolve_model_path(None, detector="rfdetr")
            if not expected_model.is_file():
                typer.echo(
                    f"Downloading RF-DETR model ({RFDETR_HF_FILENAME}) from Hugging Face..."
                )
        try:
            resolved_model = ensure_rfdetr_model(model)
        except Exception as e:
            typer.echo(f"Error loading RF-DETR model: {e}", err=True)
            raise typer.Exit(code=1)
    else:
        resolved_model = resolve_model_path(model, detector="yolo")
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

    model_hash = compute_model_hash(resolved_model, detector=detector)

    if not no_cache:
        cached = load_cache(
            archive_path,
            model_hash,
            conf=resolved_conf,
            detector=detector,
            archive_hash=archive_hash,
        )
        if cached is not None:
            typer.echo("  Using cached panel data")
            pages = cached.pages
        else:
            typer.echo("  No valid cache — running detection...")
            pages = _detect_and_cache(
                images,
                resolved_conf,
                archive_path,
                archive_hash,
                model_hash,
                resolved_model,
                detector=detector,
                device=device,
                rtl=rtl,
            )
    else:
        typer.echo("  Cache disabled — running detection...")
        pages = _detect_and_cache(
            images,
            resolved_conf,
            archive_path,
            archive_hash,
            model_hash,
            resolved_model,
            detector=detector,
            device=device,
            rtl=rtl,
        )

    sorted_pages = [
        PageResult(
            filename=page.filename,
            size=page.size,
            panels=sort_panels(
                page.panels,
                rtl=rtl,
                page_w=page.size[0],
                page_h=page.size[1],
            ),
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
    detector: str = DEFAULT_DETECTOR,
    device: str = "auto",
    rtl: bool = False,
) -> list[PageResult]:
    """Run detection with a progress bar and save results to cache."""
    try:
        with typer.progressbar(length=len(images), label="Detecting panels") as progress:
            pages = detect_panels(
                images,
                conf=conf,
                model_path=model_path,
                detector=detector,
                device=device,
                rtl=rtl,
                on_progress=lambda _done, _total: progress.update(1),
            )
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        typer.echo(f"Error during panel detection: {e}", err=True)
        raise typer.Exit(code=1)

    entry = CacheEntry(
        model_hash=model_hash,
        pages=pages,
        created_at=datetime.datetime.now().isoformat(),
        conf=conf,
        schema_version=CACHE_SCHEMA_VERSION,
        detector=detector,
    )
    save_cache(archive_path, entry, archive_hash=archive_hash)
    return pages


if __name__ == "__main__":
    app()
