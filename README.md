# Suikire

![](./res/icon.jpg)

A CLI tool for reading manga/comic archives panel-by-panel with RF-DETR (ONNX) panel detection and a local web reader.

## How It Works

```
suikire path/to/comic.cbz
```

1. **Extract** — unpacks the comic archive (CBZ, ZIP, CBR), flattens images losslessly
2. **Sort** — natural sort for proper page ordering
3. **Detect** — RF-DETR ONNX model (auto-downloaded on first run) finds panel bounding boxes with IoU deduplication and spread-aware BSP reading order, converting to Kumiko-compatible format
4. **Cache** — stores results as JSON with detector, model-hash, confidence, and schema invalidation
5. **Read** — launches a local web reader at `http://127.0.0.1:8000`

## Usage

```bash
# Basic usage (auto-downloads RF-DETR ONNX on first run, auto-selects DirectML/CUDA/ROCm/CPU)
uv run suikire example.cbz

# Open the reader automatically in your default browser
uv run suikire example.cbz --open

# Manga mode (right-to-left reading, including 2-page spreads)
uv run suikire example.cbz --rtl

# Select ONNX Runtime device (auto, dml, cuda, rocm, cpu)
uv run suikire example.cbz --device dml
uv run suikire example.cbz --device cpu

# Use custom ONNX model weights
uv run suikire example.cbz --model path/to/model.onnx

# Custom port and confidence threshold (default: 0.40)
uv run suikire example.cbz --port 8999 --conf 0.5

# Read a CBR (RAR) file
uv run suikire example.cbr --port 8999

# Skip cache, force re-detection
uv run suikire example.cbz --no-cache
```

Keyboard shortcuts in the reader: left/right arrows for prev/next, `p` to toggle page/panel mode.

## Project Structure

```
src/comic_panel/
    cli.py        # typer CLI entry point
    constants.py  # shared constants, detector defaults, model path resolvers
    types.py      # dataclasses (Panel, PageResult, CacheEntry)
    extract.py    # archive extraction (CBZ, ZIP, CBR)
    sort.py       # natural sort for page ordering
    detect.py     # detection API, IoU dedup, spread-aware BSP panel sorting
    detectors/
        rfdetr.py # isolated RF-DETR ONNX Runtime backend & Hugging Face auto-download
    cache.py      # JSON cache with detector & model-hash invalidation
    server.py     # FastAPI reader server
    reader.py     # HTML template with inline panel JSON
    static/       # Kumiko reader frontend (reader.js, style.css, jQuery)
tests/            # pytest test suite
```

## Installation

```bash
git clone https://github.com/q8f13/suikire.git && cd suikire
uv sync
```

### Panel Detection Model & Hardware Acceleration

- **RF-DETR ONNX**: Automatically downloads `manga-panel-rfdetr-med-576.onnx` from [forkger/manga-panel-rfdetr](https://huggingface.co/forkger/manga-panel-rfdetr) into `~/.cache/suikire/models/` on first run — no PyTorch or manual weight downloads required. You can also pass a local `.onnx` file via `--model` or `SUIKIRE_MODEL_PATH`.
- **GPU Acceleration**: On Windows, `onnxruntime-directml` is installed automatically for GPU acceleration on both NVIDIA and AMD GPUs via DirectML (`--device auto` or `--device dml`). On Linux/macOS, `onnxruntime` runs on CPU by default (or CUDA/ROCm if the corresponding ONNX Runtime provider package is installed). Use `--device cpu` to force CPU execution.

### CBR Support (RAR archives)

CBR files require `unrar` to be installed on your system:

- **Windows**: Download from [rarlab.com](https://www.rarlab.com/download.htm) and add to PATH
- **macOS**: `brew install unrar`
- **Linux**: `apt install unrar` / `dnf install unrar`

If unrar is not found, a clear error message will be displayed.

## Credits & Licensing

### Panel Detection Model

- **RF-DETR ONNX**: [manga-panel-rfdetr](https://huggingface.co/forkger/manga-panel-rfdetr) by forkger.

### Reader Frontend

The reader interface (`reader.js`, `style.css`) is from [Kumiko, the Comics Cutter](https://github.com/njean42/kumiko) by njean42, licensed under **AGPL-3.0**. Only the frontend static files are used — all panel detection is done by our own RF-DETR ONNX pipeline.

### This Project

Licensed under **GNU AGPL-3.0** to comply with Kumiko's copyleft license (AGPL-3.0).

## Roadmap

- [x] **More archive format support** — CBZ, ZIP, CBR done; 7z, PDF pending
- [x] **Improve irregular panel detection** — RF-DETR ONNX detector with IoU deduplication preserving inset panels and BSP reading order
- [x] **Two-page spread detection** — auto-detect wide spreads and sort each page half cleanly (with full-width spanning panel support)
- [ ] **Streaming panel detection** — process pages on-demand instead of all upfront
- [ ] **Manga organization UX** — library view, series grouping, reading progress tracking
- [ ] **Performance** — DirectML/CUDA/ROCm ONNX GPU acceleration done; parallel page processing and incremental cache pending
- [ ] **Configurable hotkeys & themes** — user-customizable keyboard shortcuts and dark/light themes
- [ ] **Multi-language UI** — i18n support for reader interface
