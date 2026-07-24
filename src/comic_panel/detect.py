"""YOLO panel detection module with format conversion."""

from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

from comic_panel.constants import DEFAULT_CONF, MIN_PANEL_SIZE, MODEL_PATH
from comic_panel.types import PageResult, Panel

_model: YOLO | None = None


def _remove_overlapping(panels: list[Panel]) -> list[Panel]:
    """Remove overlapping panels, keeping the one with higher confidence.

    When two bounding boxes significantly overlap, the lower-confidence
    detection is discarded. Overlap threshold: 50% by area ratio.
    """
    if len(panels) <= 1:
        return panels

    # Sort by confidence descending — process most confident first
    sorted_panels = sorted(panels, key=lambda p: p.conf, reverse=True)
    kept: list[Panel] = []

    for candidate in sorted_panels:
        duplicate = False
        for existing in kept:
            # Compute intersection area
            ix = max(candidate.x, existing.x)
            iy = max(candidate.y, existing.y)
            iw = min(candidate.x + candidate.w, existing.x + existing.w) - ix
            ih = min(candidate.y + candidate.h, existing.y + existing.h) - iy
            if iw <= 0 or ih <= 0:
                continue  # No overlap
            intersection = iw * ih
            # Use ratio: intersection / min area
            min_area = min(candidate.w * candidate.h, existing.w * existing.h)
            if intersection / min_area > 0.5:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return kept


def _sort_panels_manga(panels: list[Panel], page_w: int, page_h: int) -> list[Panel]:
    """Reorder panels for manga reading: top-to-bottom, then right-to-left.

    Uses center-y overlap grouping: adjacent panels in center-y order are
    considered same row if their vertical overlap exceeds 50% of the
    shorter panel's height. Within each row, sorts by center-x descending.
    """
    if len(panels) <= 1:
        return panels

    # Sort by center-y (top-to-bottom)
    by_cy = sorted(panels, key=lambda p: p.y + p.h / 2)

    # Group into rows by vertical overlap (>50% of shorter panel height)
    rows: list[list[Panel]] = []
    current = [by_cy[0]]
    for i in range(1, len(by_cy)):
        prev = current[-1]
        curr = by_cy[i]
        overlap = min(prev.y + prev.h, curr.y + curr.h) - max(prev.y, curr.y)
        min_h = min(prev.h, curr.h)
        if overlap > min_h * 0.5:
            current.append(curr)
        else:
            rows.append(current)
            current = [curr]
    rows.append(current)

    # Split spanning panels: if a row has panels much taller than its
    # median height, move them to their own row above the rest.
    refined: list[list[Panel]] = []
    for row in rows:
        if len(row) <= 1:
            refined.append(row)
            continue
        heights = sorted(p.h for p in row)
        med_h = heights[len(heights) // 2]
        # Find first panel not "tall" relative to median
        split = 0
        for i, p in enumerate(row):
            if p.h <= med_h * 1.6:
                break
            split = i + 1
        if 0 < split < len(row):
            refined.append(row[:split])
            refined.append(row[split:])
        else:
            refined.append(row)
    rows = refined

    # Split by vertical gaps: if consecutive panels within a row have
    # a gap >1.5x the row's median height, split into separate rows.
    refined = []
    for row in rows:
        if len(row) <= 1:
            refined.append(row)
            continue
        by_y = sorted(row, key=lambda p: p.y)
        heights = sorted(p.h for p in by_y)
        med_h = heights[len(heights) // 2]
        gap_threshold = med_h * 1.5
        start = 0
        for i in range(1, len(by_y)):
            gap = by_y[i].y - (by_y[i - 1].y + by_y[i - 1].h)
            if gap > gap_threshold:
                refined.append(by_y[start:i])
                start = i
        refined.append(by_y[start:])
    rows = refined

    # Within each row: sort by right-edge descending (right-to-left),
    # with same-right-edge panels sorted top-to-bottom by y.
    for row in rows:
        row.sort(key=lambda p: (-round((p.x + p.w) / 10), p.y))

    return [p for row in rows for p in row]



def _get_model() -> YOLO:
    """Load the YOLO model once (singleton pattern)."""
    global _model
    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model file '{MODEL_PATH}' not found. "
                "Place the YOLO model file in the current directory."
            )
        _model = YOLO(str(MODEL_PATH))
    return _model


def detect_panels(
    image_paths: list[Path], conf: float = DEFAULT_CONF
) -> list[PageResult]:
    """Detect comic panels in a list of images using YOLO.

    Converts YOLO xyxy [x1, y1, x2, y2] to kumiko xywh [x, y, w, h].
    For images with no detections, returns a single full-page panel.

    Args:
        image_paths: Paths to images to analyze.
        conf: YOLO confidence threshold (0.0-1.0).

    Returns:
        List of PageResult with panels in xywh format.
    """
    model = _get_model()
    page_results = []

    # Process one image at a time to avoid loading entire CBZ into memory
    for img_path in image_paths:
        result = model.predict(
            source=str(img_path),
            conf=conf,
            verbose=False,
        )[0]

        # Apply EXIF correction and get image dimensions
        img = Image.open(img_path)
        img = ImageOps.exif_transpose(img)
        w, h = img.size

        if result.boxes is None or len(result.boxes) == 0:
            # Empty page fallback: single full-page panel
            panels = [Panel(x=0, y=0, w=w, h=h, conf=0.0)]
        else:
            panels = []
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf_val = float(box.conf.item())
                panels.append(
                    Panel(
                        x=int(x1),
                        y=int(y1),
                        w=int(x2 - x1),
                        h=int(y2 - y1),
                        conf=round(conf_val, 4),
                    )
                )

        # Filter out panels smaller than minimum size
        panels = [p for p in panels if p.w >= MIN_PANEL_SIZE and p.h >= MIN_PANEL_SIZE]

        # Remove overlapping detections (keep higher confidence)
        panels = _remove_overlapping(panels)

        # Reorder for manga reading: right-to-left, top-to-bottom
        panels = _sort_panels_manga(panels, w, h)

        # If only one panel, expand it to full page for better UX
        if len(panels) == 1 and panels[0].conf > 0.0:
            panels[0] = Panel(x=0, y=0, w=w, h=h, conf=panels[0].conf)

        page_results.append(
            PageResult(
                filename=img_path.name,
                size=[w, h],
                panels=panels,
            )
        )

    return page_results


def compute_model_hash() -> str:
    """Compute SHA-256 hash of the model file for cache invalidation."""
    return __import__("hashlib").sha256(MODEL_PATH.read_bytes()).hexdigest()
