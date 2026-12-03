"""Tests for panel detection, overlap removal, provider selection, and reading-order sorting."""

from pathlib import Path
import time

import pytest

from comic_panel.constants import RFDETR_HF_FILENAME
from comic_panel.detect import (
    _remove_overlapping,
    compute_model_hash,
    detect_panels,
    sort_panels,
)
import comic_panel.detectors.rfdetr as rfdetr_mod
from comic_panel.detectors.rfdetr import select_onnx_providers
from comic_panel.types import Panel


def test_sort_panels_ltr_and_rtl_grid():
    tl = Panel(x=10, y=10, w=200, h=200, conf=0.9)
    tr = Panel(x=230, y=10, w=200, h=200, conf=0.9)
    bl = Panel(x=10, y=230, w=200, h=200, conf=0.9)
    br = Panel(x=230, y=230, w=200, h=200, conf=0.9)

    shuffled = [br, tl, bl, tr]
    assert sort_panels(shuffled, rtl=False) == [tl, tr, bl, br]
    assert sort_panels(shuffled, rtl=True) == [tr, tl, br, bl]


def test_sort_panels_single_and_empty():
    assert sort_panels([], rtl=False) == []
    p = Panel(0, 0, 100, 100, conf=0.8)
    assert sort_panels([p], rtl=True) == [p]


def test_sort_panels_tall_side_panel_keeps_stacked_top_above_bottom():
    """Tall right panel beside two stacked left panels where bottom-left is wider."""
    tall_right = Panel(x=520, y=50, w=380, h=600, conf=0.95)
    top_left = Panel(x=50, y=50, w=400, h=280, conf=0.95)
    bottom_left_wider = Panel(x=50, y=360, w=440, h=290, conf=0.95)

    shuffled = [bottom_left_wider, top_left, tall_right]
    assert sort_panels(shuffled, rtl=True) == [tall_right, top_left, bottom_left_wider]
    assert sort_panels(shuffled, rtl=False) == [top_left, bottom_left_wider, tall_right]


def test_sort_panels_spread_rtl_and_ltr_finishes_one_half_before_other():
    # 1500x1000 2-page spread (aspect 1.5 >= 1.15, mid_x = 750)
    r_top = Panel(x=800, y=50, w=650, h=400, conf=0.9)
    r_bot = Panel(x=800, y=500, w=650, h=420, conf=0.9)
    l_top = Panel(x=50, y=50, w=650, h=400, conf=0.9)
    l_bot = Panel(x=50, y=500, w=650, h=420, conf=0.9)

    shuffled = [l_bot, r_bot, l_top, r_top]

    # RTL: finish right page top->bottom, then left page top->bottom
    assert sort_panels(shuffled, rtl=True, page_w=1500, page_h=1000) == [
        r_top,
        r_bot,
        l_top,
        l_bot,
    ]
    # LTR: finish left page top->bottom, then right page top->bottom
    assert sort_panels(shuffled, rtl=False, page_w=1500, page_h=1000) == [
        l_top,
        l_bot,
        r_top,
        r_bot,
    ]


def test_sort_panels_spread_with_top_spanning_panel():
    # Full-width top banner crossing mid_x=750, followed by 2x2 halves below
    banner = Panel(x=40, y=20, w=1420, h=220, conf=0.95)
    r_mid = Panel(x=800, y=280, w=650, h=300, conf=0.9)
    r_bot = Panel(x=800, y=620, w=650, h=320, conf=0.9)
    l_mid = Panel(x=50, y=280, w=650, h=300, conf=0.9)
    l_bot = Panel(x=50, y=620, w=650, h=320, conf=0.9)

    shuffled = [l_bot, r_bot, banner, l_mid, r_mid]

    assert sort_panels(shuffled, rtl=True, page_w=1500, page_h=1000) == [
        banner,
        r_mid,
        r_bot,
        l_mid,
        l_bot,
    ]
    assert sort_panels(shuffled, rtl=False, page_w=1500, page_h=1000) == [
        banner,
        l_mid,
        l_bot,
        r_mid,
        r_bot,
    ]


def test_remove_overlapping_keeps_higher_confidence():
    high = Panel(x=10, y=10, w=200, h=200, conf=0.95)
    low_dup = Panel(x=20, y=20, w=190, h=190, conf=0.40)
    separate = Panel(x=300, y=10, w=200, h=200, conf=0.80)

    kept = _remove_overlapping([low_dup, separate, high])
    assert high in kept
    assert separate in kept
    assert low_dup not in kept


def test_remove_overlapping_preserves_inset_panel_and_drops_high_iou_duplicate():
    # 111__p03-style: large L-shaped/background panel containing a smaller inset panel
    large_outer = Panel(x=50, y=50, w=900, h=1200, conf=0.92)
    inset_panel = Panel(x=120, y=140, w=320, h=360, conf=0.86)
    # Near-duplicate of large_outer (IoU > 0.7)
    outer_dup = Panel(x=58, y=56, w=888, h=1190, conf=0.65)

    kept = _remove_overlapping([outer_dup, inset_panel, large_outer], iou_threshold=0.7)
    assert large_outer in kept
    assert inset_panel in kept
    assert outer_dup not in kept


def test_select_onnx_providers_auto_priority(monkeypatch):
    monkeypatch.setattr(
        rfdetr_mod.ort,
        "get_available_providers",
        lambda: ["CPUExecutionProvider", "DmlExecutionProvider"],
    )
    assert select_onnx_providers("auto") == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]

    monkeypatch.setattr(
        rfdetr_mod.ort,
        "get_available_providers",
        lambda: [
            "CPUExecutionProvider",
            "DmlExecutionProvider",
            "CUDAExecutionProvider",
        ],
    )
    assert select_onnx_providers("auto") == [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_select_onnx_providers_explicit_and_errors(monkeypatch):
    monkeypatch.setattr(
        rfdetr_mod.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    assert select_onnx_providers("cpu") == ["CPUExecutionProvider"]
    assert select_onnx_providers("dml") == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_onnx_providers("directml") == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]

    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        select_onnx_providers("cuda")

    with pytest.raises(ValueError, match="Unsupported device"):
        select_onnx_providers("tpu")


def test_compute_model_hash_explicit_path(tmp_path: Path):
    fake_model = tmp_path / "model.onnx"
    fake_model.write_bytes(b"rfdetr-onnx-bytes")
    h_rfdetr = compute_model_hash(model_path=fake_model, detector="rfdetr")
    h_yolo = compute_model_hash(model_path=fake_model, detector="yolo")
    assert h_rfdetr == h_yolo
    assert len(h_rfdetr) == 64
    assert all(c in "0123456789abcdef" for c in h_rfdetr)


@pytest.mark.slow
def test_rfdetr_real_smoke(test_cbz_path: Path):
    from comic_panel.extract import extract_zip

    # Reuse the cached user model if already downloaded so isolated_cache_dir
    # does not force a redundant 130 MB Hugging Face download on every test run.
    cached_model = Path.home() / ".cache" / "suikire" / "models" / RFDETR_HF_FILENAME
    model_path = cached_model if cached_model.is_file() else None

    real_cbz_candidates = [
        Path("3 第03话.cbz"),
        Path("1 第01话.cbz"),
    ]
    target_cbz = next((p for p in real_cbz_candidates if p.is_file()), test_cbz_path)
    images = extract_zip(target_cbz)
    assert len(images) >= 1

    # Pick a representative content page (index 2 if available, else index 0)
    sample_page = images[2] if len(images) > 2 else images[0]

    # Warm session + measure single-page inference speed
    t0 = time.perf_counter()
    results = detect_panels(
        [sample_page],
        detector="rfdetr",
        device="auto",
        rtl=True,
        model_path=model_path,
    )
    elapsed_s = time.perf_counter() - t0

    assert len(results) == 1
    page = results[0]
    w, h = page.size
    assert w > 0 and h > 0
    assert len(page.panels) >= 1
    for p in page.panels:
        assert p.w > 0 and p.h > 0
        assert 0 <= p.x < w and 0 <= p.y < h
        assert p.x + p.w <= w and p.y + p.h <= h
    # Generous upper bound covering first-run session init on CPU or DirectML
    assert elapsed_s < 60.0, f"RF-DETR smoke test too slow: {elapsed_s:.2f}s"


@pytest.mark.slow
@pytest.mark.skipif(not Path("best.pt").is_file(), reason="best.pt not present")
def test_empty_pages_fallback_yolo(test_cbz_path: Path):
    from comic_panel.extract import extract_zip

    images = extract_zip(test_cbz_path)
    assert len(images) == 3
    results = detect_panels(images[:1], conf=0.95, detector="yolo")
    assert len(results) == 1
    assert len(results[0].panels) >= 1
    for p in results[0].panels:
        assert p.w > 0 and p.h > 0
        assert p.x >= 0 and p.y >= 0


@pytest.mark.slow
@pytest.mark.skipif(not Path("best.pt").is_file(), reason="best.pt not present")
def test_panel_format_conversion_yolo():
    if Path("141.jpg").exists():
        results = detect_panels([Path("141.jpg")], conf=0.25, detector="yolo")
        assert len(results) == 1
        for panel in results[0].panels:
            assert panel.w > 0
            assert panel.h > 0
            assert panel.x >= 0
            assert panel.y >= 0


@pytest.mark.slow
@pytest.mark.skipif(not Path("best.pt").is_file(), reason="best.pt not present")
def test_compute_model_hash_yolo():
    h = compute_model_hash(detector="yolo")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)
