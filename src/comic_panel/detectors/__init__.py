"""Panel detector backends for Suikire."""

from comic_panel.detectors.rfdetr import (
    detect_rfdetr,
    ensure_rfdetr_model,
    format_provider_name,
    get_active_provider,
    select_onnx_providers,
)

__all__ = [
    "detect_rfdetr",
    "ensure_rfdetr_model",
    "format_provider_name",
    "get_active_provider",
    "select_onnx_providers",
]
