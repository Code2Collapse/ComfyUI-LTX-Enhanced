"""Stop-button check for long per-frame / per-chunk loops (L9.525). Independent of the planning core.

``check()`` raises ComfyUI's ``InterruptProcessingException`` when the user pressed Stop. It never imports ComfyUI:
it uses ``comfy.model_management`` only when ComfyUI has already loaded it (always the case inside a running server),
so the planning modules keep their "no ComfyUI import" rule and stay a no-op in stand-alone use and tests.
"""
from __future__ import annotations

import sys


def check() -> None:
    """Raise ``InterruptProcessingException`` if the user clicked Stop; a no-op outside ComfyUI."""
    mm = sys.modules.get("comfy.model_management")
    throw = getattr(mm, "throw_exception_if_processing_interrupted", None) if mm is not None else None
    if throw is not None:
        throw()
