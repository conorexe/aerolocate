"""The analyzers. Each is an independent module that emits structured evidence.

``load_all`` imports every analyzer module so the registry populates itself. Import errors
are swallowed with a note rather than raised: an optional dependency missing for the OCR cue
must not stop a Doppler search from running.
"""

from __future__ import annotations

import importlib
import warnings

MODULES = (
    "exif",
    "enf",
    "shadow",
    "celestial",
    "visual_cues",
    "acoustics",
    "thunder",
    "weather",
    "doppler",
    "aircraft_visual",
)

_loaded = False


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    for name in MODULES:
        try:
            importlib.import_module(f".{name}", __name__)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"analyzer {name!r} unavailable: {type(exc).__name__}: {exc}", stacklevel=2)
    _loaded = True
