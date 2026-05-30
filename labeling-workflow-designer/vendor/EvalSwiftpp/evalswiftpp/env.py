"""Centralized environment variable constants for EvalSwift++.

All values are read from ``os.environ`` at import time (after ``load_dotenv()``
in ``__main__``).  Downstream code should ``from evalswiftpp.env import X``.

Per-dataset env vars (e.g. ``HIGHLIGHT_BENCH_SAMPLE_FPS``) are resolved in
``BaseDatasetPP`` helpers — this module only exposes the global defaults.

Naming convention:
  - Global: ``EVALSWIFTPP_<NAME>``
  - Per-dataset: ``<DATASET>_<NAME>``  (e.g. ``HIGHLIGHT_BENCH_SAMPLE_FPS``)
"""

from __future__ import annotations

import os
from typing import Tuple


def _parse_bool(val: str) -> bool:
    """Parse common truthy strings (``"true"``/``"1"``/``"yes"``/``"on"``)."""
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _parse_resize(val: str) -> Tuple[int, int] | None:
    """Parse ``"WxH"`` → ``(W, H)`` or ``""`` / ``"none"`` → ``None``."""
    if not val or val.lower() == "none":
        return None
    parts = val.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resize format: {val!r}, expected 'WxH' (e.g. '224x224')")
    return (int(parts[0]), int(parts[1]))


# ---------------------------------------------------------------------------
# Global constants (read once at import time)
# ---------------------------------------------------------------------------

CACHE_DIR: str = os.environ.get("EVALSWIFTPP_CACHE_DIR", ".evalswiftpp_cache")

INPUT_MODE: str = os.environ.get("EVALSWIFTPP_INPUT_MODE", "video")
SAMPLE_FPS: float = float(os.environ.get("EVALSWIFTPP_SAMPLE_FPS", 2.0))
RESIZE: Tuple[int, int] | None = _parse_resize(os.environ.get("EVALSWIFTPP_RESIZE", ""))
JPEG_QUALITY: int = int(os.environ.get("EVALSWIFTPP_JPEG_QUALITY", 95))

USE_AUDIO: bool = _parse_bool(os.environ.get("EVALSWIFTPP_USE_AUDIO", "False"))

DECORD_TIMEOUT: int = int(os.environ.get("EVALSWIFTPP_DECORD_TIMEOUT", 300))
EXTRACT_WORKERS: int = int(os.environ.get("EVALSWIFTPP_EXTRACT_WORKERS", min(32, os.cpu_count() or 32)))
