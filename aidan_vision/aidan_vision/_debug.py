"""Debug logging gated by ``AIDAN_VISION_DEBUG`` or ``--debug`` on CLIs."""

from __future__ import annotations

import os


def debug_enabled() -> bool:
    v = os.environ.get("AIDAN_VISION_DEBUG", "").strip().lower()
    return True


def dlog(msg: str) -> None:
    if debug_enabled():
        print(f"[aidan_vision:debug] {msg}", flush=True)


def enable_debug_from_cli() -> None:
    os.environ["AIDAN_VISION_DEBUG"] = "1"
