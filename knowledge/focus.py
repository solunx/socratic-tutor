"""Shim — moved to ``tutor_adapters.focus`` (Neon #12)."""
from __future__ import annotations
from tutor_adapters.focus import *  # noqa: F403
from tutor_adapters import focus as _focus
__all__ = [n for n in dir(_focus) if not n.startswith("_")]
