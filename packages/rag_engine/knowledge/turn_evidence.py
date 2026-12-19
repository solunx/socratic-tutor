"""Shim — moved to ``tutor_adapters.turn_evidence`` (Neon #12)."""
from __future__ import annotations
from tutor_adapters.turn_evidence import *  # noqa: F403
from tutor_adapters import turn_evidence as _te
__all__ = [n for n in dir(_te) if not n.startswith("_")]
