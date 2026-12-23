"""Turn-evidence glue is tutor-specific — not part of rag-engine.

Import from ``tutor_adapters.turn_evidence`` instead.
This module remains only so old paths fail with a clear error.
"""
from __future__ import annotations

raise ImportError(
    "knowledge.turn_evidence moved to tutor_adapters.turn_evidence "
    "(tutor-only; not part of shared rag-engine)"
)
