"""
Stable claim-verification API — usable by the tutor and by other agents.

This module is the only contract other code should depend on for
"does this claim follow from that evidence?". No tutor/policy imports.

Typical use::

    from verify.api import check_claim

    result = check_claim(
        "Bij EV Boost mag de auto laden zonder zon zolang de packs boven de reserve zitten",
        evidence=["EV Boost zonder import ontlaadt de packs tot de ingestelde rest. Alles boven die keep mag naar de auto."],
    )
    # result.label in {"entailment", "contradiction", "neutral"}
    # result.claim_hint in {"true", "false", "unverified"}

Never raises: on missing backend or empty input → neutral / unverified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from verify import nli


@dataclass
class ClaimResult:
    """Structured NLI outcome for one claim against evidence text(s)."""

    label: str  # entailment | contradiction | neutral
    claim_hint: str  # true | false | unverified  (tutor-judge mapping)
    scores: dict[str, float] = field(default_factory=dict)
    best_premise: str | None = None
    backend: str = "unavailable"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hint(label: str) -> str:
    if label == "entailment":
        return "true"
    if label == "contradiction":
        return "false"
    return "unverified"


def _normalize_evidence(evidence: Sequence[Any] | None) -> list[str]:
    """Accept plain strings or snippet dicts ({text: ...}) from knowledge packs."""
    out: list[str] = []
    for item in evidence or []:
        if isinstance(item, dict):
            t = item.get("text") or item.get("snippet") or item.get("content") or ""
            if t:
                out.append(str(t))
        elif item is not None:
            s = str(item).strip()
            if s:
                out.append(s)
    return out


def check_claim(
    claim: str,
    evidence: Sequence[Any] | None = None,
    *,
    max_premises: int = 6,
) -> ClaimResult:
    """
    Check whether `claim` is entailed / contradicted / neutral w.r.t. evidence.

    Parameters
    ----------
    claim:
        Learner (or agent) statement to verify.
    evidence:
        List of premise strings, or knowledge snippets with a ``text`` field.
    max_premises:
        Cap on how many evidence pieces to score (best-of aggregation).

    Returns
    -------
    ClaimResult
        Always a result object; never raises.
    """
    claim = (claim or "").strip()
    texts = _normalize_evidence(evidence)
    if not claim or not texts:
        return ClaimResult(
            label="neutral",
            claim_hint="unverified",
            scores={"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0},
            backend="skipped:empty",
        )

    raw = nli.score_claim_against_evidence(claim, texts, max_premises=max_premises)
    label = str(raw.get("label") or "neutral")
    if label not in ("entailment", "contradiction", "neutral"):
        label = "neutral"
    return ClaimResult(
        label=label,
        claim_hint=_hint(label),
        scores=dict(raw.get("scores") or {}),
        best_premise=raw.get("best_premise"),
        backend=str(raw.get("backend") or "unknown"),
        detail={"per_premise": raw.get("per_premise") or []},
    )


def backend_available() -> bool:
    """Whether the NLI model stack can run on this machine."""
    return nli.available()


__all__ = [
    "ClaimResult",
    "check_claim",
    "backend_available",
]
