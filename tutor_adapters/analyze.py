"""Merged classify+judge analysis call (Neon #10).

One structured LLM call per turn instead of classify → judge (2–3 calls).
Falls back to legacy split path when disabled or on parse failure.

Env:
  TUTOR_MERGED_ANALYZE=1   enable one-call analyze (opt-in)
  TUTOR_MERGED_ANALYZE=0   default — separate classify + judge (stable for scripted tests)
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_INTENTS = (
    "answer", "asks_hint", "asks_reveal", "asks_clarification", "side_question",
    "insight", "challenges_tutor", "frustration", "off_topic",
)
_CORRECTNESS = ("correct", "partial", "incorrect", "unknown")
_VERDICTS = ("correct", "partial", "incorrect", "uncertain", "off_target")
_CLAIMS = ("true", "false", "unverified")
_RESP = ("yes", "partly", "no")

_ANALYZE_SYSTEM = (
    "You analyse ONE learner message in a tutoring dialogue. Any language. "
    "Return JSON only with these keys (this order):\n"
    '{"intent":"<intent>","correctness":"<correct|partial|incorrect|unknown>",'
    '"verdict":"<correct|partial|incorrect|uncertain|off_target>",'
    '"claim":"<true|false|unverified>","responsive":"<yes|partly|no>",'
    '"support":"<verbatim excerpt from setup/evidence or null>",'
    '"reason":"<one short sentence>","missing":"<what is missing or null>",'
    '"analysis":"<one short sentence of reasoning>"}\n'
    "intent: answer=tries to answer tutor's last question; asks_hint; asks_reveal; "
    "asks_clarification; side_question; insight; challenges_tutor; frustration; off_topic.\n"
    "correctness only for intent=answer; else unknown.\n"
    "POLARITY (critical):\n"
    "- claim = truth vs SETUP/SOURCE EVIDENCE only (not vs the tutor's opinion).\n"
    "- If any checkable assertion CONTRADICTS the evidence/setup → claim=false AND "
    "verdict=incorrect (or partial only if another atomic claim is clearly supported). "
    "Never use claim=unverified or verdict=partial to soften a clear contradiction.\n"
    "- If evidence supports the assertion → claim=true.\n"
    "- If evidence is silent → claim=unverified (do not guess false).\n"
    "- responsive=yes/partly/no = did they address the tutor's question (independent of claim).\n"
    "A true claim that does not answer the question → claim=true, responsive=no, verdict=off_target.\n"
    "Never lecture. Never invent evidence. JSON only."
)

def merged_analyze_enabled() -> bool:
    v = (os.environ.get("TUTOR_MERGED_ANALYZE", "0") or "0").strip().lower()
    return v in ("1", "true", "yes", "on")


def _norm(s: Any) -> str:
    return str(s or "").strip().lower()


def parse_analyze_payload(d: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate merged analyze JSON → {intent, correctness, judge_fields…} or None."""
    if not isinstance(d, dict):
        return None
    intent = _norm(d.get("intent"))
    if intent not in _INTENTS:
        return None
    corr = _norm(d.get("correctness") or "unknown")
    if corr not in _CORRECTNESS:
        corr = "unknown"
    verdict = _norm(d.get("verdict"))
    if verdict not in _VERDICTS:
        # Derive soft fallback from correctness
        if corr == "correct":
            verdict = "correct"
        elif corr == "partial":
            verdict = "partial"
        elif corr == "incorrect":
            verdict = "incorrect"
        else:
            verdict = "uncertain"
    claim = _norm(d.get("claim") or "unverified")
    if claim not in _CLAIMS:
        claim = "unverified"
    resp = _norm(d.get("responsive") or "yes")
    if resp not in _RESP:
        resp = "yes"
    return {
        "intent": intent,
        "correctness": corr,
        "verdict": verdict,
        "claim": claim,
        "responsive": resp,
        "support": (str(d.get("support"))[:240] if d.get("support") else None),
        "reason": str(d.get("reason") or "")[:240],
        "missing": (
            str(d.get("missing"))[:240]
            if d.get("missing") and str(d.get("missing")).lower() not in ("null", "none")
            else None
        ),
        "analysis": str(d.get("analysis") or "")[:400],
        "claims": d.get("claims") if isinstance(d.get("claims"), list) else None,
    }


def build_analyze_messages(
    *,
    learner_text: str,
    tutor_last: str,
    evidence_block: str = "",
) -> list[dict[str, str]]:
    body = (
        f"TUTOR'S LAST MESSAGE:\n{(tutor_last or '')[:700]}\n\n"
        f"LEARNER MESSAGE:\n{(learner_text or '')[:700]}"
    )
    if (evidence_block or "").strip():
        body += f"\n\nSOURCE EVIDENCE (optional, may be empty):\n{evidence_block[:1200]}"
    return [
        {"role": "system", "content": _ANALYZE_SYSTEM},
        {"role": "user", "content": body},
    ]


__all__ = [
    "merged_analyze_enabled",
    "parse_analyze_payload",
    "build_analyze_messages",
    "_ANALYZE_SYSTEM",
    "_INTENTS",
    "_CORRECTNESS",
    "_VERDICTS",
]
