"""
Neutral-fallback groundedness check (generic, optional).

Second-stage groundedness check when first-stage NLI is inconclusive.

Industry pattern (VeriScore, SummaC, ConRAG, FEVER evidence-sets, MiniCheck):
score claim against a *bag* of premises, not a single max-pooled sentence.

Escalate to LLM/MiniCheck when:
  - label is neutral, or
  - multi-premise *conflict* (support + contra signals), or
  - high contradiction on a poorly CE-ranked / low-CE premise
    (classic distractor: "stuurt de lader" vs "stuurt de pack niet")

Never override a clear top-ranked high-entailment.

Backends (VERIFY_NLI_NEUTRAL_FALLBACK):
  off       — disabled (default off for production safety in unit tests)
  llm       — local Ollama chat (same stack as contextual enrichment)
  minicheck — lytang/MiniCheck-DeBERTa-v3-Large via transformers (optional)
  auto      — try minicheck, else llm

Env:
  VERIFY_NLI_NEUTRAL_FALLBACK=off|llm|minicheck|auto   (default: off in tests;
      set to ``llm`` or ``auto`` for gold eval / live)
  VERIFY_NLI_FALLBACK_MODEL   — Ollama model name (default: same as contextual
      / TUTOR_MODEL / qwen3.8:27b)
  OLLAMA_HOST
  VERIFY_NLI_DEVICE           — for MiniCheck (cpu|cuda)
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

_MC_PIPE = None
_MC_FAILED = False


def fallback_mode() -> str:
    v = (os.environ.get("VERIFY_NLI_NEUTRAL_FALLBACK") or "off").strip().lower()
    if v in ("0", "false", "no", "none"):
        return "off"
    if v in ("llm", "minicheck", "auto", "off"):
        return v
    return "off"


def enabled() -> bool:
    return fallback_mode() != "off"


def _ollama_host() -> str:
    return (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")


def _ollama_model() -> str:
    return (
        os.environ.get("VERIFY_NLI_FALLBACK_MODEL")
        or os.environ.get("TUTOR_MODEL")
        or os.environ.get("OLLAMA_MODEL")
        or "qwen3.8:27b"
    ).strip()


_PROMPT = """You are a strict grounding checker. Decide if the CLAIM is supported by the EVIDENCE text only.

Rules:
- Use only the evidence. Do not use outside knowledge.
- Answer with exactly one word on the first line: SUPPORT or REFUTE or NEUTRAL
- SUPPORT = evidence clearly states or entails the claim (including numbers/negation if present).
- REFUTE = evidence clearly contradicts the claim.
- NEUTRAL = evidence is related but does not decide the claim, or is insufficient.
- Cross-language is allowed (e.g. Dutch claim, English evidence) if the facts match.

EVIDENCE:
{evidence}

CLAIM:
{claim}

Decision:"""



def _parse_decision(text: str) -> str:
    """Map free-text model output → support|refute|neutral."""
    raw = (text or "").strip()
    if not raw:
        return "neutral"
    first = raw.splitlines()[0].strip().upper()
    for token, label in (("SUPPORT", "support"), ("REFUTE", "refute"), ("NEUTRAL", "neutral")):
        if token in first or first.startswith(token[:4]):
            return label
    low = raw.lower()
    if "support" in low and "refute" not in low:
        return "support"
    if "refute" in low or "contradict" in low:
        return "refute"
    return "neutral"


def _llm_decide(claim: str, evidence: str) -> tuple[str, float, str]:
    """Return (support|refute|neutral, confidence, raw_snippet)."""
    from llm_client import chat

    prompt = _PROMPT.format(
        evidence=(evidence or "")[:3500],
        claim=(claim or "").strip()[:800],
    )
    res = chat(
        [
            {"role": "system", "content": "You only answer SUPPORT, REFUTE, or NEUTRAL."},
            {"role": "user", "content": prompt},
        ],
        model=_ollama_model(),
        think=False,
        num_predict=48,
        temperature=0.0,
        timeout=90,
    )
    text = (res.get("content") or "").strip()
    if not text:
        return "neutral", 0.0, ""
    label = _parse_decision(text)
    conf = 0.7 if label != "neutral" else 0.5
    return label, conf, text[:200]



def decide(claim: str, evidence: str) -> dict[str, Any]:
    """
    Run configured fallback. Returns:
      {decision: support|refute|neutral, confidence, backend, detail}
    """
    mode = fallback_mode()
    if mode == "off":
        return {"decision": "neutral", "confidence": 0.0, "backend": "off", "detail": ""}

    claim = (claim or "").strip()
    evidence = (evidence or "").strip()
    if not claim or not evidence:
        return {"decision": "neutral", "confidence": 0.0, "backend": mode, "detail": "empty"}

    order: list[str]
    if mode == "llm":
        order = ["llm"]
    elif mode == "minicheck":
        order = ["minicheck"]
    else:  # auto
        order = ["minicheck", "llm"]

    last = {"decision": "neutral", "confidence": 0.0, "backend": mode, "detail": ""}
    for name in order:
        if name == "minicheck":
            d, conf, detail = _minicheck_decide(claim, evidence)
        else:
            d, conf, detail = _llm_decide(claim, evidence)
        last = {"decision": d, "confidence": conf, "backend": name, "detail": detail}
        if d != "neutral":
            return last
    return last


def apply_to_nli_result(claim: str, nli: dict[str, Any]) -> dict[str, Any]:
    """
    Possibly re-label via multi-premise evidence bag + LLM/MiniCheck.

    Triggers (generic, no domain rules):
      1. NLI label == neutral
      2. conflict flag (support + contra among premises)
      3. contradiction where best premise is not CE-rank 0, or CE score << 0
         (distractor premise ranked above the true supporting sentence)

    Clear top-ranked entailment is left alone.
    """
    if not enabled() or not isinstance(nli, dict):
        return nli

    label = (nli.get("label") or "neutral").lower()
    scores = nli.get("scores") if isinstance(nli.get("scores"), dict) else {}
    e = float(scores.get("entailment") or 0.0)
    c = float(scores.get("contradiction") or 0.0)
    conflict = bool(nli.get("conflict"))

    ce_rank = nli.get("best_ce_rank")
    try:
        ce_rank_i = int(ce_rank) if ce_rank is not None else None
    except (TypeError, ValueError):
        ce_rank_i = None
    try:
        ce_sc = float(nli.get("best_ce_score")) if nli.get("best_ce_score") is not None else None
    except (TypeError, ValueError):
        ce_sc = None

    high_c = float(os.environ.get("TUTOR_NLI_HIGH_CONTRA", "0.75"))

    # Strong contra elsewhere in the bag (even if support-first picked entailment)
    max_c_other = 0.0
    for row in (nli.get("per_premise") or []):
        if not isinstance(row, dict):
            continue
        sc = row.get("scores") if isinstance(row.get("scores"), dict) else {}
        max_c_other = max(max_c_other, float(sc.get("contradiction") or 0.0))
    bag_has_high_contra = max_c_other >= high_c or (conflict and c >= 0.5)

    # Clear top-ranked support *without* a high-contra competitor: trust NLI
    if (
        label == "entailment"
        and e >= 0.5
        and (ce_rank_i is None or ce_rank_i == 0)
        and not bag_has_high_contra
    ):
        return nli
    # Distractor contradiction: high C but not the CE top hit
    distractor_contra = (
        label == "contradiction"
        and c >= 0.5
        and (
            (ce_rank_i is not None and ce_rank_i > 0)
            or (ce_sc is not None and ce_sc < 0.0)
        )
    )
    soft_or_conflict = conflict or label == "neutral" or distractor_contra

    if not soft_or_conflict:
        return nli

    # Evidence bag: best + all per_premise texts (VeriScore / multi-evidence style)
    parts: list[str] = []
    bp = nli.get("best_premise") or ""
    if bp:
        parts.append(str(bp))
    for row in (nli.get("per_premise") or [])[:8]:
        if isinstance(row, dict):
            tx = (row.get("premise") or "").strip()
            if tx and tx not in parts:
                parts.append(tx)
    evidence = "\n".join(parts)[:4500]
    if len(evidence) < 20:
        return nli

    fb = decide(claim, evidence)
    out = dict(nli)
    out["neutral_fallback"] = fb
    out["fallback_trigger"] = (
        "neutral" if label == "neutral"
        else ("conflict" if conflict else "distractor_contra")
    )
    dec = fb.get("decision")
    if dec == "support":
        out["label"] = "entailment"
        sc = dict(out.get("scores") or {})
        sc["entailment"] = max(float(sc.get("entailment") or 0), float(fb.get("confidence") or 0.7))
        sc["contradiction"] = min(float(sc.get("contradiction") or 0), 0.25)
        sc["neutral"] = min(float(sc.get("neutral") or 1), 0.2)
        out["scores"] = sc
        out["fallback_applied"] = "support"
    elif dec == "refute":
        out["label"] = "contradiction"
        sc = dict(out.get("scores") or {})
        sc["contradiction"] = max(float(sc.get("contradiction") or 0), float(fb.get("confidence") or 0.7))
        sc["entailment"] = min(float(sc.get("entailment") or 0), 0.25)
        sc["neutral"] = min(float(sc.get("neutral") or 1), 0.2)
        out["scores"] = sc
        out["fallback_applied"] = "refute"
    else:
        # LLM abstains: if we only escalated a distractor_contra, soften to neutral
        # so eval can abstain rather than hard-false on a bad premise.
        if distractor_contra and not conflict:
            out["label"] = "neutral"
            sc = dict(out.get("scores") or {})
            sc["neutral"] = max(float(sc.get("neutral") or 0), 0.6)
            out["scores"] = sc
            out["fallback_applied"] = "soften_distractor"
        else:
            out["fallback_applied"] = "none"
    return out


