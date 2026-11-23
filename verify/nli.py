"""
Multilingual NLI backend (entailment / neutral / contradiction).

Default model: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
  - XNLI + MNLI; strong Dutch (and ~100 languages)
  - ~279M params; runs on CPU; optional CUDA

No tutor imports. Lazy-loads weights on first call.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get(
    "VERIFY_NLI_MODEL",
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
).strip()

# Softmax thresholds (calibrate later on your domain; conservative defaults).
ENTAIL_THRESHOLD = float(os.environ.get("VERIFY_NLI_ENTAIL_T", "0.45"))
CONTRA_THRESHOLD = float(os.environ.get("VERIFY_NLI_CONTRA_T", "0.45"))

_LABELS = ("entailment", "neutral", "contradiction")

_model = None
_tokenizer = None
_device = None
_id2label: dict[int, str] = {}
_load_error: str | None = None


def available() -> bool:
    """True if transformers+torch import and model load succeeded (or can be tried)."""
    if _load_error:
        return False
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: F401
        return True
    except Exception:
        return False


def _ensure_loaded() -> bool:
    global _model, _tokenizer, _device, _id2label, _load_error
    if _model is not None:
        return True
    if _load_error:
        return False
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = DEFAULT_MODEL
        logger.info("verify.nli: loading %s", name)
        _tokenizer = AutoTokenizer.from_pretrained(name)
        _model = AutoModelForSequenceClassification.from_pretrained(name)
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model.to(_device)
        _model.eval()
        # Prefer model config labels when present
        cfg = getattr(_model, "config", None)
        raw = getattr(cfg, "id2label", None) or {}
        if raw:
            _id2label = {int(k): str(v).lower() for k, v in raw.items()}
        else:
            _id2label = {i: lab for i, lab in enumerate(_LABELS)}
        return True
    except Exception as e:
        _load_error = f"{type(e).__name__}: {e}"
        logger.warning("verify.nli: backend unavailable (%s)", _load_error)
        return False


def score_pair(premise: str, hypothesis: str) -> dict[str, float]:
    """
    Score one (premise, hypothesis) pair.

    Returns dict with keys entailment / neutral / contradiction (probabilities).
    Empty dict if backend unavailable or inputs empty.
    """
    premise = (premise or "").strip()
    hypothesis = (hypothesis or "").strip()
    if not premise or not hypothesis:
        return {}
    if not _ensure_loaded():
        return {}
    try:
        import torch

        assert _tokenizer is not None and _model is not None
        inputs = _tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(_device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = _model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()
        out: dict[str, float] = {lab: 0.0 for lab in _LABELS}
        for i, p in enumerate(probs):
            lab = _id2label.get(i, _LABELS[i] if i < len(_LABELS) else f"label_{i}")
            # Normalize common variants
            lab = lab.lower().replace("label_", "")
            if "entail" in lab:
                out["entailment"] = float(p)
            elif "contradict" in lab:
                out["contradiction"] = float(p)
            elif "neutral" in lab:
                out["neutral"] = float(p)
        return out
    except Exception:
        logger.exception("verify.nli: score_pair failed")
        return {}


def label_from_scores(
    scores: dict[str, float],
    *,
    entail_t: float | None = None,
    contra_t: float | None = None,
) -> str:
    """Map probability dict → entailment | contradiction | neutral."""
    if not scores:
        return "neutral"
    et = ENTAIL_THRESHOLD if entail_t is None else entail_t
    ct = CONTRA_THRESHOLD if contra_t is None else contra_t
    e = float(scores.get("entailment") or 0)
    c = float(scores.get("contradiction") or 0)
    if c >= ct and c >= e:
        return "contradiction"
    if e >= et and e > c:
        return "entailment"
    return "neutral"


def score_claim_against_evidence(
    claim: str,
    evidence: list[str],
    *,
    max_premises: int = 6,
) -> dict[str, Any]:
    """
    Best-of over evidence snippets for one claim (hypothesis).

    Returns:
      {
        "label": "entailment"|"contradiction"|"neutral",
        "scores": {entailment, neutral, contradiction},  # max across snippets
        "best_premise": str | None,
        "per_premise": [{"premise": ..., "scores": ..., "label": ...}, ...],
        "backend": model id or "unavailable",
      }
    """
    claim = (claim or "").strip()
    texts = [str(t).strip() for t in (evidence or []) if str(t).strip()]
    texts = texts[: max(1, max_premises)]
    empty = {
        "label": "neutral",
        "scores": {lab: 0.0 for lab in _LABELS},
        "best_premise": None,
        "per_premise": [],
        "backend": DEFAULT_MODEL if available() else "unavailable",
    }
    if not claim or not texts:
        return empty
    if not _ensure_loaded():
        empty["backend"] = f"unavailable:{_load_error or 'no-deps'}"
        return empty

    per: list[dict[str, Any]] = []
    best_premise = None
    best_scores: dict[str, float] = {lab: 0.0 for lab in _LABELS}
    best_label = "neutral"
    best_strength = -1.0
    # Track opposing decisive hits across different premises (conflict → neutral)
    saw_entail = False
    saw_contra = False

    for prem in texts:
        sc = score_pair(prem, claim)
        if not sc:
            continue
        lab = label_from_scores(sc)
        per.append({"premise": prem[:400], "scores": sc, "label": lab})
        if lab == "entailment":
            saw_entail = True
        elif lab == "contradiction":
            saw_contra = True
        # Rank by single-premise decisiveness — never max-pool class scores across
        # premises (that invents "both high e and c" from different snippets).
        strength = max(float(sc.get("contradiction") or 0), float(sc.get("entailment") or 0))
        if lab != "neutral":
            strength += 0.5
        if strength > best_strength:
            best_strength = strength
            best_premise = prem
            best_scores = dict(sc)
            best_label = lab

    # Conflicting decisive premises (one entails, another contradicts) → neutral
    if saw_entail and saw_contra:
        best_label = "neutral"
        # Keep scores of the strongest single premise for diagnostics
        best_scores = best_scores or {lab: 0.0 for lab in _LABELS}

    return {
        "label": best_label if per else "neutral",
        "scores": best_scores if per else {lab: 0.0 for lab in _LABELS},
        "best_premise": (best_premise[:400] if best_premise else None),
        "per_premise": per,
        "backend": DEFAULT_MODEL,
        "conflict": bool(saw_entail and saw_contra),
    }
