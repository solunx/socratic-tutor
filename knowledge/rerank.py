"""
Cross-encoder passage reranker (industry stage-2 retrieval).

Pattern used in production RAG:
  1. Cheap first-stage retrieve (keywords / BM25) → many candidates
  2. Cross-encoder scores (query, passage) pairs → top-k

This module is knowledge-only: no tutor imports, no domain word lists.
Other agents can call ``rerank_snippets`` on any list of {text, ...} dicts.

Default model: BAAI/bge-reranker-v2-m3 (multilingual, includes Dutch).
Override: KNOWLEDGE_RERANK_MODEL. Disable: KNOWLEDGE_RERANK=0 or TUTOR_RERANK=0.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get(
    "KNOWLEDGE_RERANK_MODEL",
    "BAAI/bge-reranker-v2-m3",
).strip()

_model = None
_tokenizer = None
_device = None
_load_error: str | None = None


def enabled() -> bool:
    """False when explicitly disabled via env."""
    v = os.environ.get("KNOWLEDGE_RERANK", os.environ.get("TUTOR_RERANK", "1")).strip()
    return v not in ("0", "false", "False", "no", "off")


def available() -> bool:
    if _load_error:
        return False
    if not enabled():
        return False
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: F401
        return True
    except Exception:
        return False


def _ensure_loaded() -> bool:
    global _model, _tokenizer, _device, _load_error
    if _model is not None:
        return True
    if _load_error:
        return False
    if not enabled():
        _load_error = "disabled by env"
        return False
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = DEFAULT_MODEL
        logger.info("knowledge.rerank: loading %s", name)
        _tokenizer = AutoTokenizer.from_pretrained(name)
        _model = AutoModelForSequenceClassification.from_pretrained(name)
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model.to(_device)
        _model.eval()
        return True
    except Exception as e:
        _load_error = f"{type(e).__name__}: {e}"
        logger.warning("knowledge.rerank: backend unavailable (%s)", _load_error)
        return False


def score_pairs(query: str, passages: list[str]) -> list[float]:
    """
    Relevance scores for (query, passage_i). Higher = more relevant.
    Returns zeros on failure (caller keeps original order).
    """
    q = (query or "").strip()
    texts = [(p or "").strip() for p in passages]
    if not q or not texts:
        return [0.0] * len(texts)
    if not _ensure_loaded():
        return [0.0] * len(texts)
    try:
        import torch

        pairs = [(q, t if t else " ") for t in texts]
        enc = _tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(_device) for k, v in enc.items()}
        with torch.no_grad():
            logits = _model(**enc).logits
            # bge-reranker / most CE models: single logit or [batch, 1]
            if logits.dim() == 2 and logits.size(-1) == 1:
                scores = logits.squeeze(-1)
            elif logits.dim() == 2 and logits.size(-1) == 2:
                # some models: [not_relevant, relevant]
                scores = logits[:, 1]
            else:
                scores = logits.squeeze(-1)
            return [float(x) for x in scores.detach().cpu().tolist()]
    except Exception:
        logger.exception("knowledge.rerank: score_pairs failed")
        return [0.0] * len(texts)


def rerank_snippets(
    query: str,
    snippets: list[dict[str, Any]],
    *,
    top_k: int = 3,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    """
    Reorder snippet dicts by cross-encoder relevance to ``query``.

    - Preserves all keys; sets ``score`` to the rerank score when available.
    - If backend missing/disabled/empty input: return first ``top_k`` unchanged.
    - Never raises.
    """
    if not snippets:
        return []
    k = max(1, int(top_k))
    if not enabled() or not available() or not (query or "").strip():
        return list(snippets[:k])

    texts = [str(s.get(text_key) or "") for s in snippets]
    try:
        scores = score_pairs(query, texts)
    except Exception:
        return list(snippets[:k])

    if not scores or all(abs(x) < 1e-12 for x in scores):
        # Load failed or model returned nothing useful
        return list(snippets[:k])

    ranked: list[tuple[float, dict[str, Any]]] = []
    for s, sc in zip(snippets, scores):
        item = dict(s)
        item["score"] = round(float(sc), 4)
        item["rerank_score"] = round(float(sc), 4)
        ranked.append((float(sc), item))
    ranked.sort(key=lambda x: -x[0])
    return [it for _, it in ranked[:k]]


__all__ = [
    "enabled",
    "available",
    "score_pairs",
    "rerank_snippets",
    "DEFAULT_MODEL",
]
