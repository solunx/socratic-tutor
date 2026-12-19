"""
Cross-encoder passage reranker (industry stage-2 retrieval).

Pattern used in production RAG:
  1. Cheap first-stage retrieve (keywords / BM25) → many candidates
  2. Cross-encoder scores (query, passage) pairs → top-k

This module is knowledge-only: no tutor imports, no domain word lists.
Other agents can call ``rerank_snippets`` on any list of {text, ...} dicts.

Default model: BAAI/bge-reranker-v2-m3 (multilingual, includes Dutch).
Override: KNOWLEDGE_RERANK_MODEL. Disable: KNOWLEDGE_RERANK=0 or TUTOR_RERANK=0.

Device / VRAM (shared GPU with Ollama)
--------------------------------------
* ``KNOWLEDGE_RERANK_DEVICE`` = ``auto`` | ``cpu`` | ``cuda`` (default ``auto``)
  - ``auto``: CUDA only if free VRAM ≥ ~1.5 GiB; otherwise CPU
  - On a 24 GB card with Qwen 27B resident, this typically selects CPU
* CUDA loads use FP16 to cut footprint ~2×
* Scoring is micro-batched (``KNOWLEDGE_RERANK_BATCH``, default 8)
* CUDA OOM → one automatic CPU fallback; no stack-trace spam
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

# Prefer CPU when the big LLM already owns the card (sim / single-GPU setups).
_MIN_FREE_VRAM_BYTES = int(
    float(os.environ.get("KNOWLEDGE_RERANK_MIN_FREE_GB", "1.5")) * (1024**3)
)

_model = None
_tokenizer = None
_device = None
_load_error: str | None = None
_oom_fallen_back = False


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


def _env_device() -> str:
    return (
        os.environ.get("KNOWLEDGE_RERANK_DEVICE")
        or os.environ.get("TUTOR_RERANK_DEVICE")
        or "auto"
    ).strip().lower()


def _batch_size() -> int:
    raw = os.environ.get("KNOWLEDGE_RERANK_BATCH", "8")
    try:
        return max(1, min(64, int(raw)))
    except (TypeError, ValueError):
        return 8


def _resolve_device():
    """Pick torch device from env + free VRAM (auto)."""
    import torch

    prefer = _env_device()
    if prefer in ("cpu", "none"):
        return torch.device("cpu")
    if prefer == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("knowledge.rerank: cuda requested but unavailable → CPU")
        return torch.device("cpu")
    # auto
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        free, _total = torch.cuda.mem_get_info()
        if free < _MIN_FREE_VRAM_BYTES:
            logger.info(
                "knowledge.rerank: free VRAM %.0f MiB < %.1f GiB → CPU",
                free / (1024**2),
                _MIN_FREE_VRAM_BYTES / (1024**3),
            )
            return torch.device("cpu")
    except Exception:
        # Older torch / non-NVIDIA: try cuda anyway
        pass
    return torch.device("cuda")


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
        _device = _resolve_device()
        logger.info("knowledge.rerank: loading %s on %s", name, _device)
        _tokenizer = AutoTokenizer.from_pretrained(name)
        # dtype: FP16 on CUDA saves ~half VRAM; CPU stays float32 for compatibility
        if _device.type == "cuda":
            _model = AutoModelForSequenceClassification.from_pretrained(
                name, torch_dtype=torch.float16
            )
        else:
            _model = AutoModelForSequenceClassification.from_pretrained(name)
        _model.to(_device)
        _model.eval()
        return True
    except Exception as e:
        _load_error = f"{type(e).__name__}: {e}"
        logger.warning("knowledge.rerank: backend unavailable (%s)", _load_error)
        return False


def _move_to_cpu() -> None:
    """After CUDA OOM: keep serving on CPU for the rest of the process."""
    global _device, _oom_fallen_back
    import torch

    if _model is None:
        return
    if _device is not None and _device.type == "cpu":
        return
    try:
        _model.to("cpu")
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _device = torch.device("cpu")
        _oom_fallen_back = True
        logger.warning(
            "knowledge.rerank: CUDA OOM → fell back to CPU for this process"
        )
    except Exception as e:
        logger.warning("knowledge.rerank: CPU fallback failed (%s)", e)


def _score_batch(query: str, batch_texts: list[str]) -> list[float]:
    import torch

    assert _tokenizer is not None and _model is not None and _device is not None
    pairs = [(query, t if t else " ") for t in batch_texts]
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
        if logits.dim() == 2 and logits.size(-1) == 1:
            scores = logits.squeeze(-1)
        elif logits.dim() == 2 and logits.size(-1) == 2:
            scores = logits[:, 1]
        else:
            scores = logits.squeeze(-1)
        return [float(x) for x in scores.detach().cpu().tolist()]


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

    out: list[float] = []
    bs = _batch_size()
    i = 0
    while i < len(texts):
        chunk = texts[i : i + bs]
        try:
            out.extend(_score_batch(q, chunk))
            i += len(chunk)
        except Exception as e:
            is_oom = "out of memory" in str(e).lower() or e.__class__.__name__ in (
                "OutOfMemoryError",
                "CUDAOutOfMemoryError",
            )
            if is_oom and _device is not None and _device.type == "cuda":
                _move_to_cpu()
                try:
                    out.extend(_score_batch(q, chunk))
                    i += len(chunk)
                    continue
                except Exception:
                    logger.warning(
                        "knowledge.rerank: score failed after CPU fallback (%s)",
                        type(e).__name__,
                    )
                    out.extend([0.0] * len(chunk))
                    i += len(chunk)
                    continue
            logger.warning(
                "knowledge.rerank: score_pairs failed (%s: %s)",
                type(e).__name__,
                e,
            )
            # fill remainder with zeros so length matches
            out.extend([0.0] * (len(texts) - len(out)))
            break
    if len(out) < len(texts):
        out.extend([0.0] * (len(texts) - len(out)))
    return out[: len(texts)]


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
