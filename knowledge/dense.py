"""
Dense (embedding) first-stage retrieval — knowledge-only, no tutor/domain imports.

Industry pattern: semantic vectors find paraphrases that pure keyword overlap misses.
This module embeds local chunks once (cached by path+mtime) and ranks by cosine
similarity to the query. Other agents can also pass arbitrary passage lists.

Default model: intfloat/multilingual-e5-small (multilingual, includes Dutch).
Override: KNOWLEDGE_DENSE_MODEL. Disable: KNOWLEDGE_DENSE=0.

Never raises to callers; on missing deps returns empty rankings.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get(
    "KNOWLEDGE_DENSE_MODEL",
    "intfloat/multilingual-e5-small",
).strip()

_model = None
_tokenizer = None
_device = None
_load_error: str | None = None
_lock = threading.Lock()

# In-memory chunk index: list of {id, text, meta, vec}
_index: list[dict[str, Any]] = []
_index_key: str | None = None  # fingerprint of docs root


def _env_device() -> str:
    return (os.environ.get("KNOWLEDGE_DENSE_DEVICE") or "auto").strip().lower()


def _resolve_device():
    """CPU / CUDA with optional free-VRAM guard (same pattern as verify.nli)."""
    import torch

    prefer = _env_device()
    if prefer in ("cpu", "none"):
        return torch.device("cpu")
    if prefer == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("knowledge.dense: cuda requested but unavailable → CPU")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        free, _total = torch.cuda.mem_get_info()
        # Keep headroom for Ollama 27B + rerank/NLI on the same card.
        min_free = int(os.environ.get("KNOWLEDGE_DENSE_MIN_VRAM_MB", "512")) * 1024 * 1024
        if free < min_free:
            logger.warning(
                "knowledge.dense: only %.0f MiB free VRAM → CPU (set KNOWLEDGE_DENSE_DEVICE=cuda to force)",
                free / (1024 * 1024),
            )
            return torch.device("cpu")
    except Exception:
        pass
    return torch.device("cuda")




def enabled() -> bool:
    v = os.environ.get("KNOWLEDGE_DENSE", "1").strip()
    return v not in ("0", "false", "False", "no", "off")


def available() -> bool:
    if _load_error:
        return False
    if not enabled():
        return False
    try:
        import torch  # noqa: F401
        from transformers import AutoModel, AutoTokenizer  # noqa: F401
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
        from transformers import AutoModel, AutoTokenizer

        name = DEFAULT_MODEL
        logger.info("knowledge.dense: loading %s", name)
        _tokenizer = AutoTokenizer.from_pretrained(name)
        _model = AutoModel.from_pretrained(name)
        _device = _resolve_device()
        logger.info("knowledge.dense: device=%s", _device)
        _model.to(_device)
        _model.eval()
        return True
    except Exception as e:
        _load_error = f"{type(e).__name__}: {e}"
        logger.warning("knowledge.dense: backend unavailable (%s)", _load_error)
        return False


def _mean_pool(last_hidden, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def _is_e5(name: str) -> bool:
    return "e5" in (name or "").lower()


def embed_texts(texts: list[str], *, is_query: bool = False) -> list[list[float]] | None:
    """
    Return L2-normalized embedding vectors, or None on failure.
    E5 models expect 'query: ' / 'passage: ' prefixes.
    """
    if not texts:
        return []
    if not _ensure_loaded():
        return None
    try:
        import torch

        prefix = ""
        if _is_e5(DEFAULT_MODEL):
            prefix = "query: " if is_query else "passage: "
        prepared = [(prefix + (t or " ")).strip() or " " for t in texts]
        enc = _tokenizer(
            prepared,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(_device) for k, v in enc.items()}
        with torch.no_grad():
            out = _model(**enc)
            vecs = _mean_pool(out.last_hidden_state, enc["attention_mask"])
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=1)
            return [row.detach().cpu().tolist() for row in vecs]
    except Exception:
        logger.exception("knowledge.dense: embed_texts failed")
        return None


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def _docs_fingerprint(root: Path) -> str:
    parts: list[str] = []
    if not root.is_dir():
        return "empty"
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".md", ".txt", ".markdown", ".pdf"):
            continue
        try:
            st = p.stat()
            parts.append(f"{p.relative_to(root)}:{st.st_mtime_ns}:{st.st_size}")
        except Exception:
            continue
    # Include contextual setting so toggling KNOWLEDGE_CONTEXTUAL rebuilds.
    try:
        from knowledge.contextual import enabled as _ctx_on
        parts.append(f"ctx:{int(bool(_ctx_on()))}")
    except Exception:
        parts.append("ctx:0")
    h = hashlib.sha1("|".join(parts).encode("utf-8", errors="replace")).hexdigest()[:16]
    return h


def rebuild_index_from_local() -> int:
    """
    Build / refresh the in-memory dense index from knowledge local docs.
    Returns number of indexed chunks. 0 if dense unavailable or no docs.
    """
    global _index, _index_key
    if not _ensure_loaded():
        return 0
    try:
        from knowledge.local_docs import docs_root, load_all
        from knowledge.chunking import split_into_chunks
    except Exception:
        logger.exception("knowledge.dense: cannot import local_docs/chunking")
        return 0

    root = docs_root()
    key = _docs_fingerprint(root)
    with _lock:
        if _index and _index_key == key:
            return len(_index)

        docs = load_all()
        rows: list[dict[str, Any]] = []
        texts: list[str] = []
        metas: list[dict[str, Any]] = []
        try:
            from knowledge.contextual import enrich_chunks, enabled as _ctx_on, index_text_of
        except Exception:
            _ctx_on = lambda: False  # noqa: E731
            enrich_chunks = None
            index_text_of = lambda ch: (ch.get("text") or "").strip()  # noqa: E731

        for doc in docs:
            chunks = split_into_chunks(doc.get("text") or "")
            doc_id = doc.get("id") or doc.get("source") or "doc"
            if enrich_chunks is not None and _ctx_on():
                try:
                    chunks = enrich_chunks(
                        doc.get("text") or "",
                        chunks,
                        doc_id=str(doc_id),
                        allow_llm=True,
                    )
                except Exception:
                    logger.exception("knowledge.dense: contextual enrich skipped")
            for ch in chunks:
                ctext = (ch.get("text") or "").strip()
                if len(ctext) < 40:
                    continue
                # Embed enriched index_text when contextual retrieval is on;
                # store original text for citations / UI.
                embed_text = index_text_of(ch) if _ctx_on() else ctext
                # Same formula as local_docs.search_local → RRF can fuse
                idx = int(ch.get("index", 0))
                cid = f"{doc_id}:{idx}"
                metas.append({
                    "id": cid,
                    "source": doc.get("source"),
                    "title": doc.get("title"),
                    "text": ctext,
                    "index_text": embed_text,
                    "heading": ch.get("heading"),
                    "parent_id": ch.get("parent_id"),
                    "parent_text": ch.get("parent_text"),
                    "path": doc.get("id"),
                    "kind": "local",
                    "url": None,
                })
                texts.append(embed_text)

        if not texts:
            _index = []
            _index_key = key
            return 0

        # Batch embed
        batch = 16
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), batch):
            part = texts[start : start + batch]
            vecs = embed_texts(part, is_query=False)
            if vecs is None:
                _index = []
                _index_key = None
                return 0
            all_vecs.extend(vecs)

        rows = []
        for meta, vec in zip(metas, all_vecs):
            item = dict(meta)
            item["vec"] = vec
            rows.append(item)
        _index = rows
        _index_key = key
        logger.info("knowledge.dense: indexed %d chunks (fp=%s)", len(rows), key)
        return len(rows)


def _normalize_focus(focus_tokens: list[str] | None) -> list[str]:
    """Compact alphanumeric focus tokens (same idea as local_docs)."""
    import re
    focus: list[str] = []
    for b in focus_tokens or []:
        t = re.sub(r"[^a-z0-9]+", "", str(b).lower())
        if len(t) >= 3 and t not in focus:
            focus.append(t)
    return focus


def _row_has_focus(row: dict[str, Any], focus: list[str]) -> bool:
    if not focus:
        return True
    import re
    blob = f"{row.get('heading') or ''}\n{row.get('text') or ''}".lower()
    compact = re.sub(r"[^a-z0-9]+", "", blob)
    for b in focus:
        if b in blob or b in compact:
            return True
    return False


def search_index(
    query: str,
    *,
    top_k: int = 16,
    snippet_chars: int = 800,
    focus_tokens: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Dense search over the local chunk index.
    Returns snippet-shaped dicts with dense_score set (no vec in output).

    ``focus_tokens`` (optional): demote chunks that never mention the active
    focus/mode so a semantically similar *other* regime cannot outrank the
    focused section after RRF. Generic substring match — no domain lists.
    """
    q = (query or "").strip()
    if not q:
        return []
    n = rebuild_index_from_local()
    if n <= 0:
        return []
    qv_list = embed_texts([q], is_query=True)
    if not qv_list:
        return []
    qv = qv_list[0]
    focus = _normalize_focus(focus_tokens)

    scored: list[tuple[float, dict[str, Any], bool]] = []
    with _lock:
        for row in _index:
            sc = cosine(qv, row.get("vec") or [])
            has_focus = _row_has_focus(row, focus) if focus else True
            # Soft demotion (not hard drop): keep recall if focus token is rare
            if focus and not has_focus:
                sc = sc * 0.55 - 0.05
            scored.append((sc, row, has_focus))
    scored.sort(key=lambda x: -x[0])

    out: list[dict[str, Any]] = []
    for sc, row, has_focus in scored[: max(1, int(top_k))]:
        text = row.get("text") or ""
        if snippet_chars and len(text) > snippet_chars:
            # Prefer a window; dense already ranked the whole chunk
            text = text[: snippet_chars - 1] + "…"
        hit = {
            "source": row.get("source"),
            "title": row.get("title"),
            "text": text,
            "url": row.get("url"),
            "kind": row.get("kind") or "local",
            "score": round(float(sc), 4),
            "dense_score": round(float(sc), 4),
            "heading": row.get("heading"),
            "path": row.get("path"),
            "chunk_id": row.get("id"),
            "parent_id": row.get("parent_id"),
            "parent_text": row.get("parent_text"),
            "focus_hit": bool(focus and has_focus),
        }
        try:
            from knowledge.chunking import apply_parent_expand
            hit = apply_parent_expand(hit)
        except Exception:
            pass
        out.append(hit)
    return out


def rank_passages(
    query: str,
    passages: list[str],
    *,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    """
    Rank arbitrary passages by dense similarity to query.
    Returns list of (original_index, score) sorted by score desc.
    Generic helper for any agent — no local docs required.
    """
    q = (query or "").strip()
    texts = [str(p or "") for p in passages]
    if not q or not texts:
        return []
    qv_list = embed_texts([q], is_query=True)
    pv = embed_texts(texts, is_query=False)
    if not qv_list or not pv:
        return []
    qv = qv_list[0]
    ranked = [(i, cosine(qv, v)) for i, v in enumerate(pv)]
    ranked.sort(key=lambda x: -x[1])
    if top_k is not None:
        ranked = ranked[: max(1, int(top_k))]
    return ranked


def reset_index() -> None:
    """Test helper: drop cached index (model stays loaded)."""
    global _index, _index_key
    with _lock:
        _index = []
        _index_key = None


__all__ = [
    "enabled",
    "available",
    "embed_texts",
    "cosine",
    "rebuild_index_from_local",
    "search_index",
    "rank_passages",
    "reset_index",
]
