"""
Hybrid retrieval fusion — knowledge-only, no tutor/domain imports.

Combines ranked lists from different first-stage methods (sparse lexical,
dense embeddings, multi-query variants) via Reciprocal Rank Fusion (RRF).

Public helpers other agents can use::

    from knowledge.hybrid import rrf_fuse, hybrid_search, multi_query_search

    # Fuse any ranked snippet lists (same pack item shape):
    merged = rrf_fuse([sparse_hits, dense_hits], top_k=8)

    # Local hybrid (sparse + dense) behind one call:
    hits = hybrid_search("claim text", limit=16)

    # Multi-query: several phrasings of the same information need → one list
    hits = multi_query_search(["claim A", "paraphrase of A"], limit=16)

Env:
  KNOWLEDGE_HYBRID=0     — hybrid_search falls back to sparse only
  KNOWLEDGE_DENSE=0      — no dense stage
  KNOWLEDGE_RRF_K=60     — RRF constant (default 60, industry standard)
"""
from __future__ import annotations

import logging
import os
from collections import defaultdict
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)


def enabled() -> bool:
    v = os.environ.get("KNOWLEDGE_HYBRID", "1").strip()
    return v not in ("0", "false", "False", "no", "off")


def _rrf_k() -> int:
    try:
        return max(1, int(os.environ.get("KNOWLEDGE_RRF_K", "60")))
    except Exception:
        return 60


def _item_key(item: dict[str, Any]) -> str:
    """
    Stable identity for RRF fusion across sparse + dense (and multi-query).

    Prefer ``chunk_id`` (same formula in sparse + dense) so query-centered
    excerpts still fuse with full-chunk dense hits. Fall back to normalized
    text + source when no id is present.
    """
    cid = item.get("chunk_id")
    if cid is not None and str(cid).strip():
        return str(cid).strip()
    src = str(item.get("source") or "")
    txt = re_sub_ws(str(item.get("text") or "")[:200])
    if txt:
        return f"{src}|{txt}"
    head = str(item.get("heading") or "")
    path = str(item.get("path") or "")
    return f"{src}|{path}|{head}"


def re_sub_ws(s: str) -> str:
    return " ".join(s.split())


def rrf_fuse(
    ranked_lists: Sequence[Sequence[dict[str, Any]]],
    *,
    top_k: int = 10,
    k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Reciprocal Rank Fusion over multiple ranked snippet lists.

    score(d) = Σ 1 / (k + rank_i(d))   for each list i that contains d.
    Preserves fields from the first occurrence; attaches ``rrf_score``.
    Never raises; empty input → [].
    """
    if not ranked_lists:
        return []
    kk = int(k) if k is not None else _rrf_k()
    scores: dict[str, float] = defaultdict(float)
    best: dict[str, dict[str, Any]] = {}
    for lst in ranked_lists:
        if not lst:
            continue
        for rank, item in enumerate(lst):
            if not isinstance(item, dict):
                continue
            key = _item_key(item)
            scores[key] += 1.0 / (kk + rank + 1)
            if key not in best:
                best[key] = dict(item)
            else:
                # Merge useful annotations from either side (dense ids, scores)
                for fld in (
                    "dense_score",
                    "rerank_score",
                    "focus_hit",
                    "chunk_id",
                    "path",
                    "score",
                ):
                    if item.get(fld) is not None and best[key].get(fld) is None:
                        best[key][fld] = item[fld]
    if not scores:
        return []
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    out: list[dict[str, Any]] = []
    for key, sc in ordered[: max(1, int(top_k))]:
        item = dict(best[key])
        item["rrf_score"] = round(float(sc), 6)
        # Prefer rrf as the primary score when present (stage-1 fused)
        if item.get("score") is None:
            item["score"] = item["rrf_score"]
        out.append(item)
    return out


def hybrid_search(
    query: str,
    *,
    limit: int = 16,
    snippet_chars: int = 800,
    path_boosts: list[str] | None = None,
    focus_tokens: list[str] | None = None,
    sparse_pool: int | None = None,
    dense_pool: int | None = None,
) -> list[dict[str, Any]]:
    """
    Sparse (keyword) + dense (embedding) over local docs, fused with RRF.

    Falls back to sparse-only when hybrid/dense disabled or unavailable.
    Returns up to ``limit`` snippet dicts (same shape as local_docs.search_local).
    """
    q = (query or "").strip()
    if not q:
        return []

    pool_s = int(sparse_pool) if sparse_pool is not None else max(limit * 3, 24)
    pool_d = int(dense_pool) if dense_pool is not None else max(limit * 3, 24)

    sparse: list[dict[str, Any]] = []
    try:
        from knowledge import local_docs
        sparse = local_docs.search_local(
            q,
            limit=pool_s,
            snippet_chars=snippet_chars,
            path_boosts=path_boosts,
            focus_tokens=focus_tokens,
        )
    except Exception:
        logger.exception("hybrid: sparse search failed")

    use_dense = enabled()
    dense: list[dict[str, Any]] = []
    if use_dense:
        try:
            from knowledge import dense as D
            if D.enabled() and D.available():
                dense = D.search_index(
                    q,
                    top_k=pool_d,
                    snippet_chars=snippet_chars,
                    focus_tokens=focus_tokens,
                )
        except Exception:
            logger.exception("hybrid: dense search failed")

    if dense and sparse:
        return rrf_fuse([sparse, dense], top_k=limit)
    if sparse:
        return list(sparse[: max(1, limit)])
    if dense:
        return list(dense[: max(1, limit)])
    return []


def expand_claim_queries(
    claim: str,
    *,
    focus_tokens: list[str] | None = None,
    focus_label: str | None = None,
) -> list[str]:
    """
    Generic multi-query variants for claim verification (no domain lexicon).

    Returns 1–3 phrasings:
      1. original claim
      2. focus label / tokens prefixed (pulls the active regime section)
      3. claim head before a restrictive "only if / alleen als / only when"
         clause (subject without the contested condition)

    Callers pass these into ``multi_query_search``. Empty claim → [].
    """
    q = (claim or "").strip()
    if not q:
        return []
    out: list[str] = [q]

    focus_bits: list[str] = []
    if focus_label and str(focus_label).strip():
        focus_bits.append(str(focus_label).strip())
    for t in focus_tokens or []:
        s = str(t).strip()
        if s and s.lower() not in {b.lower() for b in focus_bits}:
            focus_bits.append(s)
    if focus_bits:
        prefix = " ".join(focus_bits[:4])
        if prefix.lower() not in q.lower():
            out.append(f"{prefix} {q}"[:400])
        else:
            out.append(prefix[:120])

    low = q.lower()
    for sep in (
        " alleen als ",
        " alleen wanneer ",
        " only if ",
        " only when ",
        " solely if ",
        " solely when ",
        " kan alleen ",
        " can only ",
    ):
        idx = low.find(sep)
        if idx >= 8:
            head = q[:idx].strip(" ,.;:")
            if len(head) >= 8 and head.lower() not in {x.lower() for x in out}:
                out.append(head[:200])
            break

    seen: set[str] = set()
    uniq: list[str] = []
    for item in out:
        k = item.lower().strip()
        if not k or k in seen:
            continue
        seen.add(k)
        uniq.append(item.strip())
    return uniq


def multi_query_search(
    queries: Iterable[str],
    *,
    limit: int = 16,
    snippet_chars: int = 800,
    path_boosts: list[str] | None = None,
    focus_tokens: list[str] | None = None,
    per_query_pool: int | None = None,
) -> list[dict[str, Any]]:
    """
    Run hybrid (or sparse) retrieval for each query phrasing, fuse with RRF.

    Generic multi-query expansion: callers supply alternative phrasings
    (e.g. original claim + neutral restatement). No domain logic here.
    """
    qs = [str(q).strip() for q in queries if str(q).strip()]
    # Dedupe while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for q in qs:
        k = q.lower()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(q)
    if not uniq:
        return []

    pool = int(per_query_pool) if per_query_pool is not None else max(limit * 2, 16)
    lists: list[list[dict[str, Any]]] = []
    for q in uniq:
        hits = hybrid_search(
            q,
            limit=pool,
            snippet_chars=snippet_chars,
            path_boosts=path_boosts,
            focus_tokens=focus_tokens,
        )
        if hits:
            lists.append(hits)
    if not lists:
        return []
    if len(lists) == 1:
        return list(lists[0][: max(1, limit)])
    return rrf_fuse(lists, top_k=limit)


__all__ = [
    "enabled",
    "rrf_fuse",
    "expand_claim_queries",
    "hybrid_search",
    "multi_query_search",
]
