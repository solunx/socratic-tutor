"""
Stable retrieval API — usable by the tutor and by other agents.

Neon #12: this module is the **only** recommended import surface for
retrieval. Do not import ``knowledge.local_docs`` / ``dense`` / ``hybrid``
from agent code unless you are extending the stack. Tutor session wiring
lives in ``tutor.turn_evidence`` / ``tutor.focus``, not here.

This module is the only contract other code should depend on for
"search my knowledge sources". Backends (local files, Wikipedia, later
vector stores) live behind retrieve(); callers never import backends
directly unless they are extending the stack.

Pack shape (always the same)::

    {
      "query": str,
      "status": "found" | "weak" | "not_found",
      "snippets": [
        {
          "source": str,      # e.g. "local:ems.md" or "wikipedia:Title"
          "title": str,
          "text": str,        # excerpt for the model
          "url": str | None,
          "kind": "local" | "wikipedia" | ...,
          "score": float | None,
        },
        ...
      ],
      "wiki_ok": bool,
      "local_ok": bool,
    }

Never raises: on failure returns status=not_found with empty snippets.
"""
from __future__ import annotations

from typing import Any

from knowledge.verify import evidence_for, format_evidence_for_prompt

# Re-export under neutral names so non-tutor agents don't look "tutor-y"
retrieve = evidence_for
format_for_prompt = format_evidence_for_prompt

__all__ = [
    "retrieve",
    "evidence_for",
    "format_for_prompt",
    "format_evidence_for_prompt",
    "rerank_snippets",
    "hybrid_search",
    "multi_query_search",
    "expand_claim_queries",
    "rrf_fuse",
]


def rerank_snippets(query: str, snippets: list, *, top_k: int = 3):
    """Stage-2 cross-encoder reorder; safe no-op if model missing."""
    from knowledge.rerank import rerank_snippets as _rr
    return _rr(query, snippets, top_k=top_k)


def hybrid_search(query: str, *, limit: int = 16, **kwargs):
    """Sparse+dense RRF over local docs. See knowledge.hybrid.hybrid_search."""
    from knowledge.hybrid import hybrid_search as _hs
    return _hs(query, limit=limit, **kwargs)


def multi_query_search(queries, *, limit: int = 16, **kwargs):
    """Retrieve for several phrasings, fuse with RRF. See knowledge.hybrid."""
    from knowledge.hybrid import multi_query_search as _mq
    return _mq(queries, limit=limit, **kwargs)


def expand_claim_queries(claim: str, **kwargs):
    """Generic claim → multi-query variants. See knowledge.hybrid."""
    from knowledge.hybrid import expand_claim_queries as _ex
    return _ex(claim, **kwargs)


def rrf_fuse(ranked_lists, *, top_k: int = 10, k: int | None = None):
    """Reciprocal Rank Fusion over ranked snippet lists."""
    from knowledge.hybrid import rrf_fuse as _rrf
    return _rrf(ranked_lists, top_k=top_k, k=k)


def retrieve_local(
    query: str,
    *,
    limit: int = 4,
    path_boosts: list[str] | None = None,
) -> dict[str, Any]:
    """Local-docs only (offline-safe). Same pack shape as retrieve()."""
    return evidence_for(
        query,
        max_snippets=limit,
        use_wiki=False,
        use_local=True,
        path_boosts=path_boosts,
    )
