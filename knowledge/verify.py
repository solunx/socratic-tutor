"""Combine Wikipedia + local docs into a short evidence pack.

Pipeline (industry default):
  1. Hybrid first-stage (sparse lexical + dense embeddings, RRF) → candidates
  2. Optional cross-encoder rerank (knowledge.rerank) → top-k
  3. Same pack shape for tutor and other agents

Falls back to sparse-only when dense/hybrid disabled or unavailable.
No topic hardcoding. Offline / wiki-down: local only, or empty pack — never raises.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any

from knowledge import local_docs, wiki

logger = logging.getLogger(__name__)

# Env: TUTOR_EVIDENCE_WIKI=0 forces local-only (or tests without network)
def _wiki_enabled_default() -> bool:
    # Prefer neutral KNOWLEDGE_*; keep TUTOR_* as legacy alias (Neon #12).
    v = os.environ.get("KNOWLEDGE_WIKI")
    if v is None or not str(v).strip():
        v = os.environ.get("TUTOR_EVIDENCE_WIKI", "1")
    return str(v).strip() != "0"


def _candidate_pool_size(max_snippets: int) -> int:
    """How many first-stage hits to pull before rerank (generic)."""
    try:
        from knowledge import rerank as RR
        if RR.enabled() and RR.available():
            # Wide net for the cross-encoder; capped for latency
            return max(max_snippets * 8, 16)
    except Exception:
        pass
    return max(1, int(max_snippets))


def _multi_query_enabled() -> bool:
    v = os.environ.get("KNOWLEDGE_MULTI_QUERY", "1").strip()
    return v not in ("0", "false", "False", "no", "off")


def dual_perspective_enabled() -> bool:
    """Claim + refute dual retrieval (FEVER-style). Default off — measure first."""
    v = os.environ.get("KNOWLEDGE_DUAL_RETRIEVE", "0").strip()
    return v not in ("0", "false", "False", "no", "off", "")


# Generic absolute → soft/inverted (NL + EN). Longest patterns first.
# Only the *first* match is applied (see refute_queries).
_REFUTE_SUBS: list[tuple[Any, str]] = [
    (re.compile(r"\bkan alleen als er\b(.+?)\bis\b", re.I), r"kan ook zonder\1"),
    (re.compile(r"\bkan alleen als er\b", re.I), "kan ook zonder"),
    (re.compile(r"\bkan alleen als\b", re.I), "kan ook zonder"),
    (re.compile(r"\bkan alleen wanneer\b", re.I), "kan ook wanneer niet"),
    (re.compile(r"\bkan alleen\b", re.I), "kan ook zonder"),
    (re.compile(r"\balleen als er\b(.+?)\bis\b", re.I), r"ook zonder\1"),
    (re.compile(r"\balleen als er\b", re.I), "ook zonder"),
    (re.compile(r"\balleen als\b", re.I), "ook zonder"),
    (re.compile(r"\balleen wanneer\b", re.I), "ook wanneer niet"),
    (re.compile(r"\bmoet altijd\b", re.I), "hoeft niet altijd"),
    (re.compile(r"\bnooit\b", re.I), "soms wel"),
    (re.compile(r"\bcan only if there is\b", re.I), "can also without"),
    (re.compile(r"\bcan only if\b", re.I), "can also without"),
    (re.compile(r"\bcan only when\b", re.I), "can also when not"),
    (re.compile(r"\bcan only\b", re.I), "can also without"),
    (re.compile(r"\bonly if\b", re.I), "also without"),
    (re.compile(r"\bonly when\b", re.I), "also when not"),
    (re.compile(r"\bmust always\b", re.I), "need not always"),
    (re.compile(r"\bnever\b", re.I), "sometimes"),
]


def refute_queries(claim: str, *, max_n: int = 5) -> list[str]:
    """
    Counter-queries for dual-perspective retrieval (document-agnostic).

    FEVER / dual-retrieve pattern: search both for support *and* for
    conditions under which the claim would be false, so refute evidence
    can enter the CE pool. Deterministic — no LLM, no domain word lists.
    """
    c = (claim or "").strip()
    if not c:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        q = re.sub(r"\s+", " ", (q or "")).strip(" .;:")
        # Drop truncated / too-short heads ("EV Boost kan")
        if not q or len(q) < 12 or q.lower() == c.lower() or q.lower() in seen:
            return
        seen.add(q.lower())
        out.append(q)

    # One substitution only — longest patterns listed first.
    for pat, repl in _REFUTE_SUBS:
        if pat.search(c):
            _add(pat.sub(repl, c, count=1))
            break

    # Optional: strip trailing copula leftovers after substitution.
    cleaned = []
    for q in out:
        q2 = re.sub(r"\b(zonder)\s+er\b", r"\1", q, flags=re.I)
        q2 = re.sub(r"\s+", " ", q2).strip()
        cleaned.append(q2)
    out, seen = [], set()
    for q in cleaned:
        _add(q)

    _add(f"tegenbewijs of uitzondering: {c}"[:280])
    _add(f"onder welke voorwaarden is onjuist: {c}"[:280])
    # EN meta only when claim looks English (no common Dutch function words).
    low = c.lower()
    _nl_markers = (" de ", " het ", " een ", " als ", " kan ", " niet ", " zonder ", " naar ", " voor ")
    _has_nl = any(m in f" {low} " for m in _nl_markers) or any(
        ch in "àáäâèéëêìíïîòóöôùúüû" for ch in low
    )
    if not _has_nl:
        _add(f"when is this claim false: {c}"[:280])
        _add(f"counter-evidence or exception: {c}"[:280])
    return out[: max(1, int(max_n))]


def dual_llm_enabled() -> bool:
    """Use LLM to write refute search queries (SOTA dual-perspective). Default off."""
    v = os.environ.get("KNOWLEDGE_DUAL_LLM", "0").strip()
    return v not in ("0", "false", "False", "no", "off", "")


def llm_refute_queries(claim: str, *, max_n: int = 3) -> list[str]:
    """
    LLM-written search queries aimed at finding *refuting* evidence.

    Generic (language-agnostic instruction): no domain lexicon.
    Falls back to [] on any error so deterministic refute_queries still apply.

    Ollama + Qwen3: ``think`` must be *top-level* False (not under options),
    otherwise the model spends the token budget in message.thinking and
    content stays empty — those thinking traces must never become search queries.
    """
    c = (claim or "").strip()
    if not c or not dual_llm_enabled():
        return []
    model = os.environ.get("KNOWLEDGE_DUAL_LLM_MODEL") or os.environ.get(
        "VERIFY_NLI_FALLBACK_MODEL", "qwen3.8:27b"
    )
    base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    prompt = (
        "You write search queries for a document retrieval system.\n"
        "Given a CLAIM, output 1 to 3 short search queries that would find "
        "passages *refuting or limiting* the claim (counter-evidence, "
        "exceptions, opposite conditions).\n"
        "Write queries in the same language as the claim.\n"
        "Output ONLY the queries, one per line, no numbering, no quotes, "
        "no explanations.\n\n"
        f"CLAIM: {c}\n"
    )
    try:
        import json
        import urllib.request

        # think:false MUST be top-level (same as knowledge/contextual.py).
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 128},
        }
        req = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = (data.get("message") or {}) if isinstance(data, dict) else {}
        # Never use thinking/reasoning for search queries (would index meta-English).
        text = (msg.get("content") or "") if isinstance(msg, dict) else ""
        if not str(text).strip():
            logger.warning(
                "llm_refute_queries: empty content from %s (think leak or OOM)",
                model,
            )
            return []
        # Drop meta / instruction-echo lines.
        _meta = (
            "the claim", "the user", "i need", "i'll", "i will", "let me",
            "this seems", "search quer", "output only", "write search",
            "translates to", "in dutch", "in english",
        )
        lines: list[str] = []
        for line in str(text).splitlines():
            q = line.strip().lstrip("0123456789.-)•* ").strip().strip("\"'")
            if len(q) < 10 or q.lower() == c.lower():
                continue
            low = q.lower()
            if any(m in low for m in _meta):
                continue
            if low.startswith(("wait", "note:", "step ", "analysis")):
                continue
            lines.append(q[:280])
            if len(lines) >= max_n:
                break
        return lines
    except Exception:
        logger.exception("llm_refute_queries failed")
        return []


def combined_refute_queries(claim: str, *, max_n: int = 5) -> list[str]:
    """Deterministic refute queries, optionally extended with LLM rewrites."""
    det = refute_queries(claim, max_n=max_n)
    if not dual_llm_enabled():
        return det
    llm_q = llm_refute_queries(claim, max_n=3)
    seen = {q.lower() for q in det}
    for q in llm_q:
        if q.lower() not in seen:
            det.append(q)
            seen.add(q.lower())
        if len(det) >= max_n + 2:
            break
    return det


def _snippet_key(s: dict[str, Any]) -> str:
    cid = str(s.get("chunk_id") or "").strip()
    if cid:
        return f"id:{cid}"
    text = (s.get("text") or "")[:160].strip().lower()
    return f"t:{text}"


def _merge_snippet_lists(*lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for lst in lists:
        for s in lst or []:
            if not isinstance(s, dict):
                continue
            k = _snippet_key(s)
            if not k or k in seen:
                continue
            seen.add(k)
            out.append(s)
    return out


def _local_first_stage(
    claim: str,
    *,
    pool: int,
    local_chars: int,
    path_boosts: list[str] | None,
    focus_tokens: list[str] | None,
) -> tuple[list[dict[str, Any]], str]:
    """
    Hybrid (sparse+dense RRF) when available, else pure sparse.
    With multi-query (default on): expand claim into focus-aware variants
    and fuse — improves regime recall without domain word lists.
    Returns (hits, stage_label) where stage_label is hybrid|sparse|none.
    """
    try:
        from knowledge import hybrid as HY
        if HY.enabled():
            queries = [claim]
            if _multi_query_enabled() and (claim or "").strip():
                queries = HY.expand_claim_queries(
                    claim, focus_tokens=focus_tokens
                ) or [claim]
            if len(queries) > 1:
                hits = HY.multi_query_search(
                    queries,
                    limit=pool,
                    snippet_chars=local_chars,
                    path_boosts=path_boosts,
                    focus_tokens=focus_tokens,
                )
            else:
                hits = HY.hybrid_search(
                    claim,
                    limit=pool,
                    snippet_chars=local_chars,
                    path_boosts=path_boosts,
                    focus_tokens=focus_tokens,
                )
            if hits:
                return hits, "hybrid"
    except Exception:
        logger.exception("hybrid first-stage failed; falling back to sparse")
    try:
        hits = local_docs.search_local(
            claim,
            limit=pool,
            snippet_chars=local_chars,
            path_boosts=path_boosts,
            focus_tokens=focus_tokens,
        )
        return hits, ("sparse" if hits else "none")
    except Exception:
        logger.exception("local_docs search failed")
        return [], "none"


def evidence_for(
    claim: str,
    *,
    max_snippets: int = 2,
    wiki_chars: int = 900,
    local_chars: int = 700,
    use_wiki: bool | None = None,
    use_local: bool = True,
    min_local_score: float = 2.5,
    path_boosts: list[str] | None = None,
    focus_tokens: list[str] | None = None,
    dual_perspective: bool | None = None,
) -> dict[str, Any]:
    """
    Build an evidence pack for a claim / topic string (any subject).

    Returns:
      {
        "query": str,
        "status": "found" | "weak" | "not_found",
        "snippets": [...],
        "wiki_ok": bool,       # False if wiki skipped or network failed
        "local_ok": bool,
        "reranked": bool,      # True if stage-2 cross-encoder ran
      }

    Policy for the tutor loop (B1+):
      - wiki down / disabled → still return local hits if any
      - nothing found → status not_found; caller continues model_only
      - never raises into handle_turn
    """
    claim = (claim or "").strip()
    snippets: list[dict[str, Any]] = []
    wiki_ok = False
    local_ok = False
    reranked = False
    dual_on = dual_perspective_enabled() if dual_perspective is None else bool(dual_perspective)
    refute_qs: list[str] = []

    if use_wiki is None:
        use_wiki = _wiki_enabled_default()

    pool = _candidate_pool_size(max_snippets)
    first_stage = "none"

    # --- local first (hybrid sparse+dense when available; always offline-safe) ---
    if use_local and claim:
        hits, first_stage = _local_first_stage(
            claim,
            pool=pool,
            local_chars=local_chars,
            path_boosts=path_boosts,
            focus_tokens=focus_tokens,
        )
        for hit in hits:
            # First-stage threshold only when *not* about to rerank;
            # with a wide pool keep weaker hits for the CE / dense stage.
            lex = float(hit.get("score") or hit.get("rrf_score") or hit.get("dense_score") or 0)
            if pool <= max_snippets and first_stage == "sparse" and lex < min_local_score:
                continue
            local_ok = True
            snippets.append({
                "source": hit.get("source") or "local",
                "title": hit.get("title") or hit.get("source") or "local",
                "text": hit.get("text") or "",
                "url": hit.get("url"),
                "kind": hit.get("kind") or "local",
                "score": hit.get("score"),
                "heading": hit.get("heading"),
                "focus_hit": hit.get("focus_hit"),
                "rrf_score": hit.get("rrf_score"),
                "dense_score": hit.get("dense_score"),
                "chunk_id": hit.get("chunk_id"),
            })

    # --- dual-perspective local pool (claim + refute queries) ---
    if dual_on and use_local and claim:
        refute_qs = combined_refute_queries(claim)
        extra: list[dict[str, Any]] = []
        for rq in refute_qs:
            try:
                hits_r, _stg = _local_first_stage(
                    rq,
                    pool=max(pool // 2, 8),
                    local_chars=local_chars,
                    path_boosts=path_boosts,
                    focus_tokens=focus_tokens,
                )
                for hit in hits_r:
                    local_ok = True
                    extra.append({
                        "source": hit.get("source") or "local",
                        "title": hit.get("title") or hit.get("source") or "local",
                        "text": hit.get("text") or "",
                        "url": hit.get("url"),
                        "kind": hit.get("kind") or "local",
                        "score": hit.get("score"),
                        "heading": hit.get("heading"),
                        "focus_hit": hit.get("focus_hit"),
                        "rrf_score": hit.get("rrf_score"),
                        "dense_score": hit.get("dense_score"),
                        "chunk_id": hit.get("chunk_id"),
                        "dual_query": rq[:120],
                    })
            except Exception:
                logger.exception("dual refute first-stage failed for %r", rq[:80])
        if extra:
            snippets = _merge_snippet_lists(snippets, extra)
            first_stage = f"{first_stage}+dual"

    # --- wikipedia (best-effort; failures do not abort) ---
    if use_wiki and claim:
        try:
            # One ranked multi-hit path: search → filter → extract top titles
            wiki_snips: list[dict[str, Any]] = []
            seen_sources: set[str] = set()

            def _add_from_lang(lang: str) -> None:
                nonlocal wiki_ok
                hits = wiki.search_hits(claim, lang=lang, limit=8)
                if hits is not None:
                    # search_hits returns [] on network fail OR no results;
                    # distinguish by a tiny siteinfo only if we got nothing and no local
                    pass
                for h in hits:
                    if len(wiki_snips) >= 4:
                        break
                    if h.get("score", 0) <= 0:
                        continue
                    ext = wiki.fetch_extract(h["title"], lang=lang, chars=wiki_chars)
                    if not ext:
                        continue
                    wiki_ok = True
                    if ext["source"] in seen_sources:
                        continue
                    seen_sources.add(ext["source"])
                    wiki_snips.append({
                        "source": ext["source"],
                        "title": ext["title"],
                        "text": ext["text"],
                        "url": ext.get("url"),
                        "kind": "wikipedia",
                        "score": h.get("score"),
                    })

            _add_from_lang("nl")
            if len(wiki_snips) < 1:
                _add_from_lang("en")

            # If search returned nothing useful, try exact-title extract once
            if not wiki_snips:
                for lang in ("nl", "en"):
                    ext = wiki.fetch_extract(claim[:200], lang=lang, chars=wiki_chars)
                    if ext and wiki.title_relevance(claim, ext["title"]) > 0:
                        wiki_ok = True
                        wiki_snips.append({
                            "source": ext["source"],
                            "title": ext["title"],
                            "text": ext["text"],
                            "url": ext.get("url"),
                            "kind": "wikipedia",
                        })
                        break

            snippets.extend(wiki_snips)
        except Exception:
            logger.exception("wikipedia evidence failed (continuing with local only)")
            wiki_ok = False

    # Stage-2: cross-encoder rerank (local + wiki candidates together)
    local_s = [s for s in snippets if s.get("kind") == "local"]
    wiki_s = [s for s in snippets if s.get("kind") == "wikipedia"]
    pool_list = local_s + wiki_s

    ordered: list[dict[str, Any]] = []
    if pool_list:
        try:
            from knowledge import rerank as RR
            if RR.enabled() and RR.available() and len(pool_list) > max_snippets:
                ordered = RR.rerank_snippets(claim, pool_list, top_k=max_snippets)
                reranked = bool(ordered) and any(
                    "rerank_score" in (s or {}) for s in ordered
                )
            elif RR.enabled() and RR.available() and pool_list:
                # Still score small pools so scores are CE-based
                ordered = RR.rerank_snippets(claim, pool_list, top_k=max_snippets)
                reranked = bool(ordered) and any(
                    "rerank_score" in (s or {}) for s in ordered
                )
            else:
                ordered = pool_list[: max(1, max_snippets)]
        except Exception:
            logger.exception("rerank failed; falling back to lexical order")
            ordered = pool_list[: max(1, max_snippets)]
    else:
        ordered = []

    if not ordered:
        status = "not_found"
    else:
        # Stronger found/weak split (audit): require a real local hit with
        # score/focus/rerank signal, or multiple independent sources.
        def _strength(s: dict[str, Any]) -> float:
            for k in ("rerank_score", "rrf_score", "dense_score", "score"):
                v = s.get(k)
                if v is not None:
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        pass
            return 0.0

        local = [s for s in ordered if (s.get("kind") or "") == "local"]
        top = _strength(ordered[0]) if ordered else 0.0
        has_focus = any(s.get("focus_hit") for s in local)
        multi_source = len({(s.get("source") or "") for s in ordered}) >= 2
        if local and (has_focus or top >= min_local_score or (reranked and top > 0)):
            status = "found"
        elif multi_source or (local and top > 0):
            status = "weak" if top < min_local_score and not has_focus else "found"
        elif ordered:
            status = "weak"
        else:
            status = "not_found"

    return {
        "query": claim,
        "status": status,
        "snippets": ordered,
        "wiki_ok": wiki_ok,
        "local_ok": local_ok,
        "reranked": reranked,
        "first_stage": first_stage,
        "dual_perspective": bool(dual_on),
        "refute_queries": list(refute_qs),
    }


def format_evidence_for_prompt(pack: dict[str, Any], *, max_chars: int = 1800) -> str:
    """Compact block for a future policy/prompt injection (optional)."""
    if not pack or not pack.get("snippets"):
        return ""
    lines = [
        f"SOURCE EVIDENCE (status={pack.get('status')}, "
        f"wiki_ok={pack.get('wiki_ok')}, local_ok={pack.get('local_ok')}, "
        f"query={pack.get('query')!r}):"
    ]
    budget = max_chars
    for s in pack["snippets"]:
        head = f"- [{s.get('kind')}] {s.get('title')} ({s.get('source')})"
        if s.get("url"):
            head += f" {s['url']}"
        body = (s.get("text") or "").strip().replace("\n", " ")
        chunk = f"{head}\n  {body}"
        if len(chunk) > budget:
            chunk = chunk[: budget - 20] + "…"
        lines.append(chunk)
        budget -= len(chunk)
        if budget < 100:
            break
    return "\n".join(lines)
