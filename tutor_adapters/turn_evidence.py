"""B1 — gather evidence for the current tutor turn (any subject, no topic tables).

Lives under ``tutor/`` (Neon #12): orchestrates ``knowledge.api.retrieve`` for the
Socratic loop (prompt inject + sources footer). Other agents should call
``knowledge.api.retrieve`` / ``verify.api.check_claim`` directly.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[a-zA-Zà-öø-ÿÀ-ÖØ-ß0-9]{2,}")


def evidence_enabled() -> bool:
    return os.environ.get("TUTOR_EVIDENCE", "1").strip() != "0"


def _is_bulky_prompt(s: str) -> bool:
    """Skip long tutor/gap prose that dilutes keyword retrieval.

    Generic: long multi-clause instructional lines, not short topic labels.
    """
    s = (s or "").strip()
    if len(s) < 70:
        return False
    low = s.lower()
    # Generic instructional openers only (Neon: no domain/run-specific phrases).
    markers = (
        "clarify the", "what is for you", "in one sentence", "in één zin",
        "wat is voor jou", "what do you", "vertel in", "in your own words",
        "understand the", "direction of", "in your own words",
        "leg uit in", "kun je uitleggen", "can you explain",
    )
    if any(m in low for m in markers):
        return True
    # Long model-written keys: many words, no strong signal they are a short label
    if len(s) > 110 and s.count(" ") >= 14:
        return True
    return False


def _looks_like_assertive_claim(msg: str) -> bool:
    """True when the learner is stating a fact/belief, not asking a question.

    Used to keep retrieval on the claim itself instead of the tutor's previous
    numeric scenario or open gap (which often pull the wrong mode section).
    Generic heuristics only — no subject vocabulary.
    """
    m = (msg or "").strip()
    if len(m) < 16:
        return False
    if "?" in m:
        return False
    low = m.lower()
    # Imperative / meta requests are not claims about the domain
    if low.startswith(("leg ", "explain ", "geef ", "show ", "tell ", "wat is ", "what is ")):
        return False
    # Declarative shape: has a finite-ish predicate cue or is a medium sentence
    if any(x in low for x in (" is ", " zijn ", " kan ", " mag ", " moet ", " heeft ",
                               " only ", " alleen ", " zonder ", " without ", " always ",
                               " nooit ", " never ", " altijd ")):
        return True
    # Fallback: multi-word statement without question mark
    return m.count(" ") >= 4


def _dedupe_join(parts: list[str], *, limit: int = 400) -> str:
    seen: set[str] = set()
    uniq: list[str] = []
    for part in parts:
        p = (part or "").strip()
        if not p:
            continue
        k = p.lower()[:80]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(p)
    return " ".join(uniq)[:limit].strip()


def query_for_verify(state: dict | None, learner_text: str) -> str:
    """Claim-conditioned retrieval query for NLI / judge grounding.

    Industry pattern (RAG faithfulness): the *claim* is the search key.
    Only a short focus/subject label is allowed as light context — never the
    tutor question, gap card, or invented premises (those pull the wrong section).

    Generic: no domain vocabulary.
    """
    parts: list[str] = []
    act = (state or {}).get("active_session") or {}
    msg = (learner_text or "").strip()
    if msg:
        parts.append(msg[:320])
    fm = act.get("focus_mode") if isinstance(act.get("focus_mode"), dict) else None
    if fm and fm.get("label"):
        lab = str(fm["label"]).strip()
        if lab and lab.lower() not in msg.lower():
            parts.append(lab)
    # Optional short subject id only (not concept prose)
    sid = str(act.get("subject_id") or "").replace("_", " ").strip()
    if sid and len(sid) <= 40 and sid.lower() not in (msg or "").lower():
        parts.append(sid)
    return _dedupe_join(parts, limit=360)


def query_for_lesson(state: dict | None, learner_text: str, *, tutor_mod=None) -> str:
    """Broader query for *teaching* context (prompt injection).

    May include short open-thread targets when the learner is not asserting a
    hard claim. Still skips bulky tutor prompts.
    """
    return query_for_turn(state, learner_text, tutor_mod=tutor_mod)


def query_for_turn(state: dict | None, learner_text: str, *, tutor_mod=None) -> str:
    """Build a retrieval query biased toward the learner claim + focus.

    Order (most important first):
      1. focus_mode label (if any)
      2. current learner message (the claim being judged)
      3. short gap targets/keys (skipped for assertive claims)
      4. subject / concept ids

    Assertive claims intentionally drop open-thread premises and the previous
    tutor question so ranking does not drift to the last tutor scenario.
    Prefer ``query_for_verify`` for NLI/judge evidence.
    """
    parts: list[str] = []
    act = (state or {}).get("active_session") or {}

    fm = act.get("focus_mode") if isinstance(act.get("focus_mode"), dict) else None
    if fm and fm.get("label"):
        parts.append(str(fm["label"]).strip())

    msg = (learner_text or "").strip()
    claim_heavy = _looks_like_assertive_claim(msg)
    if msg:
        # Claim first (after focus): this is what the judge must ground
        parts.append(msg[:280])

    # Gap / open-thread context only when the learner is not asserting a fact
    if not claim_heavy:
        try:
            get_ot = getattr(tutor_mod, "get_open_thread", None) if tutor_mod else None
            ot = get_ot(act) if callable(get_ot) else None
            if not isinstance(ot, dict):
                threads = act.get("open_threads") or []
                ot = next((t for t in threads if isinstance(t, dict) and t.get("status") != "closed"), None)
            if isinstance(ot, dict):
                gc = ot.get("gap_card") if isinstance(ot.get("gap_card"), dict) else {}
                for key in ("target", "key", "expected_answer"):
                    val = str((gc or {}).get(key) or "").strip()
                    if val and not _is_bulky_prompt(val):
                        parts.append(val[:120])
                q = str(ot.get("q") or "").strip()
                if q and not _is_bulky_prompt(q):
                    parts.append(q[:160])
                for prem in (ot.get("premises") or [])[:2]:
                    ps = str(prem).strip()
                    if ps and len(ps) <= 100 and not _is_bulky_prompt(ps):
                        parts.append(ps)
        except Exception:
            logger.exception("query_for_turn open_thread failed")

    cid = str(act.get("current_concept_id") or "").replace("_", " ").strip()
    if cid:
        parts.append(cid)
    sid = str(act.get("subject_id") or "").replace("_", " ").strip()
    if sid and sid not in (cid or ""):
        parts.append(sid)

    return _dedupe_join(parts, limit=400)


def _retrieve_pack(
    q: str,
    *,
    boosts: list[str] | None,
    focus_tokens: list[str] | None = None,
    max_snippets: int = 3,
) -> dict[str, Any]:
    from knowledge.verify import evidence_for

    if not q:
        return {
            "query": "",
            "status": "not_found",
            "snippets": [],
            "wiki_ok": False,
            "local_ok": False,
        }
    pack = evidence_for(
        q,
        max_snippets=max_snippets,
        local_chars=900,
        path_boosts=boosts or None,
        focus_tokens=focus_tokens or None,
    )
    pack["query"] = q
    pack["path_boosts"] = boosts or []
    pack["focus_tokens"] = focus_tokens or []
    return pack


def gather_turn_evidence(state: dict | None, learner_text: str, *, tutor_mod=None) -> dict[str, Any]:
    """
    Returns evidence pack + meta. Never raises.

    Two retrieval paths (industry split: lesson context vs claim verification):
      - ``snippets`` / ``query``: lesson-oriented (may include short gap context)
      - ``verify_snippets`` / ``query_verify``: claim-first only (for judge + NLI)

    Empty pack when disabled or nothing found — tutor continues as before.
    """
    empty = {
        "query": "",
        "query_verify": "",
        "status": "not_found",
        "snippets": [],
        "verify_snippets": [],
        "wiki_ok": False,
        "local_ok": False,
        "enabled": evidence_enabled(),
    }
    if not evidence_enabled():
        return empty
    try:
        try:
            from tutor_adapters.focus import path_boost_tokens, focus_content_tokens
            boosts = path_boost_tokens(state, learner_text)
            focus_toks = focus_content_tokens(state, learner_text)
        except Exception:
            boosts = []
            focus_toks = []

        q_lesson = query_for_lesson(state, learner_text, tutor_mod=tutor_mod)
        q_verify = query_for_verify(state, learner_text)

        lesson = _retrieve_pack(
            q_lesson, boosts=boosts, focus_tokens=focus_toks, max_snippets=3
        )
        # Claim-first verify retrieve when the learner said something substantive
        verify = (
            _retrieve_pack(
                q_verify, boosts=boosts, focus_tokens=focus_toks, max_snippets=3
            )
            if (learner_text or "").strip()
            else {
                "query": "",
                "status": "not_found",
                "snippets": [],
                "wiki_ok": False,
                "local_ok": False,
            }
        )

        pack = dict(lesson)
        pack["enabled"] = True
        pack["query"] = q_lesson
        pack["query_lesson"] = q_lesson
        pack["query_verify"] = q_verify
        pack["path_boosts"] = boosts
        pack["focus_tokens"] = focus_toks
        pack["verify_snippets"] = list(verify.get("snippets") or [])
        pack["verify_status"] = verify.get("status") or "not_found"
        # Prefer found if either path hit
        if pack.get("status") != "found" and verify.get("status") == "found":
            pack["status"] = "found"
        pack["wiki_ok"] = bool(pack.get("wiki_ok") or verify.get("wiki_ok"))
        pack["local_ok"] = bool(pack.get("local_ok") or verify.get("local_ok"))
        return pack
    except Exception:
        logger.exception("gather_turn_evidence failed")
        return empty


def _snippet_rank_key(s: dict[str, Any]) -> tuple:
    """Higher is better: prefer cross-encoder score, then lexical score, then focus hit."""
    rr = s.get("rerank_score")
    if rr is None:
        rr = s.get("score")
    try:
        rr_f = float(rr) if rr is not None else -1e9
    except (TypeError, ValueError):
        rr_f = -1e9
    focus = 1 if s.get("focus_hit") else 0
    return (rr_f, focus)


def _snippet_score_float(s: dict[str, Any]) -> float | None:
    """Numeric rank score if present (rerank preferred), else None."""
    for key in ("rerank_score", "score"):
        if s.get(key) is None:
            continue
        try:
            return float(s[key])
        except (TypeError, ValueError):
            continue
    return None


def select_verify_snippets(
    snippets: list[dict[str, Any]],
    *,
    claim: str = "",
    max_n: int = 3,
    require_focus_if_any: bool = True,
    score_ratio: float | None = None,
    score_gap: float | None = None,
) -> list[dict[str, Any]]:
    """
    Stage-3 selection for judge / NLI after retrieve + rerank.

    Industry pattern (not hard top-1):
      - Prefer ``focus_hit`` when any exist.
      - Order by ``rerank_score`` then lexical score.
      - **Relative decay**: keep rank-2+ only if close to rank-1
        (``score_i >= score_1 * ratio`` and/or ``score_i >= score_1 - gap``).
        Strong #1 + weak neighbour → neighbour drops; two close hits → both stay.
      - Cap at ``max_n`` (default 3).

    Env (optional): ``KNOWLEDGE_VERIFY_SCORE_RATIO`` (default 0.80),
    ``KNOWLEDGE_VERIFY_SCORE_GAP`` (default unset = ratio-only when scores exist).

    No domain word lists. Safe on empty input.
    """
    if not snippets:
        return []
    items = [s for s in snippets if isinstance(s, dict) and (s.get("text") or "").strip()]
    if not items:
        return []

    if require_focus_if_any and any(s.get("focus_hit") for s in items):
        focused = [s for s in items if s.get("focus_hit")]
        if focused:
            items = focused

    items = sorted(items, key=_snippet_rank_key, reverse=True)

    # Soft scope filter on claim tokens
    claim = (claim or "").strip()
    if claim and len(claim) >= 12:
        try:
            import re as _re
            tok = {m.group(0).lower() for m in _re.finditer(r"[a-zA-Zà-öø-ÿÀ-ÖØ-ß0-9]{4,}", claim)}
        except Exception:
            tok = set()
        if len(tok) >= 2:
            scoped = []
            for s in items:
                blob = f"{s.get('heading') or ''} {s.get('text') or ''}".lower()
                if sum(1 for t in tok if t in blob) >= min(2, len(tok)):
                    scoped.append(s)
            if scoped:
                items = scoped

    n = max(1, int(max_n))
    if len(items) <= 1:
        return items[:n]

    # Relative decay / score-gap (only when we have comparable numeric scores)
    if score_ratio is None:
        try:
            score_ratio = float(os.environ.get("KNOWLEDGE_VERIFY_SCORE_RATIO", "0.80"))
        except ValueError:
            score_ratio = 0.80
    if score_gap is None:
        gap_env = os.environ.get("KNOWLEDGE_VERIFY_SCORE_GAP", "").strip()
        try:
            score_gap = float(gap_env) if gap_env else None
        except ValueError:
            score_gap = None

    s1 = _snippet_score_float(items[0])
    if s1 is not None and abs(s1) > 1e-12:
        kept = [items[0]]
        for s in items[1:]:
            if len(kept) >= n:
                break
            si = _snippet_score_float(s)
            if si is None:
                # No score on later item: do not keep (avoid unranked noise)
                continue
            ok_ratio = si >= s1 * float(score_ratio) if s1 > 0 else si >= s1 * float(score_ratio)
            # For negative CE logits, prefer gap on absolute scale
            if s1 <= 0 and score_gap is None:
                score_gap = abs(s1) * (1.0 - float(score_ratio))
            ok_gap = True if score_gap is None else (si >= s1 - float(score_gap))
            if ok_ratio and ok_gap:
                kept.append(s)
        return kept

    return items[:n]


def snippets_for_verify(
    pack: dict[str, Any] | None,
    *,
    claim: str | None = None,
    max_n: int = 3,
) -> list[dict[str, Any]]:
    """Snippets to ground claim checks (NLI / judge). Claim-first path preferred.

    Returns a *score-filtered* top set (relative decay + optional focus), not the
    full pool and not a blind rank-1-only cut.
    """
    if not pack:
        return []
    vs = pack.get("verify_snippets")
    raw: list[dict[str, Any]]
    if isinstance(vs, list) and vs:
        raw = [s for s in vs if isinstance(s, dict)]
    else:
        raw = [s for s in (pack.get("snippets") or []) if isinstance(s, dict)]
    q = claim if claim is not None else str(pack.get("query_verify") or pack.get("query") or "")
    return select_verify_snippets(raw, claim=q, max_n=max_n)


def sources_payload(pack: dict[str, Any] | None) -> list[dict[str, Any]]:
    """UI-friendly source list (only real retrieval hits).

    Multiple chunks from the same document collapse to one footer line
    (dedupe by source / local path). Quotes from extra chunks are dropped
    from the UI list; the prompt still receives all snippets.
    """
    if not pack or not pack.get("snippets"):
        return []
    out = []
    seen: set[str] = set()
    for s in pack["snippets"][:6]:
        src = (s.get("source") or "").strip()
        # Dedupe key: local path or full source id
        if src.startswith("local:"):
            key = "local:" + src[len("local:"):].lstrip("/").lower()
        elif src:
            key = src.lower()
        else:
            key = (s.get("url") or s.get("title") or str(id(s))).lower()
        if key in seen:
            continue
        seen.add(key)

        quote = re.sub(r"\s+", " ", str(s.get("text") or "")).strip()[:220]
        url = s.get("url")
        rel = None
        if src.startswith("local:"):
            rel = src[len("local:"):].lstrip("/")
            if not url:
                url = "/api/v1/knowledge-doc?path=" + rel
        if rel:
            label = rel.split("/")[-1]
        else:
            label = s.get("title") or s.get("source")
        out.append({
            "kind": s.get("kind") or "unknown",
            "title": label,
            "source": s.get("source"),
            "url": url,
            "quote": quote or None,
        })
        if len(out) >= 4:
            break
    return out


def format_sources_footer(pack: dict[str, Any] | None) -> str:
    """Learner-visible attribution block (Python-owned, not model-written)."""
    src = sources_payload(pack)
    if not src:
        return ""
    lines = ["", "—", "Bronnen:"]
    for s in src:
        label = s.get("title") or s.get("source") or "bron"
        kind = s.get("kind") or ""
        line = f"• [{kind}] {label}"
        if s.get("url"):
            line += f" — {s['url']}"
        elif s.get("source"):
            line += f" ({s['source']})"
        lines.append(line)
    return "\n".join(lines)


_INJECT_HEADER = (
    "SOURCE EVIDENCE (retrieved by the system for THIS turn; prefer these over "
    "generic memory when they apply; do not invent other sources or URLs; if the "
    "learner asks about this material, ground the answer in these snippets; if "
    "something is not covered, say so briefly):\n"
)


def inject_evidence_into_messages(messages: list, pack: dict[str, Any] | None) -> list:
    """Append evidence block to the system message. Returns same list (mutated)."""
    if not messages or not pack or pack.get("status") == "not_found":
        return messages
    try:
        from knowledge.verify import format_evidence_for_prompt

        block = format_evidence_for_prompt(pack, max_chars=1600)
        if not block:
            return messages
        # format_evidence already has a header; prepend instruction once
        extra = _INJECT_HEADER + block.split("\n", 1)[-1] if block.startswith("SOURCE") else _INJECT_HEADER + block
        # simpler: use full format_evidence + short instruction
        extra = (
            "\n\nSOURCE EVIDENCE (system-retrieved; prefer over generic memory when relevant; "
            "never invent sources/URLs; if not covered, say so):\n"
            + block
        )
        if messages[0].get("role") == "system":
            messages[0] = dict(messages[0])
            messages[0]["content"] = str(messages[0].get("content") or "") + extra
    except Exception:
        logger.exception("inject_evidence_into_messages failed")
    return messages
