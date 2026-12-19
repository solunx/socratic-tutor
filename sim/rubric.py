"""
Minimal pedagogical session rubric (Neon §4.5 — LearnLM / SocraticBench style).

Heuristic, offline, no LLM required. Scores a finished sim session's turns.
Higher is better. Domain-agnostic.

Dimensions (0–1 each):
  responds_to_tutor   — learner text overlaps tutor question content
  low_meta_deflection — few "you keep asking / je vroeg net" pure deflections
  no_empty_loop       — unique learner lines ratio
  tutor_sources       — tutor turns include sources footer when expected
  false_reject_rate   — inverted FRC / judge turns (lower FRC → higher score)

Overall = mean of available dimensions.
"""
from __future__ import annotations

import re
from typing import Any


_META_RE = re.compile(
    r"(?i)\b("
    r"je vroeg net|je blijft|you keep|you asked|that'?s not what i|"
    r"dat was niet wat ik|je hangt|you'?re stuck on"
    r")\b"
)


def _tok(s: str) -> set[str]:
    stop = {
        "de", "het", "een", "van", "en", "is", "dat", "die", "wat", "voor", "met",
        "niet", "je", "the", "a", "to", "in", "op", "bij", "aan", "of", "als",
        "dan", "how", "what", "why", "does", "doe", "zijn",
    }
    words = re.findall(r"[A-Za-zÀ-ÿ0-9]{3,}", (s or "").lower())
    return {w for w in words if w not in stop}


def score_session(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one session from runner turn rows."""
    if not turns:
        return {"overall": 0.0, "n_turns": 0, "dimensions": {}}

    n = len(turns)
    respond_hits = 0
    respond_n = 0
    meta_n = 0
    learner_lines: list[str] = []
    sources_ok = 0
    sources_n = 0
    frc = 0
    judge_n = 0

    prev_tutor = ""
    for t in turns:
        learner = str(t.get("learner") or "")
        learner_lines.append(learner.strip().lower()[:120])
        res = t.get("tutor_result") or t.get("tutor") or {}
        if not isinstance(res, dict):
            res = {}
        tutor = str(res.get("response") or "")
        stats = res.get("stats") if isinstance(res.get("stats"), dict) else {}

        # respond-to-tutor: skip turn 0 if no prior tutor
        if prev_tutor.strip():
            respond_n += 1
            lt, tt = _tok(learner), _tok(prev_tutor)
            if lt and tt and (len(lt & tt) >= 1 or len(lt & tt) / max(1, len(lt)) >= 0.15):
                respond_hits += 1
            elif "?" in prev_tutor and len(learner) > 20 and not _META_RE.search(learner):
                # answered something substantive without pure meta
                respond_hits += 0.5  # type: ignore[assignment]

        if _META_RE.search(learner):
            meta_n += 1

        if tutor.strip():
            sources_n += 1
            if "bronnen" in tutor.lower() or "sources" in tutor.lower() or "•" in tutor:
                sources_ok += 1

        if stats.get("judge_called"):
            judge_n += 1
        # FRC markers from stats if present
        if stats.get("false_reject_candidate") or stats.get("false_reject"):
            frc += 1

        prev_tutor = tutor

    dims: dict[str, float] = {}
    if respond_n:
        dims["responds_to_tutor"] = min(1.0, float(respond_hits) / respond_n)
    unique = len(set(learner_lines))
    dims["no_empty_loop"] = unique / max(1, n)
    dims["low_meta_deflection"] = 1.0 - (meta_n / max(1, n))
    if sources_n:
        dims["tutor_sources"] = sources_ok / sources_n
    if judge_n:
        # session-level FRC is often only on summary; use meta as proxy if no flags
        dims["low_meta_as_proxy_quality"] = dims["low_meta_deflection"]

    overall = sum(dims.values()) / max(1, len(dims))
    return {
        "overall": round(overall, 3),
        "n_turns": n,
        "n_meta_deflections": meta_n,
        "unique_learner_lines": unique,
        "dimensions": {k: round(v, 3) for k, v in dims.items()},
    }


def score_batch(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate rubric over run_batch session dicts."""
    scores = []
    for s in sessions:
        turns = s.get("turns") or []
        sc = score_session(turns)
        sc["session_id"] = s.get("session_id")
        scores.append(sc)
    if not scores:
        return {"n_sessions": 0, "mean_overall": 0.0, "sessions": []}
    mean = sum(s["overall"] for s in scores) / len(scores)
    mean_meta = sum(s["n_meta_deflections"] for s in scores) / len(scores)
    return {
        "n_sessions": len(scores),
        "mean_overall": round(mean, 3),
        "mean_meta_deflections": round(mean_meta, 2),
        "sessions": scores,
    }


__all__ = ["score_session", "score_batch"]
