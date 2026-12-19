"""
Evidence-bag verification (generic, optional second stage).

Industry pattern (FEVER multi-evidence, MiniCheck, VeriScore, ConRAG):
score a claim against a *bag* of passages, not a single max-pooled sentence.
Require a **verbatim quote** from the bag before any decisive label —
prevents parametric LLM knowledge from inventing support or refutation.

This module is knowledge-/domain-agnostic: any agent can call ``decide`` /
``apply_to_nli_result`` with claim + evidence strings.

Env
---
VERIFY_NLI_EVIDENCE_BAG=0|off|llm|1|true
  off (default) — disabled (unit tests stay offline)
  llm / 1 / true — Ollama chat with structured JSON

VERIFY_NLI_BAG_MODEL — Ollama model (default: same chain as neutral_fallback)
OLLAMA_HOST
VERIFY_NLI_BAG_MAX_CHARS — max evidence chars in prompt (default 4500)

Never raises to callers.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_DECISIONS = ("supported", "contradicted", "not_in_evidence")

# Surface forms of necessity / exclusivity (NL|EN|FR|DE). Linguistic only —
# no domain vocabulary. Used to tighten bag force policy for strong claims.
_EXCLUSIVITY_RE = re.compile(
    r"(?is)"
    r"("
    # EN
    r"\bonly\s+if\b|\bonly\s+when\b|\bonly\s+with\b|\bif\s+and\s+only\s+if\b|"
    r"\bcan\s+only\b|\bonly\s+can\b|\bmust\s+(?:always\s+)?have\b|\balways\s+requires?\b|"
    r"\bnever\s+(?:works?|runs?|starts?|allows?)\b|\brequired\s+that\b|"
    r"\babsolute\s+(?:condition|requirement|prerequisite)\b|"
    r"\bis\s+(?:the\s+)?(?:absolute\s+)?(?:condition|prerequisite|requirement)\b|"
    r"\bwithout\s+\w+(?:\s+\w+){0,4}\s+(?:cannot|can\s+not|won't|will\s+not|there\s+is\s+no)\b|"
    r"\bno\s+\w+(?:\s+\w+){0,3}\s+(?:without|unless)\b|"
    # NL
    r"\bkan\s+alleen\b|\balleen\s+als\b|\balleen\s+wanneer\b|\balleen\s+met\b|"
    r"\buitsluitend\b|\balternatief\s+bestaat\s+niet\b|"
    r"\baltoos\s+(?:nodig|vereist)\b|\baltoos\s+nodig\b|"
    r"\bnooit\s+(?:werkt|start|mag|kan)\b|\bverplicht\b|"
    r"\babsolute\s+voorwaarde\b|\bessenti[eë]le?\s+voorwaarde\b|"
    r"\bis\s+(?:toch\s+)?(?:de\s+)?(?:absolute\s+)?voorwaarde\b|"
    r"\bzonder\s+\w+(?:\s+\w+){0,4}\s+(?:kan\s+niet|mag\s+niet|werkt\s+niet|is\s+er\s+geen)\b|"
    r"\bgeen\s+\w+(?:\s+\w+){0,3}\s+om\s+te\b|"
    # FR
    r"\bseulement\s+si\b|\buniquement\s+(?:si|avec)\b|\bne\s+peut\s+que\b|"
    r"\btoujours\s+(?:nécessite|requiert)\b|\bjamais\s+(?:sans|si)\b|"
    r"\bcondition\s+absolue\b|"
    # DE
    r"\bnur\s+wenn\b|\bnur\s+mit\b|\bausschließlich\b|\bnur\s+dann\b|"
    r"\bimmer\s+(?:nötig|erforderlich)\b|\bniemals\s+ohne\b|"
    r"\babsolute\s+(?:bedingung|voraussetzung)\b"
    r")"
)


def is_exclusivity_claim(claim: str) -> bool:
    """
    True if the claim asserts necessity/exclusivity in surface form.

    Generic linguistic detector (NL/EN/FR/DE). No domain terms.
    Strong claims are easier to refute with one counter-example and harder
    to prove; bag force thresholds use this asymmetry.
    """
    t = (claim or "").strip()
    if len(t) < 8:
        return False
    return bool(_EXCLUSIVITY_RE.search(t))


def enabled() -> bool:
    v = (os.environ.get("VERIFY_NLI_EVIDENCE_BAG") or "0").strip().lower()
    return v in ("1", "true", "yes", "on", "llm")


def _ollama_host() -> str:
    return (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")


def _ollama_model() -> str:
    return (
        os.environ.get("VERIFY_NLI_BAG_MODEL")
        or os.environ.get("VERIFY_NLI_FALLBACK_MODEL")
        or os.environ.get("TUTOR_MODEL")
        or os.environ.get("OLLAMA_MODEL")
        or "qwen3.8:27b"
    ).strip()


def _max_chars() -> int:
    try:
        return max(500, int(os.environ.get("VERIFY_NLI_BAG_MAX_CHARS", "4500")))
    except (TypeError, ValueError):
        return 4500


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def quote_in_bag(quote: str, bag: str, *, min_len: int = 12) -> bool:
    """
    True iff ``quote`` appears in ``bag`` after whitespace normalization.

    Industry grounding rule: no decisive label without a span the retriever
    actually returned. Short quotes (< min_len) are rejected as too weak.
    """
    q = _norm_ws(quote)
    b = _norm_ws(bag)
    if len(q) < min_len or not b:
        return False
    if q in b:
        return True
    # Soft: allow minor punctuation drift (quotes, bold markers)
    q2 = re.sub(r"[`*\"'“”]+", "", q)
    b2 = re.sub(r"[`*\"'“”]+", "", b)
    return len(q2) >= min_len and q2 in b2



def bag_ce_min_score() -> float | None:
    """
    Dual-signal floor for bag force decisions (Neon: never ignore CE quality).

    Env VERIFY_NLI_BAG_CE_MIN (default -2.0). Set to "none" to disable the floor
    (legacy aggressive bag). When CE is available and score is below this floor,
    a grounded bag decision is treated as not decisive (abstain / no rank=0).
    """
    raw = os.environ.get("VERIFY_NLI_BAG_CE_MIN", "-2.0")
    if raw is None or str(raw).strip().lower() in ("", "none", "off"):
        return None
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return -2.0


def bag_ce_ok(nli: dict[str, Any] | None) -> bool:
    """True if bag may force a decisive label given CE on the NLI result."""
    floor = bag_ce_min_score()
    if floor is None:
        return True
    if not isinstance(nli, dict):
        return True
    if not nli.get("ce_available"):
        return True
    try:
        sc = float(nli["best_ce_score"]) if nli.get("best_ce_score") is not None else None
    except (TypeError, ValueError):
        sc = None
    if sc is None:
        return True
    return sc >= floor


def build_bag_text(
    evidence: Sequence[str] | None,
    *,
    nli: dict[str, Any] | None = None,
    max_chars: int | None = None,
) -> str:
    """
    Concatenate evidence passages for the bag prompt.

    Prefers full evidence strings; falls back to NLI per_premise texts.
    Dedupes near-identical heads. Caps total size.
    """
    cap = max_chars if max_chars is not None else _max_chars()
    parts: list[str] = []
    seen: set[str] = set()

    def _add(t: str) -> None:
        t = (t or "").strip()
        if not t:
            return
        key = _norm_ws(t)[:160].lower()
        if key in seen:
            return
        seen.add(key)
        parts.append(t)

    for e in evidence or []:
        _add(str(e))
    if nli:
        bp = nli.get("best_premise")
        if bp:
            _add(str(bp))
        for p in nli.get("per_premise") or []:
            if isinstance(p, dict):
                _add(str(p.get("premise") or ""))
            else:
                _add(str(p))
    bag = "\n\n---\n\n".join(parts)
    if len(bag) > cap:
        bag = bag[:cap] + "\n…"
    return bag


_PROMPT = """You verify claims strictly against EVIDENCE only. No outside knowledge.

Return ONE JSON object only (no markdown, no thinking), with keys:
  "decision": one of "supported", "contradicted", "not_in_evidence"
  "quote": a short verbatim substring copied from EVIDENCE that justifies the decision
           (empty string if not_in_evidence)
  "confidence": number from 0 to 1

Rules:
- supported: EVIDENCE clearly entails the CLAIM; quote must be copied from EVIDENCE.
- contradicted: EVIDENCE clearly rules the CLAIM out; quote must be copied from EVIDENCE.
- not_in_evidence: EVIDENCE is silent, only loosely related, or insufficient.
- Cross-language OK when the facts match (e.g. Dutch claim, English evidence).
- If unsure → not_in_evidence.
- Necessity / exclusivity claims (surface forms such as only / only if / always /
  never / must / required / "kan alleen" / "alleen als" / "uitsluitend" /
  "seulement si" / "nur wenn"): these assert that NO alternative path exists.
  If EVIDENCE describes ANY valid alternative, exception, or other mode where the
  claimed exclusive condition does not hold, decision MUST be "contradicted"
  with a verbatim quote of that counter-example — never "supported".
  One counter-example is enough to refute exclusivity.
- Do not invent support from topical overlap alone; prefer not_in_evidence
  over supported when the decisive condition is missing from EVIDENCE.
- CONTEXT (when provided) is the question or focus the CLAIM answers. Use it to
  scope relevance for ordinary claims: do not mark contradicted/supported using a
  quote about an unrelated topic. EXCEPTION for exclusivity claims: a counter-
  example from another mode/path/exception in EVIDENCE is valid and required for
  "contradicted"; CONTEXT must not block that.

EVIDENCE:
{evidence}

CONTEXT (tutor question / focus; may be empty):
{context}

CLAIM:
{claim}
"""


def _parse_json_decision(text: str) -> dict[str, Any]:
    """Extract decision/quote/confidence from model text."""
    raw = (text or "").strip()
    if not raw:
        return {
            "decision": "not_in_evidence",
            "quote": "",
            "confidence": 0.0,
            "raw": "",
        }
    # Prefer fenced or first {...}
    m = re.search(r"\{[^{}]*\}", raw, re.S)
    blob = m.group(0) if m else raw
    try:
        obj = json.loads(blob)
    except Exception:
        # Fallback: keyword line
        low = raw.lower()
        if re.search(r"\bcontradict", low) or re.search(r"\brefut", low):
            dec = "contradicted"
        elif re.search(r"\bsupport", low) or re.search(r"\bentail", low):
            dec = "supported"
        else:
            dec = "not_in_evidence"
        return {
            "decision": dec,
            "quote": "",
            "confidence": 0.4,
            "raw": raw[:200],
        }
    dec = str(obj.get("decision") or "").strip().lower().replace(" ", "_")
    # synonyms
    if dec in ("support", "entailment", "true", "yes"):
        dec = "supported"
    elif dec in ("contradiction", "refute", "refuted", "false", "no"):
        dec = "contradicted"
    elif dec in ("neutral", "unknown", "abstain", "not_in_doc", "insufficient"):
        dec = "not_in_evidence"
    if dec not in _DECISIONS:
        dec = "not_in_evidence"
    quote = str(obj.get("quote") or obj.get("evidence_quote") or "").strip()
    try:
        conf = float(obj.get("confidence") if obj.get("confidence") is not None else 0.6)
    except (TypeError, ValueError):
        conf = 0.6
    conf = max(0.0, min(1.0, conf))
    return {"decision": dec, "quote": quote, "confidence": conf, "raw": raw[:200]}


def _llm_decide(claim: str, bag: str, *, context: str = "") -> dict[str, Any]:
    """LLM bag decision via shared ``llm_client`` (think:false, JSON format)."""
    from llm_client import chat_json

    prompt = _PROMPT.format(
        evidence=(bag or "")[:_max_chars()],
        context=(context or "").strip()[:500] or "(none)",
        claim=(claim or "").strip()[:800],
    )
    res = chat_json(
        [
            {
                "role": "system",
                "content": (
                    "You output only a single JSON object with keys "
                    "decision, quote, confidence. No markdown."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        model=_ollama_model(),
        think=False,
        num_predict=256,
        temperature=0.0,
        timeout=120,
    )
    parsed = res.get("parsed")
    if isinstance(parsed, dict):
        out = {
            "decision": str(parsed.get("decision") or "not_in_evidence").lower(),
            "quote": str(parsed.get("quote") or ""),
            "confidence": float(parsed.get("confidence") or 0.0),
            "backend": "llm",
            "model": _ollama_model(),
            "raw": (res.get("content") or "")[:400],
        }
        return out
    # fallback parse raw content
    text = (res.get("content") or "").strip()
    if text:
        try:
            p2 = _parse_json_decision(text)
            p2["backend"] = "llm"
            p2["model"] = _ollama_model()
            return p2
        except Exception:
            pass
    return {
        "decision": "not_in_evidence",
        "quote": "",
        "confidence": 0.0,
        "backend": "llm_error",
        "raw": (res.get("error") or "")[:200],
    }



def decide(
    claim: str,
    evidence: Sequence[str] | None = None,
    *,
    nli: dict[str, Any] | None = None,
    context: str | None = None,
) -> dict[str, Any]:
    """
    Run bag verification. Returns decision dict; never raises.

    Keys: decision, quote, confidence, grounded (bool), backend, bag_chars

    context:
        Optional tutor question / active focus. Scopes relevance so a quote
        about another mode is not used to reject a claim about the current one.
    """
    claim = (claim or "").strip()
    bag = build_bag_text(evidence, nli=nli)
    if not claim or not bag:
        return {
            "decision": "not_in_evidence",
            "quote": "",
            "confidence": 0.0,
            "grounded": False,
            "backend": "skipped:empty",
            "bag_chars": len(bag),
        }
    if not enabled():
        return {
            "decision": "not_in_evidence",
            "quote": "",
            "confidence": 0.0,
            "grounded": False,
            "backend": "off",
            "bag_chars": len(bag),
        }
    parsed = _llm_decide(claim, bag, context=(context or ""))
    quote = str(parsed.get("quote") or "")
    grounded = quote_in_bag(quote, bag) if parsed.get("decision") in (
        "supported",
        "contradicted",
    ) else False
    # Ungrounded decisive → abstain
    decision = parsed.get("decision") or "not_in_evidence"
    if decision in ("supported", "contradicted") and not grounded:
        decision = "not_in_evidence"
        parsed = dict(parsed)
        parsed["ungrounded_blocked"] = True
    return {
        "decision": decision,
        "quote": quote,
        "confidence": float(parsed.get("confidence") or 0.0),
        "grounded": grounded,
        "backend": str(parsed.get("backend") or "llm"),
        "model": parsed.get("model"),
        "bag_chars": len(bag),
        "raw": parsed.get("raw"),
        "ungrounded_blocked": bool(parsed.get("ungrounded_blocked")),
    }


def apply_to_nli_result(
    claim: str,
    nli: dict[str, Any],
    *,
    evidence: Sequence[str] | None = None,
    context: str | None = None,
) -> dict[str, Any]:
    """
    Merge bag decision into an NLI result dict (same shape as score_claim_against_evidence).

    Policy (conservative, generic):
      - bag supported|contradicted + grounded quote + conf≥0.7 → force label
        even when the *sentence-NLI* CE rank is poor. The bag quote is the
        dual signal (verbatim span from the retrieved bag), independent of
        which sentence the cross-encoder ranked first.
      - bag not_in_evidence / ungrounded / low conf → do not force; if NLI was
        contradiction with bad CE, soften to neutral
      - optional ``context`` (tutor question) scopes the bag prompt so a quote
        about another mode is not used against the claim

    Never raises.
    """
    if not enabled() or not isinstance(nli, dict):
        return nli
    try:
        bag_res = decide(claim, evidence, nli=nli, context=context)
    except Exception as ex:
        logger.debug("evidence_bag apply failed: %s", ex)
        return nli

    out = dict(nli)
    out["evidence_bag"] = bag_res
    dec = bag_res.get("decision")
    grounded = bool(bag_res.get("grounded"))
    conf = float(bag_res.get("confidence") or 0.0)
    label = str(out.get("label") or "neutral")
    scores = dict(out.get("scores") or {})
    best_ce_rank = out.get("best_ce_rank")
    try:
        rank_i = int(best_ce_rank) if best_ce_rank is not None else None
    except (TypeError, ValueError):
        rank_i = None

    # Grounded bag with solid confidence is the dual signal (quote ∈ bag).
    # Sentence-level CE rank of a different premise must not veto it.
    #
    # Exclusivity asymmetry (generic, linguistic):
    #   - refuting exclusivity needs one grounded counter-example → slightly
    #     lower conf floor for contradicted (0.55)
    #   - affirming exclusivity is a strong claim → higher floor for supported (0.85)
    exclusive = is_exclusivity_claim(claim)
    if exclusive:
        conf_floor_contra = 0.55
        conf_floor_support = 0.85
    else:
        conf_floor_contra = 0.7
        conf_floor_support = 0.7

    bag_decisive_contra = (
        grounded and conf >= conf_floor_contra and dec == "contradicted"
    )
    bag_decisive_support = (
        grounded and conf >= conf_floor_support and dec == "supported"
    )

    if dec == "supported" and bag_decisive_support:
        out["label"] = "entailment"
        out["scores"] = {
            "entailment": max(0.7, conf),
            "neutral": 0.0,
            "contradiction": min(float(scores.get("contradiction") or 0.0), 0.2),
        }
        if bag_res.get("quote"):
            out["best_premise"] = str(bag_res["quote"])[:400]
        out["best_ce_rank"] = 0
        out["best_ce_score"] = max(float(out.get("best_ce_score") or -99), 0.0)
        out["evidence_bag_applied"] = True
        out["bag_overrides_ce"] = not bag_ce_ok(nli)
        out["exclusivity_claim"] = exclusive
        out["backend"] = f"{out.get('backend')}|bag:{bag_res.get('backend')}"
        return out

    if dec == "contradicted" and bag_decisive_contra:
        out["label"] = "contradiction"
        out["scores"] = {
            "entailment": min(float(scores.get("entailment") or 0.0), 0.2),
            "neutral": 0.0,
            "contradiction": max(0.75, conf),
        }
        if bag_res.get("quote"):
            out["best_premise"] = str(bag_res["quote"])[:400]
        out["best_ce_rank"] = 0
        out["best_ce_score"] = max(float(out.get("best_ce_score") or -99), 0.0)
        out["evidence_bag_applied"] = True
        out["bag_overrides_ce"] = not bag_ce_ok(nli)
        out["exclusivity_claim"] = exclusive
        out["exclusivity_force"] = exclusive
        out["backend"] = f"{out.get('backend')}|bag:{bag_res.get('backend')}"
        return out

    if dec in ("supported", "contradicted") and grounded and not (
        bag_decisive_contra or bag_decisive_support
    ):
        # Low-confidence grounded bag — record only, no force
        out["evidence_bag_low_conf"] = True
        out["evidence_bag_applied"] = False
        out["exclusivity_claim"] = exclusive

    # not_in_evidence, ungrounded, or weak bag: soften unsafe high-contra on weak CE
    contra = float(scores.get("contradiction") or 0.0)
    if label == "contradiction" and contra >= 0.7 and rank_i is not None and rank_i > 0:
        out["label"] = "neutral"
        out["scores"] = {
            "entailment": float(scores.get("entailment") or 0.0),
            "neutral": max(0.5, 1.0 - contra),
            "contradiction": min(contra, 0.4),
        }
        out["evidence_bag_softened"] = True
        out["evidence_bag_applied"] = False
        out["backend"] = f"{out.get('backend')}|bag:soften"
        return out

    return out


__all__ = [
    "enabled",
    "decide",
    "apply_to_nli_result",
    "quote_in_bag",
    "build_bag_text",
    "is_exclusivity_claim",
]
