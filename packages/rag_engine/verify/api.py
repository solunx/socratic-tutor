"""
Stable claim-verification API — usable by the tutor and by other agents.

This module is the only contract other code should depend on for
"does this claim follow from that evidence?". No tutor/policy imports.

Typical use::

    from verify.api import check_claim, reconcile_llm_claim

    result = check_claim(
        "Bij EV Boost mag de auto laden zonder zon zolang de packs boven de reserve zitten",
        evidence=["EV Boost zonder import ontlaadt de packs tot de ingestelde rest. Alles boven die keep mag naar de auto."],
    )
    # result.label in {"entailment", "contradiction", "neutral"}
    # result.claim_hint in {"true", "false", "unverified"}

    # Optional: merge an LLM judge claim with the NLI result (option-1 policy)
    final = reconcile_llm_claim("false", result)
    # final["claim"] → "unverified" | "true" | "false"
    # final["applied"] → whether the NLI gate changed the LLM claim

Never raises: on missing backend or empty input → neutral / unverified.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from verify import nli


@dataclass
class ClaimResult:
    """Structured NLI outcome for one claim against evidence text(s)."""

    label: str  # entailment | contradiction | neutral
    claim_hint: str  # true | false | unverified  (tutor-judge mapping)
    scores: dict[str, float] = field(default_factory=dict)
    best_premise: str | None = None
    backend: str = "unavailable"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hint(label: str) -> str:
    if label == "entailment":
        return "true"
    if label == "contradiction":
        return "false"
    return "unverified"


def _normalize_evidence(evidence: Sequence[Any] | None) -> list[str]:
    """Accept plain strings or snippet dicts ({text: ...}) from knowledge packs."""
    out: list[str] = []
    for item in evidence or []:
        if isinstance(item, dict):
            t = item.get("text") or item.get("snippet") or item.get("content") or ""
            if t:
                out.append(str(t))
        elif item is not None:
            s = str(item).strip()
            if s:
                out.append(s)
    return out


def check_claim(
    claim: str,
    evidence: Sequence[Any] | None = None,
    *,
    max_premises: int = 6,
    context: str | None = None,
) -> ClaimResult:
    """
    Check whether `claim` is entailed / contradicted / neutral w.r.t. evidence.

    Parameters
    ----------
    claim:
        Learner (or agent) statement to verify.
    evidence:
        List of premise strings, or knowledge snippets with a ``text`` field.
    max_premises:
        Cap on how many evidence pieces to score (best-of aggregation).
    context:
        Optional tutor question / active focus for evidence-bag scoping.

    Returns
    -------
    ClaimResult
        Always a result object; never raises.
    """
    claim = (claim or "").strip()
    texts = _normalize_evidence(evidence)
    if not claim or not texts:
        return ClaimResult(
            label="neutral",
            claim_hint="unverified",
            scores={"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0},
            backend="skipped:empty",
        )

    raw = nli.score_claim_against_evidence(claim, texts, max_premises=max_premises)
    # Optional evidence-bag stage (LLM + verbatim quote). Generic; off by default.
    try:
        from verify import evidence_bag as _ebag
        if _ebag.enabled():
            raw = _ebag.apply_to_nli_result(
                claim, raw, evidence=texts, context=context,
            )
    except Exception:
        pass
    label = str(raw.get("label") or "neutral")
    if label not in ("entailment", "contradiction", "neutral"):
        label = "neutral"
    return ClaimResult(
        label=label,
        claim_hint=_hint(label),
        scores=dict(raw.get("scores") or {}),
        best_premise=raw.get("best_premise"),
        backend=str(raw.get("backend") or "unknown"),
        detail={
            "per_premise": raw.get("per_premise") or [],
            "best_ce_rank": raw.get("best_ce_rank"),
            "dual_path": bool(raw.get("dual_path")),
            "refute_query": raw.get("refute_query"),
            "best_ce_score": raw.get("best_ce_score"),
            "ce_available": bool(raw.get("ce_available")),
            "sentence_reranked": bool(raw.get("sentence_reranked")),
            "evidence_bag": raw.get("evidence_bag"),
            "evidence_bag_applied": bool(raw.get("evidence_bag_applied")),
        },
    )


def high_contra_threshold() -> float:
    """
    Confidence above which a contradiction is allowed to override weak
    premise alignment (and fill/force claim=false).

    Env (first match wins):
      VERIFY_NLI_HIGH_CONTRA  (preferred, agent-agnostic)
      TUTOR_NLI_HIGH_CONTRA   (legacy tutor alias)
    Default 0.75 — well above the model's decision threshold (~0.45).
    """
    for key in ("VERIFY_NLI_HIGH_CONTRA", "TUTOR_NLI_HIGH_CONTRA"):
        raw = os.environ.get(key)
        if raw is not None and str(raw).strip() != "":
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass
    return 0.75


def ce_max_rank_threshold() -> int:
    """
    Dual-signal gate: max CE rank (0-based) allowed to force/fill false.

    Rank 0 = most relevant premise after cross-encoder sentence rank.
    Default 0 — only the top CE sentence may drive high-contra overrides.
    Set VERIFY_NLI_CE_MAX_RANK=1 to allow top-2, etc.
    Set to a large number (e.g. 99) to disable the rank gate.

    With multi-premise mode (see ``multi_premise_enabled``), this bound
    applies to *any* high-contra premise, not only the global NLI-best.
    """
    raw = os.environ.get("VERIFY_NLI_CE_MAX_RANK", "0")
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return 0


def multi_premise_enabled() -> bool:
    """
    When True, force/fill-false may use *any* high-contra premise that
    also clears the CE quality filter (rank and/or score), not only the
    global argmax-C premise.

    FEVER-style multi-evidence: several candidates are scored; any one
    that is both decisive (NLI) and relevant (CE) is enough.

    Env: VERIFY_NLI_MULTI_PREMISE=1|true|yes|on
    Default: off (backward compatible single-best + rank gate).
    """
    raw = os.environ.get("VERIFY_NLI_MULTI_PREMISE", "0")
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def ce_min_score_threshold() -> float | None:
    """
    Optional CE score floor for dual-signal (multi-premise or single-best).

    When set, a premise may clear the CE filter via score even if its
    rank is beyond ``ce_max_rank_threshold``:
      ce_ok if rank ≤ max_rank OR ce_score ≥ this value.

    Env: VERIFY_NLI_CE_MIN_SCORE (float). Unset → None (rank-only filter).
    Example: -2.5 to accept moderately negative BGE scores in top-ish ranks.
    """
    raw = os.environ.get("VERIFY_NLI_CE_MIN_SCORE")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _ce_quality_ok(
    *,
    ce_rank: int | None,
    ce_score: float | None,
    ce_available: bool,
    max_rank: int,
    min_score: float | None,
) -> bool:
    """Whether a single premise clears the CE relevance filter."""
    if not ce_available:
        return True  # no CE signal → do not block on rank/score
    rank_ok = ce_rank is not None and ce_rank <= max_rank
    score_ok = (
        min_score is not None
        and ce_score is not None
        and float(ce_score) >= float(min_score)
    )
    if min_score is None:
        # Rank-only mode (legacy): missing rank → fail closed when CE ran
        return bool(rank_ok)
    # Rank OR score
    return bool(rank_ok or score_ok)


def _scan_multi_premise_hits(
    per_premise: list[Any],
    *,
    thr: float,
    max_rank: int,
    min_score: float | None,
    ce_available: bool,
) -> list[dict[str, Any]]:
    """
    Return high-contra premises that also clear the CE quality filter.
    Used only when multi_premise_enabled().
    """
    hits: list[dict[str, Any]] = []
    for p in per_premise or []:
        if not isinstance(p, dict):
            continue
        sc = p.get("scores") or {}
        try:
            c = float(sc.get("contradiction") or 0.0)
        except (TypeError, ValueError):
            c = 0.0
        if c < thr:
            continue
        rank = p.get("ce_rank")
        try:
            rank_i = int(rank) if rank is not None else None
        except (TypeError, ValueError):
            rank_i = None
        raw_sc = p.get("ce_score")
        try:
            sc_f = float(raw_sc) if raw_sc is not None else None
        except (TypeError, ValueError):
            sc_f = None
        if not _ce_quality_ok(
            ce_rank=rank_i,
            ce_score=sc_f,
            ce_available=ce_available,
            max_rank=max_rank,
            min_score=min_score,
        ):
            continue
        hits.append({
            "ce_rank": rank_i,
            "ce_score": sc_f,
            "contra": round(c, 4),
            "premise": (str(p.get("premise") or ""))[:160],
        })
    hits.sort(
        key=lambda x: (
            x["ce_rank"] is None,
            x["ce_rank"] if x["ce_rank"] is not None else 999,
            -(x["ce_score"] if x["ce_score"] is not None else -1e9),
        )
    )
    return hits


def reconcile_llm_claim(
    llm_claim: str | None,
    nli_result: ClaimResult,
    *,
    premise_aligned: bool = True,
    high_contra: float | None = None,
    claim_text: str | None = None,
) -> dict[str, Any]:
    """
    Option-1 policy: merge an LLM judge claim with a modular NLI result.

    Industry pattern (FEVER / RAG guardrails — dual-signal, conservative):
      - LLM claim=false + NLI entailment|neutral → unverified
      - LLM claim=true|unverified + NLI *high-conf* contradiction → false
        **only when** the contradicting evidence clears the CE filter
      - LLM claim=unverified + NLI entailment → true **only when** CE-ok
      - LLM claim=true + NLI entailment without CE-ok → unverified (abstain)
      - Otherwise leave the LLM claim unchanged (abstain)

    Exclusivity asymmetry (generic, linguistic — ``is_exclusivity_claim``):
      Claims of the form "X only if/when/with Y" / "kan alleen" / "nur wenn"
      assert that no alternative path exists. One grounded counter-example
      refutes them. Therefore:
        - bag-applied contradiction always forces false (CE rank already
          rewritten to 0 by the bag stage; treat as dual-signal pass)
        - sentence-NLI contradiction ≥ 0.55 may force false even when CE
          rank is poor (support-query CE often ranks the exclusive
          condition, not the alternative path)
        - never **keep** exclusivity as true unless bag decision is grounded
          ``supported`` at high confidence — sentence-NLI entailment of the
          named condition Y is not enough (sources often list alternatives)

    Dual signal = NLI contradiction confidence × CE relevance
    (or bag quote as dual signal when evidence_bag_applied).

    CE filter modes
    ---------------
    *Default (single-best)*: only the global NLI-best premise's
    ``best_ce_rank`` is checked against ``VERIFY_NLI_CE_MAX_RANK``.

    *Multi-premise* (``VERIFY_NLI_MULTI_PREMISE=1``): any premise with
    contradiction ≥ threshold that also clears rank and/or optional
    ``VERIFY_NLI_CE_MIN_SCORE`` may force/fill false. Aligns with
    multi-evidence FEVER pipelines; no lexical heuristics.

    Parameters
    ----------
    llm_claim:
        Normalised claim from an LLM judge: "true" | "false" | "unverified"
        (or None / "").
    nli_result:
        Output of ``check_claim``.
    premise_aligned:
        True when the verification pipeline selected a premise.
        When False, decisive NLI labels are ignored (abstain).
    high_contra:
        Override for the high-confidence threshold. None → env / default.

    Returns
    -------
    dict with at least:
      applied, claim, reason, label, scores, high_contra, contra_score,
      premise_aligned, prior_claim, best_ce_rank, ce_ok, multi_premise,
      multi_premise_hits, downgraded (optional)
    Never raises.
    """
    thr = high_contra_threshold() if high_contra is None else float(high_contra)
    max_rank = ce_max_rank_threshold()
    min_score = ce_min_score_threshold()
    multi = multi_premise_enabled()
    llm = (llm_claim or "").strip().lower() or None
    if llm not in ("true", "false", "unverified"):
        llm = None

    label = nli_result.label if nli_result else "neutral"
    if label not in ("entailment", "contradiction", "neutral"):
        label = "neutral"
    scores = dict((nli_result.scores if nli_result else None) or {})
    detail = dict((nli_result.detail if nli_result else None) or {})
    contra_score = float(scores.get("contradiction") or 0.0)
    is_high_contra = label == "contradiction" and contra_score >= thr

    # Exclusivity surface form (linguistic, multi-lingual) — optional claim_text
    exclusive = False
    try:
        from verify.evidence_bag import is_exclusivity_claim
        exclusive = bool(claim_text and is_exclusivity_claim(claim_text))
    except Exception:
        exclusive = False

    bag_applied = bool(detail.get("evidence_bag_applied"))
    bag_info = detail.get("evidence_bag") if isinstance(detail.get("evidence_bag"), dict) else {}
    bag_decision = str(bag_info.get("decision") or "").lower()
    bag_grounded = bool(bag_info.get("grounded"))
    try:
        bag_conf = float(bag_info.get("confidence") or 0.0)
    except (TypeError, ValueError):
        bag_conf = 0.0

    # Dual signal: CE quality of the NLI-selected best premise (default),
    # or any high-contra premise under multi-premise mode.
    best_ce_rank = detail.get("best_ce_rank")
    try:
        best_ce_rank_i = int(best_ce_rank) if best_ce_rank is not None else None
    except (TypeError, ValueError):
        best_ce_rank_i = None
    best_ce_score = detail.get("best_ce_score")
    try:
        best_ce_score_f = float(best_ce_score) if best_ce_score is not None else None
    except (TypeError, ValueError):
        best_ce_score_f = None
    ce_available = bool(detail.get("ce_available"))

    multi_hits: list[dict[str, Any]] = []
    if multi:
        multi_hits = _scan_multi_premise_hits(
            list(detail.get("per_premise") or []),
            thr=thr,
            max_rank=max_rank,
            min_score=min_score,
            ce_available=ce_available,
        )
        # Any CE-qualified high-contra premise is enough (FEVER multi-evidence).
        if multi_hits:
            is_high_contra = True
            # Prefer reporting the best-ranked hit's scores when global argmax
            # was a different, lower-ranked premise.
            top_hit = multi_hits[0]
            if top_hit.get("contra") is not None:
                contra_score = max(contra_score, float(top_hit["contra"]))
        if not ce_available:
            ce_ok = True
        else:
            ce_ok = bool(multi_hits)
    else:
        ce_ok = _ce_quality_ok(
            ce_rank=best_ce_rank_i,
            ce_score=best_ce_score_f,
            ce_available=ce_available,
            max_rank=max_rank,
            min_score=min_score,
        )

    # Bag dual-signal: grounded applied contradiction already rewrote CE rank to 0
    # in evidence_bag.apply_to_nli_result — always treat as CE-ok for force-false.
    if bag_applied and label == "contradiction":
        is_high_contra = True
        ce_ok = True
        contra_score = max(contra_score, 0.75)

    # Exclusivity: one counter-example is enough; support-query CE often ranks
    # the exclusive condition, not the alternative path → relax CE gate.
    if exclusive and label == "contradiction" and contra_score >= 0.55:
        is_high_contra = True
        ce_ok = True
    if exclusive and bag_decision == "contradicted" and bag_grounded and bag_conf >= 0.5:
        is_high_contra = True
        ce_ok = True
        label = "contradiction"
        contra_score = max(contra_score, bag_conf, 0.75)

    info: dict[str, Any] = {
        "applied": False,
        "label": label,
        "claim_hint": _hint(label),
        "scores": scores,
        "backend": (nli_result.backend if nli_result else "unavailable"),
        "best_premise": (
            (nli_result.best_premise[:200] if nli_result and nli_result.best_premise else None)
        ),
        "contra_score": contra_score,
        "high_contra": is_high_contra,
        "premise_aligned": bool(premise_aligned),
        "best_ce_rank": best_ce_rank_i,
        "best_ce_score": best_ce_score_f,
        "ce_available": ce_available,
        "ce_ok": ce_ok,
        "ce_max_rank": max_rank,
        "ce_min_score": min_score,
        "multi_premise": multi,
        "multi_premise_hits": multi_hits[:5],
        "prior_claim": llm,
        "claim": llm,
        "evidence_bag": detail.get("evidence_bag"),
        "evidence_bag_applied": bag_applied,
        "exclusivity_claim": exclusive,
        "detail": detail,
    }

    if not nli_result or str(nli_result.backend).startswith(("unavailable", "skipped")):
        info["reason"] = "nli_backend_unavailable"
        return info

    # Exclusivity + bag contradiction: never block on premise_aligned —
    # the grounded quote *is* the alignment signal.
    if label in ("entailment", "contradiction") and not premise_aligned:
        if not (exclusive and bag_applied and label == "contradiction"):
            info["reason"] = "nli_premise_misaligned"
            info["label_raw"] = label
            return info

    new_claim = llm
    downgraded = False

    # Effective contradiction for the gate: global label or multi-evidence hit
    # or exclusivity bag dual-signal.
    gate_contra = (
        (label == "contradiction")
        or (multi and bool(multi_hits) and is_high_contra)
        or (exclusive and is_high_contra and label == "contradiction")
    )

    if llm == "false" and label in ("entailment", "neutral"):
        # Exclusivity: do not soft-block false when bag already contradicted
        if exclusive and bag_decision == "contradicted" and bag_grounded:
            new_claim = "false"
            info["reason"] = "exclusivity_bag_keeps_false"
        else:
            new_claim = "unverified"
            downgraded = True
            info["reason"] = "nli_blocks_false_reject"
    elif llm == "true" and gate_contra and is_high_contra:
        if ce_ok:
            new_claim = "false"
            info["reason"] = (
                "exclusivity_forces_false"
                if exclusive
                else (
                    "nli_forces_false_multi" if multi and multi_hits else "nli_forces_false"
                )
            )
        else:
            info["reason"] = (
                "nli_ce_rank_blocks_force_multi" if multi else "nli_ce_rank_blocks_force"
            )
    elif llm in ("unverified", None) and gate_contra and is_high_contra:
        if ce_ok:
            new_claim = "false"
            info["reason"] = (
                "exclusivity_fills_false"
                if exclusive
                else (
                    "nli_high_contra_fills_false_multi"
                    if multi and multi_hits
                    else "nli_high_contra_fills_false"
                )
            )
        else:
            info["reason"] = (
                "nli_ce_rank_blocks_fill_multi" if multi else "nli_ce_rank_blocks_fill"
            )
    elif llm in ("unverified", None) and label == "entailment":
        # Live = gold: never promote to true without CE-relevant support.
        # Exclusivity: never fill true unless bag grounded-supported (strong claim).
        bag_supports = (
            bag_decision == "supported" and bag_grounded and bag_conf >= 0.85
        )
        if exclusive and not bag_supports:
            info["reason"] = "exclusivity_blocks_fill_true"
        elif ce_ok:
            new_claim = "true"
            info["reason"] = "nli_fills_true"
        else:
            info["reason"] = "nli_ce_blocks_fill_true"
    elif llm == "true" and exclusive:
        # Strong claim asymmetry (generic): exclusivity asserts NO alternative path.
        # - Grounded bag contradiction → force false (one counter-example is enough)
        # - Otherwise NEVER keep true without grounded bag support at high conf
        #   (sentence-NLI often "entails" the named condition Y while missing alternatives)
        bag_supports = (
            bag_decision == "supported" and bag_grounded and bag_conf >= 0.85
        )
        bag_refutes = (
            bag_decision == "contradicted" and bag_grounded and bag_conf >= 0.55
        )
        if bag_refutes or (gate_contra and is_high_contra and ce_ok):
            new_claim = "false"
            info["reason"] = (
                "exclusivity_bag_forces_false" if bag_refutes else "exclusivity_forces_false"
            )
        elif not bag_supports:
            new_claim = "unverified"
            downgraded = True
            info["reason"] = "exclusivity_blocks_keep_true"
        # else: bag_supports → keep true
    elif llm == "true" and label == "entailment" and not ce_ok:
        # Judge said true but NLI support is CE-irrelevant → abstain
        new_claim = "unverified"
        downgraded = True
        info["reason"] = "nli_ce_blocks_keep_true"
    elif llm == "true" and label == "neutral" and ce_available and not ce_ok:
        # Optional soft: no CE-grounded signal under a true prior → abstain
        # Only when CE ran and failed quality (not when CE off).
        new_claim = "unverified"
        downgraded = True
        info["reason"] = "nli_ce_blocks_true_on_neutral"

    if new_claim != llm:
        info["applied"] = True
        info["claim"] = new_claim
        info["downgraded"] = downgraded
    else:
        info["claim"] = llm
        if "reason" not in info:
            info["reason"] = "nli_no_change"

    return info


def backend_available() -> bool:
    """Whether the NLI model stack can run on this machine."""
    return nli.available()


def check_claims(
    claims: Sequence[str],
    evidence: Sequence[Any] | None = None,
    *,
    max_premises: int = 6,
) -> list[ClaimResult]:
    """Run ``check_claim`` on each atomic claim (same evidence pack)."""
    out: list[ClaimResult] = []
    for c in claims or []:
        t = str(c or "").strip()
        if not t:
            continue
        out.append(check_claim(t, evidence, max_premises=max_premises))
    return out


def reconcile_atomic_claims(
    llm_claim: str | None,
    claim_texts: Sequence[str],
    evidence: Sequence[Any] | None = None,
    *,
    max_premises: int = 6,
    high_contra: float | None = None,
    context: str | None = None,
) -> dict[str, Any]:
    """
    FActScore-style path: verify each atomic claim, then aggregate.

    Aggregation (conservative, document-agnostic):
      - If any atomic reconcile forces/fills ``false`` → overall ``false``
      - Else if prior was ``true`` and any exclusivity atom fails to stay
        ``true`` (blocked keep-true / forced false already handled above)
        → overall ``unverified`` (strong-claim asymmetry; generic linguistic)
      - Else if prior was ``unverified``/None and any fills ``true`` → ``true``
      - Else leave prior claim unchanged

    context:
        Optional tutor question passed into evidence-bag for each atomic.

    Returns a reconcile-like dict plus ``atomic`` detail list.
    """
    texts = [str(c).strip() for c in (claim_texts or []) if str(c).strip()]
    if not texts:
        return {
            "applied": False,
            "claim": (llm_claim or "").strip().lower() or None,
            "reason": "no_atomic_claims",
            "atomic": [],
            "n_atomic": 0,
        }

    prior = (llm_claim or "").strip().lower() or None
    if prior not in ("true", "false", "unverified"):
        prior = None

    atom_infos: list[dict[str, Any]] = []
    any_false = False
    any_true_fill = False
    decisive_false: dict[str, Any] | None = None
    # Exclusivity asymmetry (generic): a strong "only if / can only" claim that
    # fails to stay true on any atomic must not leave the overall prior=true.
    # Without this, single-claim reconcile correctly downgrades the atom to
    # unverified while aggregation silently kept overall true (phase-27 leak).
    any_exclusive = False
    any_exclusive_not_true = False
    decisive_exclusive_block: dict[str, Any] | None = None

    for t in texts:
        result = check_claim(
            t, evidence, max_premises=max_premises, context=context,
        )
        premise_ok = bool(result.best_premise)
        info = reconcile_llm_claim(
            prior,
            result,
            premise_aligned=premise_ok,
            high_contra=high_contra,
            claim_text=t,
        )
        info["atomic_text"] = t[:200]
        info["aligned_evidence"] = premise_ok
        atom_infos.append(info)
        if info.get("applied") and info.get("claim") == "false":
            any_false = True
            if decisive_false is None:
                decisive_false = info
        if (
            info.get("applied")
            and info.get("claim") == "true"
            and prior in ("unverified", None)
        ):
            any_true_fill = True
        if info.get("exclusivity_claim"):
            any_exclusive = True
            if info.get("claim") != "true":
                any_exclusive_not_true = True
                if decisive_exclusive_block is None:
                    decisive_exclusive_block = info

    out: dict[str, Any] = {
        "applied": False,
        "claim": prior,
        "reason": "nli_no_change",
        "atomic": atom_infos,
        "n_atomic": len(atom_infos),
        "multi_premise": multi_premise_enabled(),
    }

    if any_false and decisive_false is not None:
        out["applied"] = True
        out["claim"] = "false"
        out["reason"] = "atomic_any_false"
        out["label"] = decisive_false.get("label")
        out["scores"] = decisive_false.get("scores")
        out["best_premise"] = decisive_false.get("best_premise")
        out["contra_score"] = decisive_false.get("contra_score")
        out["high_contra"] = decisive_false.get("high_contra")
        out["ce_ok"] = decisive_false.get("ce_ok")
        out["best_ce_rank"] = decisive_false.get("best_ce_rank")
        out["backend"] = decisive_false.get("backend")
        out["exclusivity_claim"] = bool(decisive_false.get("exclusivity_claim"))
        out["premise_aligned"] = bool(
            decisive_false.get("aligned_evidence") or decisive_false.get("premise_aligned")
        )
        out["aligned_evidence"] = out["premise_aligned"]
        return out

    # Strong-claim asymmetry: prior=true + any exclusivity atom that did not
    # stay true → overall unverified (never keep true without grounded support).
    # any_false already returned above, so remaining non-true atoms are unverified.
    if prior == "true" and any_exclusive and any_exclusive_not_true:
        out["applied"] = True
        out["claim"] = "unverified"
        out["reason"] = "atomic_exclusivity_blocks_keep_true"
        out["exclusivity_claim"] = True
        out["downgraded"] = True
        src = decisive_exclusive_block or {}
        out["label"] = src.get("label")
        out["scores"] = src.get("scores")
        out["best_premise"] = src.get("best_premise")
        out["backend"] = src.get("backend")
        out["premise_aligned"] = bool(
            src.get("aligned_evidence") or src.get("premise_aligned")
        )
        out["aligned_evidence"] = out["premise_aligned"]
        return out

    if any_true_fill and prior in ("unverified", None):
        out["applied"] = True
        out["claim"] = "true"
        out["reason"] = "atomic_fill_true"
        for a in atom_infos:
            if a.get("applied") and a.get("claim") == "true":
                out["premise_aligned"] = bool(
                    a.get("aligned_evidence") or a.get("premise_aligned")
                )
                out["aligned_evidence"] = out["premise_aligned"]
                out["best_premise"] = a.get("best_premise")
                out["label"] = a.get("label")
                out["scores"] = a.get("scores")
                out["backend"] = a.get("backend")
                break
        return out

    out["premise_aligned"] = any(
        a.get("aligned_evidence") or a.get("premise_aligned") for a in atom_infos
    )
    out["aligned_evidence"] = out["premise_aligned"]
    return out


__all__ = [
    "ClaimResult",
    "check_claim",
    "check_claims",
    "reconcile_llm_claim",
    "reconcile_atomic_claims",
    "high_contra_threshold",
    "ce_max_rank_threshold",
    "ce_min_score_threshold",
    "multi_premise_enabled",
    "backend_available",
]
