"""
Claim verification capability (NLI) — separate from retrieval and from tutoring.

Public API (any agent / RAG pipeline)::

    from verify.api import check_claim, reconcile_llm_claim, backend_available
    from verify.decompose import decompose_claims

    atoms = decompose_claims(learner_text).checkable_texts
    r = check_claim(atoms[0], evidence_snippets_or_strings)
    # r.label:      entailment | contradiction | neutral
    # r.claim_hint: true | false | unverified

    final = reconcile_llm_claim(llm_claim, r)   # option-1 hard-gate
    # final["claim"] → true | false | unverified

Retrieval lives in ``knowledge``. This package only answers:
*given these texts, is this claim supported, contradicted, or neither?*
and (optionally) merges that with an upstream LLM judge.

Env
---
* ``VERIFY_NLI_MODEL`` — HF model id (default MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)
* ``VERIFY_NLI_ENTAIL_T`` / ``VERIFY_NLI_CONTRA_T`` — decision thresholds (default 0.45)
* ``VERIFY_NLI_HIGH_CONTRA`` — high-confidence contradiction override (default 0.75)
* ``VERIFY_NLI_CE_MAX_RANK`` — dual-signal: max CE rank allowed to force/fill false (default 0 = top-1 only)
* ``VERIFY_NLI_MULTI_PREMISE`` — if set, any high-contra premise clearing CE rank/score may force/fill (default **off**)
* ``VERIFY_NLI_CE_MIN_SCORE`` — optional CE score floor (with multi-premise or single-best)
* ``VERIFY_NLI_ATOMIC`` — run NLI per atomic claim (default **on**); set 0 for whole-utterance only
* ``TUTOR_NLI=0`` — tutor skips NLI post-check (core.py)
* ``TUTOR_NLI_HIGH_CONTRA`` — legacy alias for VERIFY_NLI_HIGH_CONTRA

Safe production defaults (no document-specific tuning)::

    TUTOR_NLI=1
    TUTOR_NLI_HIGH_CONTRA=0.75
    VERIFY_NLI_CE_MAX_RANK=0
    VERIFY_NLI_MULTI_PREMISE=0
    VERIFY_NLI_ATOMIC=1
"""
from verify.api import (
    ClaimResult,
    backend_available,
    ce_max_rank_threshold,
    ce_min_score_threshold,
    check_claim,
    check_claims,
    high_contra_threshold,
    multi_premise_enabled,
    reconcile_atomic_claims,
    reconcile_llm_claim,
)
from verify.decompose import claims_from_judge, decompose_claims

__all__ = [
    "ClaimResult",
    "check_claim",
    "check_claims",
    "reconcile_llm_claim",
    "reconcile_atomic_claims",
    "high_contra_threshold",
    "dual_path_enabled",
    "ce_max_rank_threshold",
    "ce_min_score_threshold",
    "multi_premise_enabled",
    "backend_available",
    "decompose_claims",
    "claims_from_judge",
]

from verify.nli import dual_path_enabled  # noqa: E402,F401
