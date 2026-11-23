"""
Claim verification capability (NLI) — separate from retrieval and from tutoring.

Public API (any agent)::

    from verify.api import check_claim, backend_available

    r = check_claim(claim_text, evidence_snippets_or_strings)
    # r.label:      entailment | contradiction | neutral
    # r.claim_hint: true | false | unverified

Retrieval lives in ``knowledge``. This package only answers:
*given these texts, is this claim supported, contradicted, or neither?*

Env
---
* ``VERIFY_NLI_MODEL`` — HF model id (default MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)
* ``VERIFY_NLI_ENTAIL_T`` / ``VERIFY_NLI_CONTRA_T`` — decision thresholds (default 0.45)
* ``TUTOR_NLI=0`` — tutor skips NLI post-check (core.py)
"""
from verify.api import ClaimResult, backend_available, check_claim

__all__ = [
    "ClaimResult",
    "check_claim",
    "backend_available",
]
