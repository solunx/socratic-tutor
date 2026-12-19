"""Option A: claim-split judge rubric + Python aggregate (domain-agnostic)."""
from __future__ import annotations

import core


def test_aggregate_supported_only():
    d = core._aggregate_atomic_claims({
        "claims": [{"text": "packs may discharge to the car", "label": "supported", "support": "packs discharge to the car"}],
        "responsive": "yes",
    })
    assert d["claim"] == "true"
    assert "packs discharge" in (d.get("support") or "")


def test_aggregate_any_contradict_wins():
    d = core._aggregate_atomic_claims({
        "claims": [
            {"text": "ok part", "label": "supported", "support": "ok part is true"},
            {"text": "bad part", "label": "contradicts", "support": "bad part is false"},
        ],
    })
    assert d["claim"] == "false"
    assert "bad part is false" in (d.get("support") or "")


def test_aggregate_all_not_supported():
    d = core._aggregate_atomic_claims({
        "claims": [
            {"text": "x", "label": "not_supported"},
            {"text": "y", "label": "unsupported"},  # alias
        ],
    })
    assert d["claim"] == "unverified"


def test_aggregate_aliases_entailment_contradiction():
    assert core._aggregate_atomic_claims(
        {"claims": [{"text": "a", "label": "entailment", "support": "src a"}]}
    )["claim"] == "true"
    assert core._aggregate_atomic_claims(
        {"claims": [{"text": "a", "label": "contradiction", "support": "src not a"}]}
    )["claim"] == "false"


def test_aggregate_empty_or_missing_leaves_claim():
    d = {"claim": "true", "responsive": "yes"}
    assert core._aggregate_atomic_claims(d)["claim"] == "true"
    assert core._aggregate_atomic_claims({"claims": []}).get("claim") is None
    assert core._aggregate_atomic_claims({"claims": "bad"}).get("claim") is None


def test_aggregate_does_not_overwrite_existing_support():
    d = core._aggregate_atomic_claims({
        "claims": [{"text": "a", "label": "supported", "support": "from claim"}],
        "support": "already set top-level",
    })
    assert d["support"] == "already set top-level"


def test_derive_verdict_still_works_after_aggregate():
    d = core._aggregate_atomic_claims({
        "claims": [{"text": "a", "label": "supported", "support": "evidence for a is here"}],
        "responsive": "yes",
    })
    assert core._derive_verdict(d) == "correct"
    d2 = core._aggregate_atomic_claims({
        "claims": [{"text": "a", "label": "contradicts", "support": "evidence against a is here"}],
        "responsive": "yes",
    })
    assert core._derive_verdict(d2) == "incorrect"


def test_judge_rules_require_claim_split_and_paraphrase():
    rules = core._JUDGE_RULES
    assert "ATOMIC CLAIMS" in rules
    assert "PARAPHRASE COUNTS" in rules
    assert "directly implies" in rules.lower() or "DIRECTLY IMPLIES" in rules
    assert "Do not use general knowledge" in rules or "do not use general knowledge" in rules.lower()
    # schemas mention claims list
    assert "claims" in core._JUDGE_SYSTEM
    assert "claims" in core._JUDGE_SYSTEM_COT
