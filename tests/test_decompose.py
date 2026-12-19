"""Unit tests for verify.decompose — no GPU, no models."""
from __future__ import annotations

from verify.decompose import claims_from_judge, decompose_claims


def test_single_fact_passthrough():
    r = decompose_claims("EV Boost mag pack-energie naar de auto sturen zonder zon.")
    assert len(r.checkable_texts) == 1
    assert "pack" in r.checkable_texts[0].lower() or "Boost" in r.checkable_texts[0]


def test_skips_question_and_hedge():
    r = decompose_claims("Mag de auto laden zonder zon? Ik weet het niet.")
    assert r.checkable_texts == []
    reasons = {s.reason for s in r.skipped}
    assert "question" in reasons or "hedge_only" in reasons


def test_skips_meta_discourse():
    r = decompose_claims(
        "Je blijft op de 300 W vraag hangen terwijl ik over de stilstaande auto praat."
    )
    assert r.checkable_texts == [] or all(
        "300" not in c or "stilstaande" in c for c in r.checkable_texts
    )
    assert any(s.reason == "meta" for s in r.skipped) or r.source == "empty"


def test_splits_compound_contrast():
    r = decompose_claims(
        "Dit is EV Boost, geen Eco. In Boost geldt geen 6A-startdrempel op zon."
    )
    # At least one checkable fact; ideally two
    assert len(r.checkable_texts) >= 1
    joined = " ".join(r.checkable_texts).lower()
    assert "boost" in joined or "6a" in joined or "eco" in joined


def test_strips_trailing_uncertainty():
    r = decompose_claims(
        "EV Boost heeft te maken met batterijen leegtrekken naar de auto — daar ben ik nog onzeker over."
    )
    assert len(r.checkable_texts) >= 1
    assert "onzeker" not in r.checkable_texts[0].lower()


def test_prior_atoms_from_judge_preferred():
    r = decompose_claims(
        "long utterance that would split differently",
        prior_atoms=["Boost ontlaadt de packs tot de reserve.", "Eco stuurt op de zon."],
    )
    assert r.source == "judge"
    assert len(r.checkable_texts) == 2


def test_claims_from_judge_dict():
    d = {
        "claims": [
            {"text": "A stilstaande auto start niet onder 6 A", "label": "supported"},
            {"text": "", "label": "not_supported"},
        ]
    }
    xs = claims_from_judge(d)
    assert len(xs) == 1
    assert "6 A" in xs[0]


def test_max_claims_cap():
    text = (
        "Fact one about solar power is clear. "
        "Fact two about battery reserve is clear. "
        "Fact three about grid import is clear. "
        "Fact four about the phone latch is clear."
    )
    r = decompose_claims(text, max_claims=2)
    assert len(r.checkable_texts) <= 2
