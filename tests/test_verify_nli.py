"""Unit tests for the modular verify/NLI API (no GPU / no model download required)."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from verify.api import (
    ClaimResult,
    backend_available,
    check_claim,
    high_contra_threshold,
    reconcile_llm_claim,
)
from verify import nli


def test_empty_claim_is_neutral():
    r = check_claim("", evidence=["some evidence text here"])
    assert r.label == "neutral"
    assert r.claim_hint == "unverified"
    assert r.backend.startswith("skipped")


def test_empty_evidence_is_neutral():
    r = check_claim("a claim about something", evidence=[])
    assert r.label == "neutral"
    assert r.claim_hint == "unverified"


def test_snippet_dicts_accepted():
    """Knowledge pack shape: list of {text: ...}."""
    with patch.object(nli, "score_claim_against_evidence") as mock:
        mock.return_value = {
            "label": "entailment",
            "scores": {"entailment": 0.8, "neutral": 0.1, "contradiction": 0.1},
            "best_premise": "packs above reserve",
            "per_premise": [],
            "backend": "mock",
        }
        r = check_claim(
            "auto mag laden boven reserve",
            evidence=[{"text": "Alles boven die keep mag naar de auto.", "source": "local:x"}],
        )
    assert r.label == "entailment"
    assert r.claim_hint == "true"
    mock.assert_called_once()
    args, _kwargs = mock.call_args
    assert "Alles boven die keep" in args[1][0]


def test_label_mapping_contradiction():
    with patch.object(nli, "score_claim_against_evidence") as mock:
        mock.return_value = {
            "label": "contradiction",
            "scores": {"entailment": 0.1, "neutral": 0.1, "contradiction": 0.8},
            "best_premise": "zonder import ontlaadt",
            "per_premise": [],
            "backend": "mock",
        }
        r = check_claim("Boost kan alleen met zon", evidence=["EV Boost zonder import ontlaadt de packs"])
    assert r.label == "contradiction"
    assert r.claim_hint == "false"
    assert r.to_dict()["claim_hint"] == "false"


def test_label_from_scores_thresholds():
    assert nli.label_from_scores({"entailment": 0.7, "neutral": 0.2, "contradiction": 0.1}) == "entailment"
    assert nli.label_from_scores({"entailment": 0.1, "neutral": 0.2, "contradiction": 0.7}) == "contradiction"
    assert nli.label_from_scores({"entailment": 0.3, "neutral": 0.5, "contradiction": 0.2}) == "neutral"


def test_sentence_units_splits_mixed_passage():
    """Mixed-regime chunk must become multiple NLI premises."""
    text = (
        "EV Boost zonder import ontlaadt de packs tot de ingestelde rest. "
        "Eco stuurt de auto op de zon. Packwatt gaat niet naar de auto."
    )
    units = nli._sentence_units(text)
    assert len(units) >= 2
    assert any("zonder import" in u for u in units)
    assert any("Eco" in u or "zon" in u for u in units)


def test_expand_to_sentence_premises_caps():
    chunks = [
        "First rule sentence about packs. Second rule sentence about sun thresholds.",
        "Third chunk only one long enough sentence about reserve limits being strict.",
    ]
    units = nli._expand_to_sentence_premises(chunks, max_chunks=2, max_units_total=3)
    assert 1 <= len(units) <= 3


def test_heading_not_sole_premise_but_used_as_context():
    """FEVEROUS-style: pure headings are context, not NLI premises alone."""
    assert nli._is_heading_unit("### De jacht, als de P1 jonger is")
    assert nli._is_heading_unit("## EV Boost, no import")
    assert not nli._is_heading_unit(
        "EV Boost zonder import ontlaadt de packs tot de ingestelde rest."
    )
    chunk = (
        "## EV Boost, no import\n"
        "EV Boost zonder import ontlaadt de packs tot de ingestelde rest. "
        "De packs blijven op Auto."
    )
    units = nli._expand_to_sentence_premises(
        [chunk],
        claim="EV Boost mag laden zonder zon boven de reserve",
        max_chunks=1,
        max_units_total=6,
    )
    assert units, "expected content sentences"
    # No unit is a bare heading
    assert all(not nli._is_heading_unit(u) for u in units)
    # Heading context is prepended to at least one content sentence
    assert any("EV Boost" in u and "zonder import" in u for u in units)


def test_expand_prefers_overlap_units():
    """Zero-overlap off-scope sentences must not outrank overlapping ones."""
    chunks = [
        "Unrelated weather report about rain and temperature in the valley today.",
        "EV Boost zonder import ontlaadt de packs tot de ingestelde rest.",
    ]
    units = nli._expand_to_sentence_premises(
        chunks,
        claim="Bij EV Boost mag de auto laden zonder zon",
        max_chunks=2,
        max_units_total=4,
    )
    assert units
    assert any("Boost" in u or "packs" in u for u in units)
    # Overlapping unit should rank first
    assert "Boost" in units[0] or "packs" in units[0] or "import" in units[0]


def test_rerank_sentence_premises_orders_by_ce_score(monkeypatch):
    """Cross-encoder sentence rank should put the relevant unit first."""
    monkeypatch.setenv("VERIFY_NLI_SENTENCE_RERANK", "1")

    def fake_pairs(query, passages):
        out = []
        for p in passages:
            if "zonder import" in p or "packs" in p:
                out.append(9.0)
            elif "Eco" in p or "zon" in p:
                out.append(1.0)
            else:
                out.append(0.1)
        return out

    class FakeRR:
        @staticmethod
        def enabled():
            return True

        @staticmethod
        def available():
            return True

        score_pairs = staticmethod(fake_pairs)

    import knowledge
    monkeypatch.setattr(knowledge, "rerank", FakeRR, raising=False)

    units = [
        "Eco stuurt de auto op de gemeten zon.",
        "EV Boost zonder import ontlaadt de packs tot de ingestelde rest.",
        "Onder 6 A blijft een stilstaande auto uit.",
    ]
    ranked, meta = nli._rerank_sentence_premises(
        "EV Boost mag laden zonder zon",
        units,
        top_k=2,
    )
    assert len(ranked) == 2
    assert "zonder import" in ranked[0] or "packs" in ranked[0]
    assert ranked[0] in meta and meta[ranked[0]][0] == 0  # CE rank 0


def test_rerank_sentence_premises_fallback_when_disabled(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_SENTENCE_RERANK", "0")
    units = ["aaa sentence one long enough", "bbb sentence two long enough"]
    out, meta = nli._rerank_sentence_premises("claim", units, top_k=1)
    assert out == [units[0]]
    assert units[0] in meta


def test_backend_available_is_bool():
    assert isinstance(backend_available(), bool)


def test_claim_result_dataclass():
    r = ClaimResult(label="neutral", claim_hint="unverified")
    d = r.to_dict()
    assert d["label"] == "neutral"
    assert "scores" in d


def test_multi_premise_mid_conflict_is_neutral(monkeypatch):
    """With MULTI_AGG off: close mid-strength opposition → neutral."""
    monkeypatch.setenv("VERIFY_NLI_MULTI_AGG", "0")
    monkeypatch.setenv("VERIFY_NLI_NEUTRAL_FALLBACK", "off")
    def fake_pair(premise, hypothesis):
        if "supports" in premise:
            return {"entailment": 0.55, "neutral": 0.30, "contradiction": 0.15}
        if "opposes" in premise:
            return {"entailment": 0.12, "neutral": 0.30, "contradiction": 0.58}
        return {"entailment": 0.2, "neutral": 0.6, "contradiction": 0.2}

    with patch.object(nli, "score_pair", side_effect=fake_pair):
        with patch.object(nli, "_ensure_loaded", return_value=True):
            with patch.object(nli, "available", return_value=True):
                out = nli.score_claim_against_evidence(
                    "some claim",
                    ["text that supports the claim", "text that opposes the claim"],
                    cascade=False,
                )
                out_c = nli.score_claim_against_evidence(
                    "some claim",
                    ["text that supports the claim", "text that opposes the claim"],
                    cascade=True,
                )
    assert out["label"] == "neutral"
    assert out.get("conflict") is True
    # Cascade: first decisive wins (supports → entailment)
    assert out_c["label"] == "entailment"
    assert out_c.get("cascade_stopped") is True


def test_multi_premise_strong_contra_beats_softer_entail(monkeypatch):
    """Fact-verification MULTI_AGG: high-contra (>=0.75) beats softer entailment."""
    monkeypatch.setenv("VERIFY_NLI_MULTI_AGG", "1")
    monkeypatch.setenv("VERIFY_NLI_NEUTRAL_FALLBACK", "off")
    monkeypatch.setenv("TUTOR_NLI_HIGH_CONTRA", "0.75")
    def fake_pair(premise, hypothesis):
        if "supports" in premise:
            return {"entailment": 0.70, "neutral": 0.20, "contradiction": 0.10}
        if "opposes" in premise:
            return {"entailment": 0.05, "neutral": 0.10, "contradiction": 0.90}
        return {"entailment": 0.2, "neutral": 0.6, "contradiction": 0.2}

    with patch.object(nli, "score_pair", side_effect=fake_pair):
        with patch.object(nli, "_ensure_loaded", return_value=True):
            with patch.object(nli, "available", return_value=True):
                out = nli.score_claim_against_evidence(
                    "some claim",
                    ["text that supports the claim", "text that opposes the claim"],
                    cascade=False,
                )
    assert out["label"] == "contradiction"
    assert "opposes" in (out.get("best_premise") or "")


def test_multi_premise_decisive_single_wins():
    def fake_pair(premise, hypothesis):
        if "clear yes" in premise:
            return {"entailment": 0.91, "neutral": 0.05, "contradiction": 0.04}
        return {"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1}

    with patch.object(nli, "score_pair", side_effect=fake_pair):
        with patch.object(nli, "_ensure_loaded", return_value=True):
            with patch.object(nli, "available", return_value=True):
                out = nli.score_claim_against_evidence(
                    "claim",
                    ["unclear filler", "clear yes premise about the rule"],
                )
    assert out["label"] == "entailment"
    assert "clear yes" in (out.get("best_premise") or "")


def test_support_covers_claim_blocks_off_scope_quote():
    """Support-quote gate: off-regime quote must not cover the claim."""
    from core import _support_covers_claim
    claim = "Mode Beta may run without solar while packs stay above the remainder"
    eco_quote = "Mode Alpha steers the car on measured solar only. Under 6 A a stopped car stays off."
    beta_quote = "Mode Beta without import discharges the packs down to the set remainder."
    assert not _support_covers_claim(eco_quote, claim)
    assert _support_covers_claim(beta_quote, claim)


def test_nli_postcheck_no_evidence_abstains():
    """Without evidence lines the adapter abstains (no lexical fallback)."""
    from core import _nli_postcheck
    info = _nli_postcheck("any claim", [], {"claim": "true"})
    assert info is not None
    assert info.get("applied") is False
    assert info.get("reason") == "no_evidence_for_nli"


def test_nli_postcheck_high_contra_with_premise_applies():
    """CE/NLI selected a premise + high-contra → fill false (no lexical soft gate)."""
    from core import _nli_postcheck
    from verify.api import ClaimResult

    claim = "Boost discharges the packs down to the configured reserve"
    evidence = [
        "EV Boost without grid import discharges the packs down to the configured reserve. "
        "Everything above that keep may go to the vehicle regardless of instantaneous solar."
    ]
    fake = ClaimResult(
        label="contradiction",
        claim_hint="false",
        scores={"entailment": 0.05, "neutral": 0.10, "contradiction": 0.88},
        best_premise=evidence[0],
        backend="mock",
    )
    with patch("verify.api.check_claim", return_value=fake):
        info = _nli_postcheck(claim, evidence, {"claim": "unverified"})
    assert info is not None
    assert info.get("applied") is True
    assert info.get("claim") == "false"
    assert info.get("premise_aligned") is True


def test_nli_postcheck_low_contra_no_force_even_if_aligned():
    """Below the high-confidence threshold, contradiction must not force false."""
    from core import _nli_postcheck
    from verify.api import ClaimResult

    claim = "Boost discharges the packs down to the configured reserve"
    evidence = [
        "EV Boost without grid import discharges the packs down to the configured reserve."
    ]
    fake = ClaimResult(
        label="contradiction",
        claim_hint="false",
        scores={"entailment": 0.20, "neutral": 0.30, "contradiction": 0.55},  # < 0.75
        best_premise=evidence[0],
        backend="mock",
    )
    with patch("verify.api.check_claim", return_value=fake):
        info = _nli_postcheck(claim, evidence, {"claim": "unverified"})
    assert info is not None
    # Score below high-contra threshold → do not force false
    assert info.get("claim") != "false" or info.get("applied") is False


# ---------------------------------------------------------------------------
# Modular reconcile_llm_claim (option-1 policy) — agent-agnostic
# ---------------------------------------------------------------------------

def _cr(label, contra=0.0, entail=0.0, neutral=0.0, premise="p", backend="mock"):
    scores = {"entailment": entail, "neutral": neutral, "contradiction": contra}
    if label == "contradiction" and contra == 0.0:
        scores["contradiction"] = 0.9
    if label == "entailment" and entail == 0.0:
        scores["entailment"] = 0.9
    if label == "neutral" and neutral == 0.0:
        scores["neutral"] = 0.9
    return ClaimResult(
        label=label,
        claim_hint={"entailment": "true", "contradiction": "false"}.get(label, "unverified"),
        scores=scores,
        best_premise=premise,
        backend=backend,
    )


def test_reconcile_blocks_false_reject_on_paraphrase():
    """LLM false + NLI entailment/neutral → unverified (false-reject cut)."""
    r = reconcile_llm_claim("false", _cr("entailment", entail=0.8))
    assert r["applied"] is True
    assert r["claim"] == "unverified"
    assert r["reason"] == "nli_blocks_false_reject"
    assert r.get("downgraded") is True

    r2 = reconcile_llm_claim("false", _cr("neutral", neutral=0.7))
    assert r2["applied"] is True
    assert r2["claim"] == "unverified"


def test_reconcile_forces_false_on_contradiction():
    """LLM true + NLI *high-conf* contradiction → false."""
    r = reconcile_llm_claim("true", _cr("contradiction", contra=0.85), premise_aligned=True)
    assert r["applied"] is True
    assert r["claim"] == "false"
    assert r["reason"] == "nli_forces_false"


def test_reconcile_true_not_forced_by_mid_contra():
    """Prior true must not be flipped by mid-strength contradiction (FRC guard)."""
    r = reconcile_llm_claim(
        "true",
        _cr("contradiction", contra=0.55),
        premise_aligned=True,
        high_contra=0.75,
    )
    assert r["applied"] is False
    assert r["claim"] == "true"
    assert r["reason"] == "nli_no_change"


def test_reconcile_high_contra_requires_alignment():
    """High-conf contradiction on misaligned premise → no claim change."""
    r = reconcile_llm_claim(
        "unverified",
        _cr("contradiction", contra=0.88),
        premise_aligned=False,
    )
    assert r["applied"] is False
    assert r["claim"] == "unverified"
    assert r["reason"] == "nli_premise_misaligned"
    assert r["high_contra"] is True  # score flag still recorded


def test_reconcile_low_contra_gated_by_alignment():
    """Below threshold + misaligned → no change."""
    r = reconcile_llm_claim(
        "unverified",
        _cr("contradiction", contra=0.55),
        premise_aligned=False,
        high_contra=0.75,
    )
    assert r["applied"] is False
    assert r["reason"] == "nli_premise_misaligned"
    assert r["claim"] == "unverified"


def test_reconcile_entailment_requires_alignment():
    """Entailment must not fill true when premise is misaligned."""
    r = reconcile_llm_claim(
        "unverified",
        _cr("entailment", entail=0.9),
        premise_aligned=False,
    )
    assert r["applied"] is False
    assert r["claim"] == "unverified"


def test_reconcile_fills_true_when_aligned():
    r = reconcile_llm_claim(
        "unverified",
        _cr("entailment", entail=0.9),
        premise_aligned=True,
    )
    assert r["applied"] is True
    assert r["claim"] == "true"
    assert r["reason"] == "nli_fills_true"


def test_high_contra_threshold_env():
    import os
    old = os.environ.get("VERIFY_NLI_HIGH_CONTRA")
    try:
        os.environ["VERIFY_NLI_HIGH_CONTRA"] = "0.82"
        assert abs(high_contra_threshold() - 0.82) < 1e-9
    finally:
        if old is None:
            os.environ.pop("VERIFY_NLI_HIGH_CONTRA", None)
        else:
            os.environ["VERIFY_NLI_HIGH_CONTRA"] = old


def _cr_ce(label, contra=0.9, premise="p", ce_rank=0, ce_available=True):
    """ClaimResult with dual-signal CE metadata in detail."""
    r = _cr(label, contra=contra, premise=premise)
    r.detail = {
        "best_ce_rank": ce_rank,
        "best_ce_score": 1.0 - 0.1 * int(ce_rank),
        "ce_available": ce_available,
    }
    return r


def test_dual_signal_high_contra_top_ce_forces_false():
    """High-contra + CE rank 0 → force false (dual signal pass)."""
    r = reconcile_llm_claim(
        "true",
        _cr_ce("contradiction", contra=0.9, ce_rank=0),
        premise_aligned=True,
        high_contra=0.75,
    )
    assert r["applied"] is True
    assert r["claim"] == "false"
    assert r["reason"] == "nli_forces_false"
    assert r["ce_ok"] is True
    assert r["best_ce_rank"] == 0


def test_dual_signal_high_contra_low_ce_rank_blocks():
    """High-contra but CE rank beyond max → abstain (no force)."""
    import os
    old = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    try:
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "0"  # only top-1
        r = reconcile_llm_claim(
            "true",
            _cr_ce("contradiction", contra=0.9, ce_rank=2),
            premise_aligned=True,
            high_contra=0.75,
        )
        assert r["applied"] is False
        assert r["claim"] == "true"
        assert r["reason"] == "nli_ce_rank_blocks_force"
        assert r["ce_ok"] is False
        assert r["high_contra"] is True  # score still recorded
    finally:
        if old is None:
            os.environ.pop("VERIFY_NLI_CE_MAX_RANK", None)
        else:
            os.environ["VERIFY_NLI_CE_MAX_RANK"] = old


def test_dual_signal_fill_false_blocked_by_ce_rank():
    """Unverified + high-contra + low CE rank → stay unverified."""
    import os
    old = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    try:
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "0"
        r = reconcile_llm_claim(
            "unverified",
            _cr_ce("contradiction", contra=0.88, ce_rank=3),
            premise_aligned=True,
            high_contra=0.75,
        )
        assert r["applied"] is False
        assert r["claim"] == "unverified"
        assert r["reason"] == "nli_ce_rank_blocks_fill"
    finally:
        if old is None:
            os.environ.pop("VERIFY_NLI_CE_MAX_RANK", None)
        else:
            os.environ["VERIFY_NLI_CE_MAX_RANK"] = old


def test_dual_signal_no_ce_available_allows_high_contra():
    """When CE was off/unavailable, high-contra alone still works (compat)."""
    r = reconcile_llm_claim(
        "true",
        _cr_ce("contradiction", contra=0.9, ce_rank=5, ce_available=False),
        premise_aligned=True,
        high_contra=0.75,
    )
    assert r["applied"] is True
    assert r["claim"] == "false"
    assert r["reason"] == "nli_forces_false"
    assert r["ce_ok"] is True


def _cr_ce_multi(label, contra=0.9, premise="best", ce_rank=6, ce_available=True, per=None):
    """ClaimResult with per_premise list for multi-premise gate tests."""
    r = _cr_ce(label, contra=contra, premise=premise, ce_rank=ce_rank, ce_available=ce_available)
    if per is None:
        per = []
    r.detail["per_premise"] = per
    return r


def test_multi_premise_off_ignores_secondary_hit():
    """Default: only global best CE rank matters — secondary HC in top-2 ignored."""
    import os
    old_m = os.environ.get("VERIFY_NLI_MULTI_PREMISE")
    old_r = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    try:
        os.environ.pop("VERIFY_NLI_MULTI_PREMISE", None)
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "2"
        per = [
            {
                "premise": "packs may feed the car",
                "scores": {"contradiction": 0.75, "entailment": 0.05, "neutral": 0.2},
                "label": "contradiction",
                "ce_rank": 2,
                "ce_score": -2.3,
            },
            {
                "premise": "boost may send pack energy",
                "scores": {"contradiction": 0.99, "entailment": 0.0, "neutral": 0.01},
                "label": "contradiction",
                "ce_rank": 6,
                "ce_score": -4.2,
            },
        ]
        r = reconcile_llm_claim(
            "true",
            _cr_ce_multi("contradiction", contra=0.99, ce_rank=6, per=per),
            premise_aligned=True,
            high_contra=0.70,
        )
        # Global best is rank 6 > max_rank 2 → still blocked without multi
        assert r["applied"] is False
        assert r["claim"] == "true"
        assert r["ce_ok"] is False
        assert r["multi_premise"] is False
    finally:
        if old_m is None:
            os.environ.pop("VERIFY_NLI_MULTI_PREMISE", None)
        else:
            os.environ["VERIFY_NLI_MULTI_PREMISE"] = old_m
        if old_r is None:
            os.environ.pop("VERIFY_NLI_CE_MAX_RANK", None)
        else:
            os.environ["VERIFY_NLI_CE_MAX_RANK"] = old_r


def test_multi_premise_any_hit_in_top_k_forces_false():
    """MULTI_PREMISE=1: a secondary HC at rank 2 may force false."""
    import os
    old_m = os.environ.get("VERIFY_NLI_MULTI_PREMISE")
    old_r = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    try:
        os.environ["VERIFY_NLI_MULTI_PREMISE"] = "1"
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "2"
        per = [
            {
                "premise": "Eco stuurt de auto op de zon",
                "scores": {"contradiction": 0.01, "entailment": 0.02, "neutral": 0.97},
                "label": "neutral",
                "ce_rank": 0,
                "ce_score": -2.0,
            },
            {
                "premise": "Alleen dan mogen de packs de auto voeden",
                "scores": {"contradiction": 0.75, "entailment": 0.05, "neutral": 0.2},
                "label": "contradiction",
                "ce_rank": 2,
                "ce_score": -2.3,
            },
            {
                "premise": "Boost mag pack-energie sturen",
                "scores": {"contradiction": 0.99, "entailment": 0.0, "neutral": 0.01},
                "label": "contradiction",
                "ce_rank": 6,
                "ce_score": -4.2,
            },
        ]
        r = reconcile_llm_claim(
            "true",
            _cr_ce_multi("contradiction", contra=0.99, ce_rank=6, per=per),
            premise_aligned=True,
            high_contra=0.70,
        )
        assert r["multi_premise"] is True
        assert r["applied"] is True
        assert r["claim"] == "false"
        assert r["ce_ok"] is True
        assert r["reason"] == "nli_forces_false_multi"
        assert len(r["multi_premise_hits"]) >= 1
        assert r["multi_premise_hits"][0]["ce_rank"] == 2
    finally:
        if old_m is None:
            os.environ.pop("VERIFY_NLI_MULTI_PREMISE", None)
        else:
            os.environ["VERIFY_NLI_MULTI_PREMISE"] = old_m
        if old_r is None:
            os.environ.pop("VERIFY_NLI_CE_MAX_RANK", None)
        else:
            os.environ["VERIFY_NLI_CE_MAX_RANK"] = old_r


def test_multi_premise_no_hit_still_blocks():
    """MULTI_PREMISE=1 but only HC is beyond max rank → still abstain."""
    import os
    old_m = os.environ.get("VERIFY_NLI_MULTI_PREMISE")
    old_r = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    try:
        os.environ["VERIFY_NLI_MULTI_PREMISE"] = "1"
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "1"
        per = [
            {
                "premise": "only deep rank HC",
                "scores": {"contradiction": 0.99, "entailment": 0.0, "neutral": 0.01},
                "label": "contradiction",
                "ce_rank": 6,
                "ce_score": -4.2,
            },
        ]
        r = reconcile_llm_claim(
            "true",
            _cr_ce_multi("contradiction", contra=0.99, ce_rank=6, per=per),
            premise_aligned=True,
            high_contra=0.70,
        )
        assert r["applied"] is False
        assert r["claim"] == "true"
        assert r["ce_ok"] is False
        assert r["reason"] == "nli_ce_rank_blocks_force_multi"
    finally:
        if old_m is None:
            os.environ.pop("VERIFY_NLI_MULTI_PREMISE", None)
        else:
            os.environ["VERIFY_NLI_MULTI_PREMISE"] = old_m
        if old_r is None:
            os.environ.pop("VERIFY_NLI_CE_MAX_RANK", None)
        else:
            os.environ["VERIFY_NLI_CE_MAX_RANK"] = old_r


def test_multi_premise_score_floor_unlocks():
    """CE_MIN_SCORE can qualify a premise even if rank is beyond max."""
    import os
    old_m = os.environ.get("VERIFY_NLI_MULTI_PREMISE")
    old_r = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    old_s = os.environ.get("VERIFY_NLI_CE_MIN_SCORE")
    try:
        os.environ["VERIFY_NLI_MULTI_PREMISE"] = "1"
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "0"
        os.environ["VERIFY_NLI_CE_MIN_SCORE"] = "-2.5"
        per = [
            {
                "premise": "packs feed car",
                "scores": {"contradiction": 0.75, "entailment": 0.05, "neutral": 0.2},
                "label": "contradiction",
                "ce_rank": 2,
                "ce_score": -2.3,  # rank 2 but score >= -2.5
            },
        ]
        r = reconcile_llm_claim(
            "true",
            _cr_ce_multi("contradiction", contra=0.99, ce_rank=6, per=per),
            premise_aligned=True,
            high_contra=0.70,
        )
        assert r["applied"] is True
        assert r["claim"] == "false"
        assert r["ce_ok"] is True
    finally:
        for key, old in (
            ("VERIFY_NLI_MULTI_PREMISE", old_m),
            ("VERIFY_NLI_CE_MAX_RANK", old_r),
            ("VERIFY_NLI_CE_MIN_SCORE", old_s),
        ):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def test_fill_true_blocked_when_ce_rank_bad():
    """Live=gold: entailment + bad CE rank must NOT fill claim=true."""
    import os
    old = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    try:
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "0"
        r = reconcile_llm_claim(
            "unverified",
            _cr_ce("entailment", contra=0.1, ce_rank=6),
            premise_aligned=True,
        )
        # force scores to look like entailment
        r2 = reconcile_llm_claim(
            "unverified",
            _cr("entailment", entail=0.9, premise="x"),
            premise_aligned=True,
        )
        # attach CE meta
        from verify.api import ClaimResult
        cr = _cr("entailment", entail=0.9, premise="bad ranked")
        cr.detail = {"best_ce_rank": 6, "best_ce_score": -5.8, "ce_available": True}
        r = reconcile_llm_claim("unverified", cr, premise_aligned=True)
        assert r["claim"] == "unverified"
        assert r["reason"] == "nli_ce_blocks_fill_true"
        assert r["ce_ok"] is False
    finally:
        if old is None:
            os.environ.pop("VERIFY_NLI_CE_MAX_RANK", None)
        else:
            os.environ["VERIFY_NLI_CE_MAX_RANK"] = old


def test_keep_true_downgraded_when_ce_rank_bad():
    """Judge claim=true + CE-irrelevant entailment → unverified."""
    import os
    old = os.environ.get("VERIFY_NLI_CE_MAX_RANK")
    try:
        os.environ["VERIFY_NLI_CE_MAX_RANK"] = "0"
        cr = _cr("entailment", entail=0.9, premise="weak hit")
        cr.detail = {"best_ce_rank": 6, "best_ce_score": -5.8, "ce_available": True}
        r = reconcile_llm_claim("true", cr, premise_aligned=True)
        assert r["claim"] == "unverified"
        assert r["downgraded"] is True
        assert r["reason"] == "nli_ce_blocks_keep_true"
    finally:
        if old is None:
            os.environ.pop("VERIFY_NLI_CE_MAX_RANK", None)
        else:
            os.environ["VERIFY_NLI_CE_MAX_RANK"] = old


def test_fill_true_ok_with_top_ce():
    cr = _cr("entailment", entail=0.9, premise="top hit")
    cr.detail = {"best_ce_rank": 0, "best_ce_score": 1.5, "ce_available": True}
    r = reconcile_llm_claim("unverified", cr, premise_aligned=True)
    assert r["claim"] == "true"
    assert r["reason"] == "nli_fills_true"
