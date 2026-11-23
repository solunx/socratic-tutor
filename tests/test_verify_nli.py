"""Unit tests for the modular verify/NLI API (no GPU / no model download required)."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from verify.api import ClaimResult, backend_available, check_claim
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


def test_backend_available_is_bool():
    assert isinstance(backend_available(), bool)


def test_claim_result_dataclass():
    r = ClaimResult(label="neutral", claim_hint="unverified")
    d = r.to_dict()
    assert d["label"] == "neutral"
    assert "scores" in d


def test_multi_premise_uses_best_single_not_max_pool():
    """Opposing high e/c on *different* premises must not invent a hard label via max-pool."""
    def fake_pair(premise, hypothesis):
        if "supports" in premise:
            return {"entailment": 0.82, "neutral": 0.10, "contradiction": 0.08}
        if "opposes" in premise:
            return {"entailment": 0.05, "neutral": 0.10, "contradiction": 0.85}
        return {"entailment": 0.2, "neutral": 0.6, "contradiction": 0.2}

    with patch.object(nli, "score_pair", side_effect=fake_pair):
        with patch.object(nli, "_ensure_loaded", return_value=True):
            with patch.object(nli, "available", return_value=True):
                out = nli.score_claim_against_evidence(
                    "some claim",
                    ["text that supports the claim", "text that opposes the claim"],
                )
    # Conflict across premises → neutral (not contradiction from max-pool)
    assert out["label"] == "neutral"
    assert out.get("conflict") is True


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
    """Same helper the NLI gate uses: off-regime quote must not cover the claim."""
    from core import _support_covers_claim
    claim = "Mode Beta may run without solar while packs stay above the remainder"
    eco_quote = "Mode Alpha steers the car on measured solar only. Under 6 A a stopped car stays off."
    beta_quote = "Mode Beta without import discharges the packs down to the set remainder."
    assert not _support_covers_claim(eco_quote, claim)
    assert _support_covers_claim(beta_quote, claim)
