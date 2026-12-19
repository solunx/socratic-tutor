
"""Unit tests for neutral/conflict fallback (no Ollama required)."""
from verify.neutral_fallback import _parse_decision, apply_to_nli_result
import verify.neutral_fallback as NF


def test_parse_decision():
    assert _parse_decision("SUPPORT") == "support"
    assert _parse_decision("REFUTE\nbecause") == "refute"
    assert _parse_decision("NEUTRAL") == "neutral"


def test_apply_skips_when_off(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_NEUTRAL_FALLBACK", "off")
    nli = {
        "label": "neutral",
        "scores": {"entailment": 0, "neutral": 1, "contradiction": 0},
        "best_premise": "x" * 50,
        "per_premise": [],
    }
    out = apply_to_nli_result("claim", nli)
    assert out["label"] == "neutral"


def test_apply_skips_clear_top_entailment(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_NEUTRAL_FALLBACK", "llm")
    nli = {
        "label": "entailment",
        "scores": {"entailment": 0.95, "neutral": 0.05, "contradiction": 0},
        "best_ce_rank": 0,
        "best_ce_score": 2.0,
        "best_premise": "clear support sentence " * 5,
        "per_premise": [],
    }
    out = apply_to_nli_result("claim", nli)
    assert out["label"] == "entailment"
    assert "fallback_applied" not in out


def test_distractor_contra_softens_when_llm_neutral(monkeypatch):
    """High-C on non-top CE rank + LLM NEUTRAL → soften to neutral (no hard false)."""
    monkeypatch.setenv("VERIFY_NLI_NEUTRAL_FALLBACK", "llm")

    def fake_decide(claim, evidence):
        return {"decision": "neutral", "confidence": 0.0, "backend": "llm", "detail": "NEUTRAL"}

    monkeypatch.setattr(NF, "decide", fake_decide)
    nli = {
        "label": "contradiction",
        "scores": {"entailment": 0.01, "neutral": 0.0, "contradiction": 0.99},
        "best_ce_rank": 2,
        "best_ce_score": -4.0,
        "best_premise": "wrong distractor about charger " * 3,
        "per_premise": [
            {"premise": "the system does not command the pack " * 3, "label": "neutral",
             "scores": {"entailment": 0.02, "neutral": 0.9, "contradiction": 0.08}},
            {"premise": "wrong distractor about charger " * 3, "label": "contradiction",
             "scores": {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.99}},
        ],
        "conflict": False,
    }
    out = apply_to_nli_result("system does not command the pack", nli)
    assert out["label"] == "neutral"
    assert out.get("fallback_applied") == "soften_distractor"


def test_distractor_contra_support_override(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_NEUTRAL_FALLBACK", "llm")

    def fake_decide(claim, evidence):
        return {"decision": "support", "confidence": 0.8, "backend": "llm", "detail": "SUPPORT"}

    monkeypatch.setattr(NF, "decide", fake_decide)
    nli = {
        "label": "contradiction",
        "scores": {"entailment": 0.01, "neutral": 0.0, "contradiction": 0.99},
        "best_ce_rank": 2,
        "best_ce_score": -4.0,
        "best_premise": "distractor " * 10,
        "per_premise": [
            {"premise": "does not command the pack " * 5, "label": "neutral",
             "scores": {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1}},
        ],
    }
    out = apply_to_nli_result("does not command the pack", nli)
    assert out["label"] == "entailment"
    assert out.get("fallback_applied") == "support"


def test_top_entail_escalates_when_bag_high_contra(monkeypatch):
    """Top CE entailment + another premise high-C → still call fallback."""
    monkeypatch.setenv("VERIFY_NLI_NEUTRAL_FALLBACK", "llm")
    monkeypatch.setenv("TUTOR_NLI_HIGH_CONTRA", "0.75")

    def fake_decide(claim, evidence):
        return {"decision": "refute", "confidence": 0.8, "backend": "llm", "detail": "REFUTE"}

    monkeypatch.setattr(NF, "decide", fake_decide)
    nli = {
        "label": "entailment",
        "scores": {"entailment": 0.80, "neutral": 0.05, "contradiction": 0.15},
        "best_ce_rank": 0,
        "best_ce_score": 1.5,
        "best_premise": "table row about 6A stay " * 4,
        "conflict": True,
        "per_premise": [
            {
                "premise": "table row about 6A stay " * 4,
                "label": "entailment",
                "scores": {"entailment": 0.80, "neutral": 0.1, "contradiction": 0.1},
            },
            {
                "premise": "packs do not supply extra power in eco " * 4,
                "label": "contradiction",
                "scores": {"entailment": 0.05, "neutral": 0.05, "contradiction": 0.90},
            },
        ],
    }
    out = apply_to_nli_result("6A is battery boost on top of sun", nli)
    assert out["label"] == "contradiction"
    assert out.get("fallback_applied") == "refute"
