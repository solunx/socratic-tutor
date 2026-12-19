"""Evidence-bag verification: quote grounding + apply policy (no Ollama)."""
import verify.evidence_bag as EB


def test_quote_in_bag_normalized():
    bag = "Boost mag  pack-energie  naar de auto sturen tot de som boven 14%."
    assert EB.quote_in_bag("Boost mag pack-energie naar de auto sturen", bag)
    assert not EB.quote_in_bag("short", bag)  # too short
    assert not EB.quote_in_bag("helemaal verzonnen tekst over zonneparken", bag)


def test_build_bag_dedupes():
    bag = EB.build_bag_text(
        ["Alpha sentence one.", "Alpha sentence one."],
        nli={"best_premise": "Alpha sentence one.", "per_premise": []},
    )
    assert bag.count("Alpha sentence one.") == 1


def test_parse_json_decision_synonyms():
    p = EB._parse_json_decision(
        '{"decision": "contradiction", "quote": "packs ontladen", "confidence": 0.9}'
    )
    assert p["decision"] == "contradicted"
    assert "packs" in p["quote"]


def test_decide_off_by_default(monkeypatch):
    monkeypatch.delenv("VERIFY_NLI_EVIDENCE_BAG", raising=False)
    r = EB.decide("claim", ["evidence text here long enough"])
    assert r["backend"] == "off"
    assert r["decision"] == "not_in_evidence"


def test_ungrounded_quote_blocks_decisive(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_EVIDENCE_BAG", "llm")

    def fake_llm(claim, bag, context=""):
        return {
            "decision": "contradicted",
            "quote": "this quote is not in the bag at all xyz",
            "confidence": 0.95,
            "backend": "llm",
        }

    monkeypatch.setattr(EB, "_llm_decide", fake_llm)
    r = EB.decide(
        "EV Boost kan alleen met zon",
        ["Boost mag pack-energie naar de auto sturen tot de som boven 14%."],
    )
    assert r["decision"] == "not_in_evidence"
    assert r.get("ungrounded_blocked") is True
    assert r["grounded"] is False


def test_grounded_contradiction_apply(monkeypatch):
    """Grounded bag quote is the dual signal — may force even if sentence-CE is poor."""
    monkeypatch.setenv("VERIFY_NLI_EVIDENCE_BAG", "1")
    evidence = [
        "7. EV Boost, no import. Boost mag pack-energie naar de auto sturen "
        "tot de som boven 14% op die grens zit."
    ]

    def fake_llm(claim, bag, context=""):
        return {
            "decision": "contradicted",
            "quote": "Boost mag pack-energie naar de auto sturen",
            "confidence": 0.88,
            "backend": "llm",
        }

    monkeypatch.setattr(EB, "_llm_decide", fake_llm)
    nli = {
        "label": "neutral",
        "scores": {"entailment": 0.0, "neutral": 0.9, "contradiction": 0.1},
        "best_premise": "unrelated eco sentence about 6 A",
        "best_ce_rank": 7,
        "best_ce_score": -4.1,  # sentence CE anti-relevant; bag quote still wins
        "ce_available": True,
        "per_premise": [],
        "backend": "mdeberta",
    }
    out = EB.apply_to_nli_result(
        "EV Boost kan alleen als er zonneproductie is",
        nli,
        evidence=evidence,
        context="Mag de auto laden via EV Boost bij 0 W zon?",
    )
    assert out.get("evidence_bag_applied") is True
    assert out["label"] == "contradiction"
    assert float(out["scores"]["contradiction"]) >= 0.75
    assert out.get("best_ce_rank") == 0
    assert "pack-energie" in (out.get("best_premise") or "")
    assert out.get("bag_overrides_ce") is True


def test_low_conf_grounded_bag_does_not_force(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_EVIDENCE_BAG", "1")
    evidence = ["Boost mag pack-energie naar de auto sturen tot de som boven 14%."]

    def fake_llm(claim, bag, context=""):
        return {
            "decision": "contradicted",
            "quote": "Boost mag pack-energie naar de auto sturen",
            "confidence": 0.4,  # below 0.7 floor
            "backend": "llm",
        }

    monkeypatch.setattr(EB, "_llm_decide", fake_llm)
    nli = {
        "label": "neutral",
        "scores": {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
        "best_ce_rank": 3,
        "best_ce_score": -3.0,
        "ce_available": True,
        "backend": "mdeberta",
    }
    out = EB.apply_to_nli_result("claim only with sun", nli, evidence=evidence)
    assert out.get("evidence_bag_applied") is not True
    assert out.get("evidence_bag_low_conf") is True
    assert out["label"] == "neutral"


def test_grounded_support_apply(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_EVIDENCE_BAG", "llm")
    evidence = [
        "Een lopende DayFollow-lading stopt meteen als AmberTap onder 220 W zakt."
    ]

    def fake_llm(claim, bag, context=""):
        return {
            "decision": "supported",
            "quote": "stopt meteen als AmberTap onder 220 W zakt",
            "confidence": 0.91,
            "backend": "llm",
        }

    monkeypatch.setattr(EB, "_llm_decide", fake_llm)
    nli = {
        "label": "neutral",
        "scores": {"entailment": 0.2, "neutral": 0.7, "contradiction": 0.1},
        "best_premise": None,
        "best_ce_rank": None,
        "ce_available": False,
        "per_premise": [],
        "backend": "mdeberta",
    }
    out = EB.apply_to_nli_result(
        "Een lopende DayFollow-lading stopt onder 220 W op AmberTap",
        nli,
        evidence=evidence,
    )
    assert out["label"] == "entailment"
    assert out.get("evidence_bag_applied") is True


def test_not_in_evidence_softens_bad_ce_contra(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_EVIDENCE_BAG", "1")

    def fake_llm(claim, bag, context=""):
        return {
            "decision": "not_in_evidence",
            "quote": "",
            "confidence": 0.5,
            "backend": "llm",
        }

    monkeypatch.setattr(EB, "_llm_decide", fake_llm)
    nli = {
        "label": "contradiction",
        "scores": {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.99},
        "best_premise": "distractor",
        "best_ce_rank": 6,
        "best_ce_score": -4.0,
        "ce_available": True,
        "per_premise": [],
        "backend": "mdeberta",
    }
    out = EB.apply_to_nli_result("some claim", nli, evidence=["unrelated text " * 20])
    assert out["label"] == "neutral"
    assert out.get("evidence_bag_softened") is True


def test_check_claim_wires_bag(monkeypatch):
    """check_claim must call bag when enabled (mocked NLI + bag)."""
    monkeypatch.setenv("VERIFY_NLI_EVIDENCE_BAG", "1")
    import verify.nli as nli_mod
    import verify.api as api

    def fake_score(claim, texts, max_premises=6):
        return {
            "label": "neutral",
            "scores": {"entailment": 0.1, "neutral": 0.8, "contradiction": 0.1},
            "best_premise": texts[0][:80] if texts else None,
            "per_premise": [],
            "backend": "fake",
            "best_ce_rank": None,
            "ce_available": False,
        }

    def fake_llm(claim, bag, context=""):
        return {
            "decision": "supported",
            "quote": "packs boven de reserve",
            "confidence": 0.85,
            "backend": "llm",
        }

    monkeypatch.setattr(nli_mod, "score_claim_against_evidence", fake_score)
    monkeypatch.setattr(EB, "_llm_decide", fake_llm)
    # also patch via module used inside check_claim
    import verify.evidence_bag as ebag

    monkeypatch.setattr(ebag, "_llm_decide", fake_llm)

    res = api.check_claim(
        "Boost mag packs gebruiken",
        ["Boost mag packs boven de reserve naar de auto sturen."],
    )
    assert res.label == "entailment"
    assert res.detail.get("evidence_bag_applied") is True


def test_is_exclusivity_claim_surface_forms():
    """Linguistic detector only — no domain vocabulary required."""
    assert EB.is_exclusivity_claim("X can only if Y holds")
    assert EB.is_exclusivity_claim("EV Boost kan alleen als er zonneproductie is")
    assert EB.is_exclusivity_claim(
        "voor Boost is die zonne-input toch de absolute voorwaarde"
    )
    assert EB.is_exclusivity_claim("zonder zon is er geen surplus om te gebruiken")
    assert EB.is_exclusivity_claim("Mode A starts only when solar is present")
    assert EB.is_exclusivity_claim("nur wenn die Sonne scheint")
    # Ordinary claims are not exclusive
    assert not EB.is_exclusivity_claim("Boost mag packs gebruiken boven de reserve")
    assert not EB.is_exclusivity_claim("De auto stopt onder 300 W")
    assert not EB.is_exclusivity_claim("short")


def test_reconcile_exclusivity_blocks_keep_true_without_bag_support():
    """
    Phase-27 seed1 leak: LLM judge says true on an exclusivity claim while
    sentence-NLI weakly 'entails' the named condition. Without grounded bag
    support the claim must become unverified (never stay true).
    """
    from verify.api import ClaimResult, reconcile_llm_claim

    nli = ClaimResult(
        label="entailment",
        claim_hint="true",
        scores={"entailment": 0.8, "neutral": 0.15, "contradiction": 0.05},
        best_premise="Eco stuurt de auto op de zon.",
        backend="fake",
        detail={
            "best_ce_rank": 0,
            "best_ce_score": 1.2,
            "ce_available": True,
            "evidence_bag": {
                "decision": "not_in_evidence",
                "quote": "",
                "confidence": 0.9,
                "grounded": False,
            },
            "evidence_bag_applied": False,
        },
    )
    info = reconcile_llm_claim(
        "true",
        nli,
        premise_aligned=True,
        claim_text="EV Boost kan alleen als er zonneproductie is",
    )
    assert info.get("exclusivity_claim") is True
    assert info["claim"] == "unverified"
    assert info.get("applied") is True
    assert "exclusivity_blocks_keep_true" in str(info.get("reason") or "")


def test_reconcile_exclusivity_bag_forces_false():
    """Grounded bag contradiction on exclusivity → force false even if LLM said true."""
    from verify.api import ClaimResult, reconcile_llm_claim

    nli = ClaimResult(
        label="neutral",
        claim_hint="unverified",
        scores={"entailment": 0.1, "neutral": 0.7, "contradiction": 0.2},
        best_premise="Boost mag pack-energie naar de auto sturen",
        backend="fake",
        detail={
            "best_ce_rank": 4,
            "best_ce_score": -3.0,
            "ce_available": True,
            "evidence_bag": {
                "decision": "contradicted",
                "quote": "Boost mag pack-energie naar de auto sturen",
                "confidence": 0.9,
                "grounded": True,
            },
            "evidence_bag_applied": True,
        },
    )
    # Mirror what apply_to_nli_result would have set after bag force
    nli = ClaimResult(
        label="contradiction",
        claim_hint="false",
        scores={"entailment": 0.05, "neutral": 0.0, "contradiction": 0.9},
        best_premise="Boost mag pack-energie naar de auto sturen",
        backend="fake|bag:llm",
        detail={
            "best_ce_rank": 0,
            "best_ce_score": 0.0,
            "ce_available": True,
            "evidence_bag": {
                "decision": "contradicted",
                "quote": "Boost mag pack-energie naar de auto sturen",
                "confidence": 0.9,
                "grounded": True,
            },
            "evidence_bag_applied": True,
        },
    )
    info = reconcile_llm_claim(
        "true",
        nli,
        premise_aligned=True,
        claim_text="Mode X can only if condition Y is met",
    )
    assert info.get("exclusivity_claim") is True
    assert info["claim"] == "false"
    assert info.get("applied") is True


def test_atomic_exclusivity_blocks_keep_true_aggregation():
    """
    Phase-27 seed1 atomic-path leak: single-claim reconcile correctly
    downgrades exclusivity true→unverified, but aggregation used to leave
    overall claim=true. Must propagate the block.
    """
    from unittest.mock import patch
    from verify.api import ClaimResult, reconcile_atomic_claims

    def fake_check(claim, evidence=None, max_premises=6, context=None):
        return ClaimResult(
            label="entailment",
            claim_hint="true",
            scores={"entailment": 0.75, "neutral": 0.2, "contradiction": 0.05},
            best_premise=(evidence[0] if evidence else "p"),
            backend="fake",
            detail={
                "best_ce_rank": 0,
                "best_ce_score": 1.0,
                "ce_available": True,
                "evidence_bag": {
                    "decision": "not_in_evidence",
                    "quote": "",
                    "confidence": 0.8,
                    "grounded": False,
                },
                "evidence_bag_applied": False,
            },
        )

    exclusive = "X can only if Y holds"
    ordinary = "Z is above the reserve"

    with patch("verify.api.check_claim", side_effect=fake_check):
        info = reconcile_atomic_claims(
            "true",
            [exclusive],
            evidence=["Source lists several alternative paths for Z."],
        )
    assert info["claim"] == "unverified"
    assert info.get("applied") is True
    assert "exclusivity" in str(info.get("reason") or "")
    assert info.get("exclusivity_claim") is True
    atoms = info.get("atomic") or []
    assert len(atoms) == 1
    assert atoms[0]["claim"] == "unverified"

    # Mixed: exclusivity atom blocked + ordinary atom also weak → still block
    with patch("verify.api.check_claim", side_effect=fake_check):
        info2 = reconcile_atomic_claims(
            "true",
            [exclusive, ordinary],
            evidence=["Source lists several alternative paths."],
        )
    assert info2["claim"] == "unverified"
    assert info2.get("applied") is True
    assert "exclusivity" in str(info2.get("reason") or "")
