"""Claim-clarify under residual uncertainty (generic; no domain fixtures)."""
from __future__ import annotations

import core as C


def test_classify_clarify_reply_affirm_deny_other():
    assert C.classify_clarify_reply("ja") == "affirm"
    assert C.classify_clarify_reply("Ja, precies") == "affirm"
    assert C.classify_clarify_reply("yes") == "affirm"
    assert C.classify_clarify_reply("nee") == "deny"
    assert C.classify_clarify_reply("no") == "deny"
    assert C.classify_clarify_reply("ik bedoel iets anders over de drempel") == "other"
    assert C.classify_clarify_reply("") == "other"


def test_should_open_claim_clarify_only_on_uncertainty():
    assert C.should_open_claim_clarify({"verdict": "uncertain", "claim": "unverified"})
    assert C.should_open_claim_clarify({"verdict": "uncertain", "claim": "true"})
    assert not C.should_open_claim_clarify({"verdict": "incorrect", "claim": "false"})
    assert not C.should_open_claim_clarify(
        {"verdict": "correct", "claim": "true", "support_verified": True}
    )
    assert not C.should_open_claim_clarify(None)
    assert not C.should_open_claim_clarify({})


def test_open_and_consume_affirm_reuses_original_claim():
    act = {"active": True}
    j = {"verdict": "uncertain", "claim": "unverified", "reason": "no quote"}
    pending = C.open_claim_clarify(act, "packs boven reserve mogen naar de auto", j, conversation=[])
    assert act["pending_claim_clarify"]["original_claim"].startswith("packs")
    assert pending["attempts"] == 1

    mode, text = C.consume_claim_clarify(act, "ja")
    assert mode == "affirm"
    assert "packs" in text
    assert act.get("_clarify_confirmed") is True
    assert "pending_claim_clarify" not in act


def test_consume_deny_and_other():
    act = {"pending_claim_clarify": {"original_claim": "claim A", "attempts": 1}}
    mode, text = C.consume_claim_clarify(act, "nee")
    assert mode == "deny" and text == "nee"
    assert act.get("_clarify_denied") is True

    act2 = {"pending_claim_clarify": {"original_claim": "claim A", "attempts": 1}}
    mode2, text2 = C.consume_claim_clarify(
        act2, "ik bedoel dat de packs ontladen naar de auto boven de keep"
    )
    assert mode2 == "other"
    assert "packs ontladen" in text2
    assert "pending_claim_clarify" not in act2


def test_uncertain_directive_asks_confirmation():
    from policy import judge_directive

    d = judge_directive({"verdict": "uncertain", "reason": "subtle"})
    assert "Do not call the answer right or wrong" in d
    assert "confirmation" in d.lower() or "bedoel" in d.lower() or "do you mean" in d.lower()


def test_claim_clarify_env_disable(monkeypatch):
    monkeypatch.setenv("TUTOR_CLAIM_CLARIFY", "0")
    # re-read flag from module after env change is sticky on import — force override
    monkeypatch.setattr(C, "CLAIM_CLARIFY", False)
    assert not C.should_open_claim_clarify({"verdict": "uncertain", "claim": "unverified"})
