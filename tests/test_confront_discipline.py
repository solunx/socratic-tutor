"""Phase-22 polarity: CONFRONT discipline, no domain word lists."""
from policy import approval_allowed, scrub_false_approval
from tutor_adapters.moves import select_pedagogical_move


def test_claim_false_forces_confront():
    st = {"active_session": {
        "turn_intent": "answer",
        "judge": {"verdict": "partial", "claim": "false", "responsive": "yes"},
    }}
    assert select_pedagogical_move(st)["id"] == "CONFRONT_MISCONCEPTION"


def test_incorrect_forces_confront_even_if_unverified():
    st = {"active_session": {
        "turn_intent": "answer",
        "judge": {"verdict": "incorrect", "claim": "unverified", "responsive": "yes"},
    }}
    assert select_pedagogical_move(st)["id"] == "CONFRONT_MISCONCEPTION"


def test_partial_unverified_no_approval():
    j = {"verdict": "partial", "claim": "unverified", "support_verified": False}
    assert approval_allowed(j) is False


def test_correct_true_allows_approval():
    j = {"verdict": "correct", "claim": "true", "support_verified": True}
    assert approval_allowed(j) is True


def test_scrub_core_affirm_when_claim_false():
    j = {"verdict": "partial", "claim": "false"}
    text = (
        "Je hebt de kern nu goed: EV Boost draait op zonneproductie, niet alleen op de packs. "
        "Wat gebeurt er bij 1500 W?"
    )
    out, scrubbed = scrub_false_approval(text, j)
    assert scrubbed is True
    assert "kern" not in out.lower() or "houdt zo niet stand" in out.lower()
    assert "1500" in out or "Wat gebeurt" in out


def test_scrub_dat_klopt_when_incorrect():
    j = {"verdict": "incorrect", "claim": "false"}
    text = "Dat klopt, de auto laadt alleen met zon. Wat is de reserve?"
    out, scrubbed = scrub_false_approval(text, j, soft_incorrect=True)
    assert scrubbed is True
    assert not out.lower().startswith("dat klopt")


def test_confront_instruction_forbids_core_praise():
    st = {"active_session": {
        "turn_intent": "answer",
        "judge": {"verdict": "incorrect", "claim": "false", "responsive": "yes"},
    }}
    instr = select_pedagogical_move(st)["instruction"]
    assert "FORBIDDEN" in instr
    assert "CONFRONT" in instr


def test_confront_includes_counter_quote():
    """Productive-failure: grounded quote is attached to the move instruction."""
    st = {"active_session": {
        "turn_intent": "answer",
        "judge": {
            "verdict": "incorrect",
            "claim": "false",
            "responsive": "yes",
            "counter_quote": "Boost may feed the vehicle from packs with no solar.",
        },
    }}
    instr = select_pedagogical_move(st)["instruction"]
    assert "CONFRONT" in instr
    assert "COUNTER-QUOTE" in instr
    assert "packs" in instr.lower() or "Boost may feed" in instr
    # Must not fall back to a prior curriculum gap while claim is open
    assert "FORBIDDEN" in instr
    assert "curriculum" in instr.lower() or "open-thread" in instr.lower() or "prior" in instr.lower()


def test_claim_false_overrides_mild_partial_in_derive():
    """_derive_verdict: claim=false → incorrect regardless of prior mild wording."""
    from core import _derive_verdict
    assert _derive_verdict({"claim": "false", "responsive": "yes", "verdict": "partial"}) == "incorrect"
    assert _derive_verdict({"claim": "false", "responsive": "partly"}) == "incorrect"
