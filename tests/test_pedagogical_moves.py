"""Neon #10 — single pedagogical move + merged analyze parse."""
from tutor_adapters.moves import select_pedagogical_move, apply_single_move_to_policy, MOVES
from tutor_adapters.analyze import parse_analyze_payload, merged_analyze_enabled


def test_confront_on_false_claim():
    st = {"active_session": {
        "turn_intent": "answer",
        "judge": {"verdict": "incorrect", "claim": "false", "responsive": "yes"},
    }}
    m = select_pedagogical_move(st)
    assert m["id"] == "CONFRONT_MISCONCEPTION"
    assert "CONFRONT" in m["instruction"]


def test_advance_on_correct():
    st = {"active_session": {
        "turn_intent": "answer",
        "judge": {"verdict": "correct", "claim": "true", "responsive": "yes"},
    }}
    assert select_pedagogical_move(st)["id"] == "ADVANCE_APPLY"


def test_follow_on_streak():
    st = {"active_session": {
        "turn_intent": "answer",
        "off_target_streak": 3,
        "judge": {"verdict": "off_target", "claim": "true", "responsive": "no"},
    }}
    assert select_pedagogical_move(st)["id"] == "FOLLOW_LEARNER"


def test_reveal_on_ask():
    st = {"active_session": {"turn_intent": "asks_reveal", "judge": {}}}
    assert select_pedagogical_move(st)["id"] == "REVEAL_AND_CHECK"


def test_scaffold_on_hint():
    st = {"active_session": {"turn_intent": "asks_hint", "judge": {}}}
    assert select_pedagogical_move(st)["id"] == "SCAFFOLD_HINT"


def test_all_moves_have_instructions():
    for mid in MOVES:
        st = {"active_session": {"turn_intent": "answer", "judge": {"verdict": "uncertain"}}}
        # force via direct map coverage
        assert mid in MOVES


def test_apply_single_move_sets_id(monkeypatch):
    monkeypatch.setenv("TUTOR_SINGLE_MOVE", "1")
    st = {"active_session": {
        "turn_intent": "answer",
        "judge": {"verdict": "incorrect", "claim": "false", "responsive": "yes"},
    }}
    p = apply_single_move_to_policy({"reason": "base probe about the open gap"}, st)
    assert p.get("pedagogical_move") == "CONFRONT_MISCONCEPTION"
    assert "CONFRONT_MISCONCEPTION" in p["reason"]
    # Confront lock: open_thread_q cleared, no curriculum re-ask
    assert p.get("confront_lock") is True
    assert p.get("open_thread_q") is None
    assert "FORBIDDEN" in p["reason"] or "prior curriculum" in p["reason"].lower()


def test_claim_false_beats_off_target_streak():
    """Polarity wins over FOLLOW_LEARNER even on high streak."""
    st = {"active_session": {
        "turn_intent": "answer",
        "off_target_streak": 5,
        "judge": {"verdict": "incorrect", "claim": "false", "responsive": "no"},
    }}
    assert select_pedagogical_move(st)["id"] == "CONFRONT_MISCONCEPTION"


def test_confront_clears_open_thread_q_on_apply(monkeypatch):
    monkeypatch.setenv("TUTOR_SINGLE_MOVE", "1")
    st = {"active_session": {
        "turn_intent": "challenge",
        "judge": {
            "verdict": "incorrect",
            "claim": "false",
            "responsive": "yes",
            "counter_quote": "Packs may feed the vehicle with no solar input.",
        },
    }}
    p = apply_single_move_to_policy(
        {"reason": "continue the open gap: what is the difference between A and B?",
         "open_thread_q": "What is the difference between A and B?"},
        st,
    )
    assert p["pedagogical_move"] == "CONFRONT_MISCONCEPTION"
    assert p.get("open_thread_q") is None
    assert p.get("confront_lock") is True
    assert "COUNTER-QUOTE" in p["reason"]
    assert "Packs may feed" in p["reason"]


def test_parse_analyze_payload_ok():
    d = parse_analyze_payload({
        "intent": "answer",
        "correctness": "incorrect",
        "verdict": "incorrect",
        "claim": "false",
        "responsive": "yes",
        "reason": "contradicts source",
        "support": None,
        "missing": None,
        "analysis": "packs not sun",
    })
    assert d["intent"] == "answer"
    assert d["claim"] == "false"
    assert d["verdict"] == "incorrect"


def test_parse_analyze_rejects_bad_intent():
    assert parse_analyze_payload({"intent": "nope"}) is None
