"""LLM-student + rubric unit tests (offline — no Ollama)."""
from sim.rubric import score_session, score_batch
from sim.llm_student import _build_prompt, student_mode
from sim.student import StudentMemory
import sim.llm_student as LS


def test_student_mode_default_script(monkeypatch):
    monkeypatch.delenv("SIM_STUDENT", raising=False)
    assert student_mode() == "script"


def test_student_mode_llm(monkeypatch):
    monkeypatch.setenv("SIM_STUDENT", "llm")
    assert student_mode() == "llm"


def test_build_prompt_includes_tutor_and_misconception():
    p = _build_prompt(
        intent="wrong_confident",
        sheet={
            "topic": "EMS",
            "knows": ["Boost uses packs"],
            "misconceptions": ["EV Boost requires sun"],
        },
        tutor_last="Mag Boost 's nachts zonder zon?",
        persona={"name": "confident_wrong", "knowledge_level": "intermediate"},
    )
    assert "Mag Boost" in p
    assert "EV Boost requires sun" in p
    assert "wrong_confident" in p


def test_llm_fallback_to_script(monkeypatch):
    monkeypatch.setenv("SIM_STUDENT", "llm")

    def boom(prompt):
        return None

    monkeypatch.setattr(LS, "_llm_reply", boom)
    text = LS.student_utterance(
        intent="wrong_confident",
        sheet={
            "topic": "EMS",
            "knows": ["x"],
            "misconceptions": ["EV Boost kan alleen met zon"],
            "wrong": ["EV Boost kan alleen met zon"],
        },
        tutor_last="Wat is er mis met die bewering over zon?",
        persona={"name": "confident_wrong", "style": "plain"},
        memory=StudentMemory(),
    )
    assert isinstance(text, str) and len(text) > 5


def test_rubric_penalizes_meta_deflection():
    turns = [
        {
            "learner": "Ik wil EV Boost leren",
            "tutor_result": {"response": "Wat is Boost?\n—\nBronnen:\n• x"},
        },
        {
            "learner": "Je blijft op de 300 W vraag hangen terwijl ik over 6A praat",
            "tutor_result": {"response": "Ok\n—\nBronnen:\n• x", "stats": {}},
        },
    ]
    sc = score_session(turns)
    assert sc["n_meta_deflections"] >= 1
    assert sc["dimensions"]["low_meta_deflection"] < 1.0


def test_rubric_rewards_overlap_answer():
    turns = [
        {
            "learner": "start",
            "tutor_result": {
                "response": "Wanneer mag de auto laden zonder zon bij EV Boost?\n—\nBronnen:\n• a"
            },
        },
        {
            "learner": "Bij EV Boost mag de auto laden zonder zon als packs boven reserve zitten",
            "tutor_result": {"response": "Ok\n—\nBronnen:\n• a"},
        },
    ]
    sc = score_session(turns)
    assert sc["dimensions"]["responds_to_tutor"] >= 0.5
    assert sc["overall"] > 0.4


def test_score_batch_empty():
    assert score_batch([])["n_sessions"] == 0
