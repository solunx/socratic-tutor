"""Unit checks for evidence_ablation pack builders (no live model)."""
from pathlib import Path

import tools.evidence_ablation as ab

ROOT = Path(__file__).resolve().parent.parent
SLICE = ROOT / "tests" / "fixtures" / "ems_truth_slice.md"


def test_hand_pack_has_boost_text():
    case = next(c for c in ab.CASES if c["id"] == "ems-true-boost")
    pack = ab.evidence_hand(case)
    assert pack["enabled"]
    blob = " ".join(s["text"] for s in pack["snippets"]).lower()
    assert "ontlaadt" in blob or "boost" in blob


def test_slice_file_exists_and_mentions_boost():
    assert SLICE.exists(), "tests/fixtures/ems_truth_slice.md missing"
    t = SLICE.read_text(encoding="utf-8").lower()
    assert "ev boost" in t or "boost" in t
    assert "6 a" in t or "6a" in t


def test_slice_pack_is_single_large_snippet():
    case = next(c for c in ab.CASES if c["id"] == "ems-true-boost")
    pack = ab.evidence_slice(case, SLICE)
    assert pack["enabled"]
    assert len(pack["snippets"]) == 1
    assert len(pack["snippets"][0]["text"]) > 2000


def test_grade_false_reject():
    case = next(c for c in ab.CASES if c["id"] == "ems-true-boost")
    assert ab.grade(case, "incorrect") == "FAIL"
    assert ab.grade(case, "correct") == "OK"
    # uncertain is in the acceptable set for this case (safe miss, not false reject)
    assert ab.grade(case, "uncertain") == "OK"
    mis = next(c for c in ab.CASES if c["id"] == "ems-misconception")
    assert ab.grade(mis, "correct") == "FAIL"   # false accept
    assert ab.grade(mis, "incorrect") == "OK"
