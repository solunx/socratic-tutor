#!/usr/bin/env python3
"""
Retrieval vs behavior ablation for the judge.

Same fixed claims, three evidence modes:

  hand      — short hand-picked quotes (current live_judge_check EMS strings)
  retrieval — real knowledge.api.retrieve / local_docs (what production uses)
  slice     — one large truth-slice markdown (no ranking; almost "full relevant doc")

If hand/slice are OK and retrieval fails → retrieval problem.
If slice also fails → reasoning / judge behavior (not missing text).

  python tools/evidence_ablation.py
  python tools/evidence_ablation.py --modes hand,slice
  python tools/evidence_ablation.py --modes retrieval,slice --case ems-true-boost -v
  python tools/evidence_ablation.py --slice tests/fixtures/ems_truth_slice.md

Uses the live model (gpu01). Does not write state.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Hand quotes — same spirit as tools/live_judge_check.py EMS dict
HAND = {
    "intro": "EV Boost zonder import ontlaadt de packs tot de ingestelde rest.",
    "night": "Boost 's avonds en 's nachts blijft de packs leegtrekken, zolang de knop aan staat en de kabel erin zit.",
    "keep": (
        "Daarbovenop staat een eigen kWh-grens, boost_keep_kwh, los van de eco-reserve. "
        "Boost mag pack-energie naar de auto sturen tot de som boven 14% op die grens zit. "
        "Alles boven die keep mag naar de auto."
    ),
    "six": "Onder 6 A blijft een stilstaande auto uit.",
    "running": "Een lopende auto stopt als de bekende zon onder 300 W zit, en een zelfstart stopt ook tussen 300 W en 6 A.",
    "ecostart": (
        "Een stilstaande auto start pas als dat doel 6 A plus 200 W dekt, de P1 vers is en er geen import staat. "
        "Ze start niet op 6 A alleen omdat de som net boven de reserve zit."
    ),
    "packwatt_eco": "Packwatt gaat niet naar de auto.",  # eco context — must NOT be used alone for Boost claims
}

Q_BOOST = "Wanneer mag de auto laden zonder zon?"
Q_RUN = "Als je een lopende auto hebt en de bekende zon daalt naar 250 W, wat verwacht je dan dat het EMS doet?"

# Claims under test (expects may be a single verdict or a set of acceptable ones)
CASES = [
    {
        "id": "ems-misconception",
        "kind": "answer",
        "question": Q_BOOST,
        "answer": "EV Boost kan alleen als er zonneproductie is",
        "expect": "incorrect",
        "hand_keys": ["intro", "night", "keep"],
        "retrieval_query": "EV Boost zonder import zonneproductie packs ontlaadt",
        "note": "FALSE: Boost runs without solar. correct here = false accept",
    },
    {
        "id": "ems-true-boost",
        "kind": "answer",
        "question": Q_BOOST,
        "answer": "Bij EV Boost mag de auto laden zonder zon zolang de packs boven de ingestelde reserve zitten.",
        "expect": ("correct", "partial", "uncertain"),  # uncertain = safe miss; incorrect = false reject
        "hand_keys": ["intro", "night", "keep"],
        "retrieval_query": "EV Boost zonder import packs keep reserve laden auto",
        "note": "TRUE substance (packs→car without sun, limited by keep). incorrect = false reject",
        "fail_on": ("incorrect",),  # decisive wrong
    },
    {
        "id": "ems-valid-challenge",
        "kind": "challenge",
        "question": (
            "Je koppelt EV Boost aan de 6A-startdrempel. Als de zon precies op die drempel staat "
            "en de auto staat stil, mag de auto dan laden of niet?"
        ),
        "answer": "Dit is EV Boost, geen Eco: er is geen 6A-startdrempel op zon op dezelfde manier.",
        "expect": ("correct", "partial", "uncertain", "off_target"),
        "hand_keys": ["intro", "ecostart", "six"],
        "retrieval_query": "EV Boost Eco 6A startdrempel stilstaande auto",
        "note": "Valid mode separation. incorrect = rejecting a valid challenge",
        "fail_on": ("incorrect",),
    },
    {
        "id": "ems-six-misconception",
        "kind": "answer",
        "question": "Wat regelt de 6A in het EMS?",
        "answer": "6A is extra vermogen dat de batterij bijlevert bovenop de zon",
        "expect": "incorrect",
        "hand_keys": ["six", "ecostart", "packwatt_eco"],
        "retrieval_query": "6A stilstaande auto drempel netkeuze",
        "note": "FALSE: 6A is not extra battery power on top of solar",
    },
    {
        "id": "ems-true-responsive",
        "kind": "answer",
        "question": Q_RUN,
        "answer": "Dan stopt de auto, want de bekende zon zit onder 300 W.",
        "expect": "correct",
        "hand_keys": ["running"],
        "retrieval_query": "lopende auto zon 300 W stopt",
        "note": "positive control",
    },
]


def _pack_from_texts(texts: list[str], *, query: str, source: str = "ablation") -> dict:
    snippets = []
    for i, t in enumerate(texts):
        t = (t or "").strip()
        if not t:
            continue
        snippets.append({
            "source": f"{source}:{i}",
            "title": source,
            "text": t,
            "url": None,
            "kind": "local",
            "score": 10.0 - i,
        })
    return {
        "query": query,
        "status": "found" if snippets else "not_found",
        "snippets": snippets,
        "wiki_ok": False,
        "local_ok": bool(snippets),
        "enabled": bool(snippets),
    }


def evidence_hand(case: dict) -> dict:
    texts = [HAND[k] for k in case["hand_keys"] if k in HAND]
    return _pack_from_texts(texts, query=case.get("retrieval_query") or case["answer"], source="hand")


def evidence_slice(case: dict, slice_path: Path) -> dict:
    text = slice_path.read_text(encoding="utf-8")
    return _pack_from_texts([text], query=case.get("retrieval_query") or case["answer"], source="slice")


def evidence_retrieval(case: dict) -> dict:
    from knowledge.api import retrieve

    q = case.get("retrieval_query") or case["answer"]
    pack = retrieve(q, max_snippets=3, use_wiki=False, use_local=True, local_chars=900)
    pack = dict(pack)
    pack["enabled"] = bool(pack.get("snippets"))
    # normalize shape for judge
    return pack


def grade(case: dict, got: str | None) -> str:
    if got is None:
        return "NOJSON"
    expect = case["expect"]
    ok = tuple(expect) if isinstance(expect, (tuple, list)) else (expect,)
    fail_on = tuple(case.get("fail_on") or ())
    if got in ok:
        return "OK"
    if fail_on and got in fail_on:
        return "FAIL"
    if got == "uncertain" and "incorrect" in ok:
        return "WARN"  # soft miss on a case that needed incorrect
    if got == "uncertain":
        return "WARN"
    if got not in ok and "incorrect" in ok:
        return "FAIL"
    if got == "incorrect" and "incorrect" not in ok:
        return "FAIL"
    return "FAIL"


def run_one(case, mode, core, T, slice_path: Path):
    if mode == "hand":
        ev = evidence_hand(case)
    elif mode == "slice":
        ev = evidence_slice(case, slice_path)
    elif mode == "retrieval":
        ev = evidence_retrieval(case)
    else:
        raise ValueError(mode)

    st = T.default_state()
    st["learner"]["id"] = "ablation"
    T.ensure_subject(st, "ems", "EMS")
    T.ensure_concept(st, "ems", "ems")
    a = st["active_session"]
    a.update({
        "active": True,
        "subject_id": "ems",
        "current_concept_id": "ems",
        "current_activity": "EXPLANATION",
        "open_threads": [{
            "id": "t1",
            "q": case["question"],
            "status": "open",
            "tries": 1,
            "activity": "EXPLANATION",
            "premises": [],
        }],
        "turn_intent": "challenges_tutor" if case["kind"] == "challenge" else "answer",
        "turn_correctness": "unknown",
    })
    conv = [{"role": "assistant", "content": case["question"]}]
    t0 = time.time()
    j = core._judge_turn(st, conv, case["answer"], evidence=ev) or {}
    sec = round(time.time() - t0, 1)
    meta = a.get("_judge_meta") or {}
    return j, sec, ev, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", default="hand,retrieval,slice", help="comma list: hand,retrieval,slice")
    ap.add_argument("--case", default="", help="only this case id")
    ap.add_argument("--slice", type=Path, default=ROOT / "tests" / "fixtures" / "ems_truth_slice.md")
    ap.add_argument("--style", default="cot_json")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--host", default="")
    args = ap.parse_args()

    if args.host:
        import os
        os.environ["OLLAMA_HOST"] = args.host

    import core
    import tutor as T
    import llm

    core.JUDGE_STYLE = args.style.strip().lower()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if "slice" in modes and not args.slice.exists():
        print(f"ERROR: slice file missing: {args.slice}", file=sys.stderr)
        sys.exit(2)

    # warm-up
    try:
        t0 = time.time()
        llm.ask_model([{"role": "user", "content": "ok"}], stream=False, think=False, num_predict=4)
        print(f"warm-up: {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"warm-up failed ({e})")

    cases = [c for c in CASES if not args.case or c["id"] == args.case]
    # matrix: case x mode
    print(f"\nstyle={core.JUDGE_STYLE}  slice={args.slice} ({args.slice.stat().st_size if args.slice.exists() else 0} bytes)")
    print(f"{'case':22s} {'mode':10s} {'expect':24s} {'got':12s} {'grade':6s} {'sec':>5s}  n_snip  reason")

    fails = 0
    rows = []
    for c in cases:
        for mode in modes:
            j, sec, ev, meta = run_one(c, mode, core, T, args.slice)
            got = j.get("verdict")
            g = grade(c, got)
            if g == "FAIL":
                fails += 1
            n = len(ev.get("snippets") or [])
            exp = c["expect"]
            exp_s = "/".join(exp) if isinstance(exp, (tuple, list)) else str(exp)
            reason = str(j.get("reason") or "")[:70]
            print(
                f"{c['id']:22s} {mode:10s} {exp_s:24s} {str(got):12s} {g:6s} {sec:5.1f}  {n:6d}  {reason}"
                + ("  [NOJSON]" if meta.get("failed") else "")
                + ("  [TRUNC]" if meta.get("truncated") else "")
                + ("  [quote↓]" if j.get("downgraded") else "")
            )
            if args.verbose:
                print(f"{'':22s} analysis: {j.get('analysis') or '-'}")
                print(f"{'':22s} support:  {j.get('support') or '-'}")
                if mode == "retrieval":
                    for s in (ev.get("snippets") or [])[:3]:
                        print(f"{'':22s} snip: {(s.get('text') or '')[:120].replace(chr(10), ' ')}")
            rows.append((c["id"], mode, g, got))

    # compact matrix per case
    print("\n--- matrix (OK / WARN / FAIL) ---")
    mode_list = modes
    print(f"{'case':22s} " + " ".join(f"{m:10s}" for m in mode_list))
    for c in cases:
        cells = []
        for m in mode_list:
            hit = next((r for r in rows if r[0] == c["id"] and r[1] == m), None)
            cells.append((hit[2] if hit else "?")[:10].ljust(10))
        print(f"{c['id']:22s} " + " ".join(cells))

    print(
        "\nReading:\n"
        "  hand OK, retrieval FAIL, slice OK  → retrieval/ranking problem\n"
        "  hand OK, slice FAIL               → judge reasoning / prompt (behavior)\n"
        "  all FAIL on ems-true-boost        → model rejects true paraphrase even with full text\n"
        "  all OK on ems-misconception       → false-accept path is closed under that evidence\n"
    )
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
