"""Single pedagogical move per turn (Neon #10).

Replaces stacked, often-conflicting directives (judge + thread + focus + …)
with one explicit move id + short instruction for the main LLM call.

Env:
  TUTOR_SINGLE_MOVE=1   default ON
  TUTOR_SINGLE_MOVE=0   legacy stacked directives
"""
from __future__ import annotations

import os
from typing import Any

# Stable move taxonomy (LearnLM / Socratic-style; no domain vocabulary)
MOVES = (
    "CONFRONT_MISCONCEPTION",  # claim false / challenge — surface contradiction
    "SCAFFOLD_HINT",           # stuck / asks_hint — smaller step
    "REVEAL_AND_CHECK",        # asks_reveal or force_full_teach — short fact + apply Q
    "ADVANCE_APPLY",           # correct & on-target — application / transfer
    "FOLLOW_LEARNER",          # off-target streak — drop line, follow their thread
    "CLARIFY_CLAIM",           # uncertain claim — one yes/no or precise restatement
    "CONTINUE_PROBE",          # default Socratic probe on the open gap
)

_INSTRUCTIONS = {
    "CONFRONT_MISCONCEPTION": (
        "PEDAGOGICAL MOVE = CONFRONT_MISCONCEPTION. "
        "The learner's checkable claim conflicts with the sources (claim=false or verdict=incorrect). "
        "FORBIDDEN: any approval or paraphrase that presents their contradicted claim as right "
        "(no 'you have the core', 'dat klopt', 'exactly', 'je hebt de kern', 'that's right' about that claim). "
        "FORBIDDEN: re-asking a previous curriculum / open-thread gap question that does not "
        "target this contradicted claim (do not fall back to an older 'what is the difference…' "
        "line while this claim is still open). "
        "In ≤3 short sentences: (1) state that this claim does not hold against the source/setup; "
        "(2) use ONE concrete source detail (or the provided COUNTER-QUOTE if present) as a short "
        "what-if / contrast puzzle — do NOT lecture the full answer; "
        "(3) ONE question that forces them to repair or abandon THIS claim. No lecture dump."
    ),
    "SCAFFOLD_HINT": (
        "PEDAGOGICAL MOVE = SCAFFOLD_HINT. "
        "Give the smallest useful clue (not the full answer), then ONE simpler "
        "question on the same open gap."
    ),
    "REVEAL_AND_CHECK": (
        "PEDAGOGICAL MOVE = REVEAL_AND_CHECK. "
        "Give ≤3 sentences of non-discoverable fact from the sources, then ONE "
        "apply/contrast question on a new case. Do not ask them to restate your lecture."
    ),
    "ADVANCE_APPLY": (
        "PEDAGOGICAL MOVE = ADVANCE_APPLY. "
        "Briefly confirm what is right, then ONE application / contrast / transfer "
        "question. Do not re-quiz the same fact."
    ),
    "FOLLOW_LEARNER": (
        "PEDAGOGICAL MOVE = FOLLOW_LEARNER. "
        "DROP the previous quiz line. First confirm specifically what they just said "
        "that is valid, then ONE question that builds on THEIR thread."
    ),
    "CLARIFY_CLAIM": (
        "PEDAGOGICAL MOVE = CLARIFY_CLAIM. "
        "Ask ONE precise yes/no or short restatement so the claim becomes checkable. "
        "Do not teach yet."
    ),
    "CONTINUE_PROBE": (
        "PEDAGOGICAL MOVE = CONTINUE_PROBE. "
        "Stay on the single open gap. ONE clear question; minimal talk before it."
    ),
}


def single_move_enabled() -> bool:
    v = (os.environ.get("TUTOR_SINGLE_MOVE", "1") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def select_pedagogical_move(state: dict[str, Any] | None) -> dict[str, str]:
    """
    Pure policy: map session signals → one move.

    Returns {id, instruction}. No LLM. Safe defaults.
    """
    act = (state or {}).get("active_session") or {}
    intent = str(act.get("turn_intent") or "").lower()
    judge = act.get("judge") if isinstance(act.get("judge"), dict) else {}
    verdict = str(judge.get("verdict") or "").lower()
    claim = str(judge.get("claim") or "").lower()
    responsive = str(judge.get("responsive") or "").lower()
    streak = int(act.get("off_target_streak") or 0)
    stuck = bool(act.get("stuck_signal") or act.get("force_scaffold"))
    force_teach = bool(act.get("force_full_teach"))

    move = "CONTINUE_PROBE"

    # Polarity first (Neon phase-22/26): never ADVANCE/SCAFFOLD/FOLLOW-away from a
    # contradicted claim — even on high off-target streak or soft partial wording.
    if claim == "false" or verdict == "incorrect":
        move = "CONFRONT_MISCONCEPTION"
    elif intent == "asks_reveal" or force_teach:
        move = "REVEAL_AND_CHECK"
    elif intent == "asks_hint" or stuck:
        move = "SCAFFOLD_HINT"
    elif intent == "challenges_tutor":
        move = "CONFRONT_MISCONCEPTION"
    elif streak >= 2 or (verdict == "off_target" and responsive == "no"):
        move = "FOLLOW_LEARNER"
    elif verdict == "uncertain" and claim in ("unverified", ""):
        move = "CLARIFY_CLAIM"
    elif verdict == "correct" and responsive in ("yes", "partly") and claim in ("true", "unverified"):
        move = "ADVANCE_APPLY"
    elif verdict == "partial" and claim == "true":
        move = "SCAFFOLD_HINT"
    elif verdict == "partial":
        # partial + unverified: probe, do not affirm
        move = "CONTINUE_PROBE"

    instruction = _INSTRUCTIONS.get(move, _INSTRUCTIONS["CONTINUE_PROBE"])
    # Productive-failure style: when confronting, attach grounded counter-quote if present
    # (from evidence_bag / NLI best premise). Domain-agnostic — quote is already verified.
    if move == "CONFRONT_MISCONCEPTION":
        judge = act.get("judge") if isinstance(act.get("judge"), dict) else {}
        quote = str(judge.get("counter_quote") or "").strip()
        if not quote:
            # fall back to support / nli best_premise on judge
            quote = str(judge.get("support") or "").strip()
            if not quote and isinstance(judge.get("nli"), dict):
                quote = str(judge["nli"].get("best_premise") or "").strip()
        if quote:
            quote = quote.replace("\n", " ").strip()[:220]
            instruction = (
                instruction
                + f' COUNTER-QUOTE (verbatim from sources; use only as what-if/contrast, do not expand beyond it): "{quote}"'
            )
    return {
        "id": move,
        "instruction": instruction,
    }


def apply_single_move_to_policy(policy: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any]:
    """
    Replace stacked reason directives with one pedagogical move instruction.
    Keeps base reason as secondary context (shortened).

    When CONFRONT_MISCONCEPTION is selected (claim=false / incorrect):
      - instruction is authoritative
      - open_thread_q is cleared so the previous curriculum gap is not re-injected
      - confront_lock is set for downstream gate/repair paths
    """
    if not single_move_enabled() or not isinstance(policy, dict):
        return policy
    if policy.get("reason") is None:
        return policy
    move = select_pedagogical_move(state)
    out = dict(policy)
    base = str(out.get("reason") or "").strip()
    # Keep base short — move instruction is authoritative
    if len(base) > 280:
        base = base[:277] + "…"
    out["pedagogical_move"] = move["id"]

    if move["id"] == "CONFRONT_MISCONCEPTION":
        # Lock confront: do not re-ask the previous open curriculum gap.
        out["open_thread_q"] = None
        out["confront_lock"] = True
        out["force"] = True
        # Park any open gap so gate_repair cannot re-inject it as the "target" question.
        act = (state or {}).get("active_session")
        if isinstance(act, dict):
            ot_q = None
            try:
                from tutor import get_open_thread  # type: ignore
                ot = get_open_thread(act)
                if isinstance(ot, dict):
                    ot_q = ot.get("q")
            except Exception:
                ot_q = None
            if ot_q and not act.get("parked_thread_q"):
                act["parked_thread_q"] = ot_q
            # Signal core gate_repair: prefer claim-repair over parked curriculum q
            act["confront_lock"] = True
        out["reason"] = (
            f"{move['instruction']} | "
            f"CONTEXT only (FORBIDDEN to re-ask a prior curriculum/gap question while "
            f"this contradicted claim is open): {base}"
        )
    else:
        out.pop("confront_lock", None)
        act = (state or {}).get("active_session")
        if isinstance(act, dict):
            act.pop("confront_lock", None)
        out["reason"] = f"{move['instruction']} | BASE (secondary): {base}"
    return out


__all__ = [
    "MOVES",
    "single_move_enabled",
    "select_pedagogical_move",
    "apply_single_move_to_policy",
]
