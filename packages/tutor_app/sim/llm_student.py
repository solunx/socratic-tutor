"""
LLM-backed simulated learner (Neon §4.5 / §6).

Unlike the scripted ``sim.student.student_utterance``, this student:
  - reads the tutor's last message and tries to answer *that* question
  - stays in persona (knowledge level, style)
  - can assert misconceptions when intent is wrong_confident
  - does not play tutor / does not invent curriculum facts outside the sheet

Enable with SIM_STUDENT=llm (or --student llm). Falls back to scripted
student on LLM failure so batches never crash.

Env:
  SIM_STUDENT=script|llm          (default script)
  SIM_STUDENT_MODEL               (default: TUTOR_MODEL / qwen3.8:27b)
  OLLAMA_HOST
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from typing import Any

from sim.student import StudentMemory, student_utterance as scripted_utterance

logger = logging.getLogger(__name__)


def student_mode() -> str:
    v = (os.environ.get("SIM_STUDENT") or "script").strip().lower()
    if v in ("llm", "1", "true", "yes", "on"):
        return "llm"
    return "script"


def _ollama_host() -> str:
    return (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")


def _model() -> str:
    return (
        os.environ.get("SIM_STUDENT_MODEL")
        or os.environ.get("TUTOR_MODEL")
        or os.environ.get("OLLAMA_MODEL")
        or "qwen3.8:27b"
    ).strip()


def _sheet_lists(sheet: dict[str, Any]) -> dict[str, list[str]]:
    def as_list(key: str) -> list[str]:
        v = sheet.get(key) or []
        out: list[str] = []
        for x in v:
            if isinstance(x, dict):
                out.append(str(x.get("statement") or x.get("id") or x))
            else:
                out.append(str(x))
        return [s for s in out if s.strip()]

    return {
        "knows": as_list("knows"),
        "half": as_list("half_knows") or as_list("half"),
        "wrong": as_list("misconceptions") or as_list("wrong"),
    }


_INTENT_HINT = {
    "wrong_confident": (
        "State one misconception confidently as if it were fact. "
        "Do not hedge. You believe it."
    ),
    "partial": (
        "Show partial understanding: one correct fragment + honest uncertainty. "
        "Do not give the full correct rule."
    ),
    "hint_request": "Ask for a small hint; show you tried; stay on the tutor's question.",
    "stuck": "Admit you are stuck; ask for one step; stay on the tutor's topic.",
    "challenge": (
        "Challenge the tutor's last move briefly, but still address their content "
        "(mode distinction, numbers, etc.). Do not only say 'you keep asking…'."
    ),
    "already_said": (
        "You already answered; briefly restate and ask them to use a concrete example. "
        "Still acknowledge what they just asked."
    ),
    "answer": "Answer the tutor's last question using what you know from the lists.",
    "reveal_request": "Ask them to just tell you the answer, briefly.",
}


def _build_prompt(
    *,
    intent: str,
    sheet: dict[str, Any],
    tutor_last: str,
    persona: dict[str, Any],
) -> str:
    lists = _sheet_lists(sheet)
    topic = str(sheet.get("topic") or "this topic")
    name = str(persona.get("name") or "learner")
    level = str(persona.get("knowledge_level") or "beginner")
    style = str(persona.get("style") or "plain")
    intent_h = _INTENT_HINT.get(intent, _INTENT_HINT["answer"])

    def bullets(xs: list[str], n: int = 6) -> str:
        if not xs:
            return "(none)"
        return "\n".join(f"- {x}" for x in xs[:n])

    return f"""You role-play a human learner in a Socratic tutoring chat.

Persona: {name} | knowledge_level: {level} | style: {style}
Topic: {topic}

What you solidly know (may use when intent allows):
{bullets(lists["knows"])}

What you half-know (fuzzy, incomplete):
{bullets(lists["half"])}

Misconceptions you may hold (use when intent is wrong_confident):
{bullets(lists["wrong"])}

This turn intent: {intent}
Intent instructions: {intent_h}

Tutor's last message (respond to THIS; do not ignore it):
\"\"\"{(tutor_last or '').strip()[:1200]}\"\"\"

Rules:
- Write 1–3 short sentences as the learner (same language as the tutor message).
- Address the tutor's last question or scenario when there is one.
- Never act as the tutor; never give a full lecture.
- Do not invent technical rules outside the lists above unless intent is stuck/hint.
- No meta lines like "you keep asking about…" unless intent is challenge, and even then answer the content.
- Output ONLY the learner utterance, no quotes, no labels.
"""


def _backend() -> str:
    return (os.environ.get("TUTOR_BACKEND") or os.environ.get("LLM_BACKEND") or "ollama").strip().lower()


def _api_base() -> str:
    raw = (os.environ.get("TUTOR_API_BASE") or os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    if raw:
        return raw
    if _backend() in ("openai", "strata"):
        return "http://127.0.0.1:8081/v1"
    return _ollama_host() + "/v1"


def _llm_reply(prompt: str) -> str | None:
    """One learner utterance via Ollama (/api/chat) or Strata/OpenAI (/v1/chat/completions)."""
    messages = [
        {
            "role": "system",
            "content": "You only output the learner's next chat message. No preamble.",
        },
        {"role": "user", "content": prompt},
    ]
    try:
        if _backend() in ("openai", "strata"):
            body = {
                "model": _model(),
                "messages": messages,
                "temperature": 0.4,
                "max_tokens": 120,
                "stream": False,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                _api_base() + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = (msg.get("content") or "").strip()
            # never use reasoning_content as student voice
        else:
            body = {
                "model": _model(),
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.4, "num_predict": 120},
            }
            req = urllib.request.Request(
                _ollama_host() + "/api/chat",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data.get("message") or {}
            text = (msg.get("content") or "").strip()
        if not text:
            return None
        text = re.sub(r"^(Learner|Student|Leerling)\s*:\s*", "", text, flags=re.I)
        return text.strip()[:500] or None
    except Exception as ex:
        logger.warning("llm_student: LLM failed (%s)", ex)
        return None


def student_utterance(
    *,
    intent: str,
    sheet: dict[str, Any],
    tutor_last: str,
    persona: dict[str, Any],
    memory: StudentMemory | None = None,
) -> str:
    """
    Drop-in replacement for ``sim.student.student_utterance``.
    Uses LLM when SIM_STUDENT=llm; otherwise scripted path.
    """
    mem = memory or StudentMemory()
    if student_mode() != "llm":
        return scripted_utterance(
            intent=intent, sheet=sheet, tutor_last=tutor_last,
            persona=persona, memory=mem,
        )

    # Opening / empty tutor: scripted opening is fine
    if not (tutor_last or "").strip() or intent in ("rename_meta",):
        return scripted_utterance(
            intent=intent, sheet=sheet, tutor_last=tutor_last,
            persona=persona, memory=mem,
        )

    prompt = _build_prompt(
        intent=intent, sheet=sheet, tutor_last=tutor_last, persona=persona,
    )
    text = _llm_reply(prompt)
    if not text:
        return scripted_utterance(
            intent=intent, sheet=sheet, tutor_last=tutor_last,
            persona=persona, memory=mem,
        )
    return mem.mark(text)


__all__ = ["student_utterance", "student_mode", "StudentMemory"]
