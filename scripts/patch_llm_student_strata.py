#!/usr/bin/env python3
"""Replace _llm_reply in sim/llm_student.py with Ollama + OpenAI/Strata dual path."""
from __future__ import annotations

from pathlib import Path

p = Path("packages/tutor_app/sim/llm_student.py")
t = p.read_text(encoding="utf-8")

# Ensure clean file (user should have restored from .bak)
if "SyntaxError" in t:
    raise SystemExit("file still broken; restore from .bak first")

old = '''def _llm_reply(prompt: str) -> str | None:
    body = {
        "model": _model(),
        "messages": [
            {
                "role": "system",
                "content": "You only output the learner's next chat message. No preamble.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.4, "num_predict": 120},
    }
    try:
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
        # never use thinking for student voice
        if not text:
            return None
        # strip accidental labels
        text = re.sub(r"^(Learner|Student|Leerling)\\s*:\\s*", "", text, flags=re.I)
        return text.strip()[:500] or None
    except Exception as ex:
        logger.warning("llm_student: Ollama failed (%s)", ex)
        return None
'''

new = '''def _backend() -> str:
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
        text = re.sub(r"^(Learner|Student|Leerling)\\s*:\\s*", "", text, flags=re.I)
        return text.strip()[:500] or None
    except Exception as ex:
        logger.warning("llm_student: LLM failed (%s)", ex)
        return None
'''

if old not in t:
    # try without double-escaped re
    old2 = old.replace("\\\\s", "\\s")
    new2 = new.replace("\\\\s", "\\s")
    if old2 in t:
        t = t.replace(old2, new2, 1)
    else:
        # fuzzy: find def _llm_reply through next def student_utterance
        start = t.find("def _llm_reply(")
        end = t.find("\ndef student_utterance(", start)
        if start < 0 or end < 0:
            raise SystemExit("could not find _llm_reply block — is file restored from .bak?")
        t = t[:start] + new.replace("\\\\s", "\\s") + "\n\n" + t[end + 1 :]  # end points at \ndef...
        # t[end:] starts with \ndef — we used end+1 wrong
        # Fix: end is index of \n before def student
        t = p.read_text(encoding="utf-8")
        start = t.find("def _llm_reply(")
        end = t.find("\ndef student_utterance(", start)
        if start < 0 or end < 0:
            raise SystemExit("find failed")
        t = t[:start] + new.replace("\\\\s", "\\s") + t[end:]
else:
    t = t.replace(old, new.replace("\\\\s", "\\s"), 1)

compile(t, str(p), "exec")
p.write_text(t, encoding="utf-8")
print("patched _llm_reply for ollama|openai/strata")
