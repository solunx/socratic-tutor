"""
Shared non-streaming Ollama chat client (one place for host/model/think/JSON).

Used by knowledge.contextual, verify.neutral_fallback, verify.evidence_bag, and
optionally by other tools. The tutor interactive path still lives in ``llm.py``
(streaming + JSON retry); both share the same env defaults.

Env
---
* OLLAMA_HOST          default http://localhost:11434
* TUTOR_MODEL / OLLAMA_MODEL  default model name
* All callers may override model / think / num_predict per call

Industry note (Ollama + Qwen3, 2025–2026): ``think`` must be a *top-level*
field on /api/chat. Leaving it on fills ``message.thinking`` and leaves
``message.content`` empty — a known failure mode for short JSON answers.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.8:27b"


def ollama_host() -> str:
    return (os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")


def default_model() -> str:
    return (
        os.environ.get("TUTOR_MODEL")
        or os.environ.get("OLLAMA_MODEL")
        or DEFAULT_MODEL
    ).strip()


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.I).strip()


def message_text(data: dict[str, Any] | None) -> str:
    """Best-effort final answer from an Ollama /api/chat JSON body."""
    if not isinstance(data, dict):
        return ""
    msg = data.get("message") if isinstance(data.get("message"), dict) else {}
    content = (msg.get("content") or data.get("response") or "") or ""
    thinking = (msg.get("thinking") or data.get("thinking") or "") or ""
    text = str(content).strip() or str(thinking).strip()
    return strip_think_tags(text)


def chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    think: bool = False,
    num_predict: int | None = 256,
    temperature: float | None = 0.0,
    timeout: float = 180.0,
    format: str | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Single non-streaming /api/chat call.

    Returns ``{"ok": bool, "content": str, "raw": dict|None, "error": str|None}``.
    Always sets top-level ``think`` (default False) for Qwen3 compatibility.
    """
    host = ollama_host()
    model_name = (model or default_model()).strip()
    opts: dict[str, Any] = dict(options or {})
    if temperature is not None and "temperature" not in opts:
        opts["temperature"] = temperature
    if num_predict is not None and "num_predict" not in opts:
        opts["num_predict"] = int(num_predict)

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "think": bool(think),
        "options": opts,
    }
    if format:
        payload["format"] = format

    try:
        r = requests.post(
            f"{host}/api/chat",
            json=payload,
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        logger.warning("llm_client.chat failed: %s", e)
        return {"ok": False, "content": "", "raw": None, "error": str(e)}

    content = message_text(data if isinstance(data, dict) else None)
    return {"ok": True, "content": content, "raw": data, "error": None}


def chat_json(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    think: bool = False,
    num_predict: int | None = 128,
    temperature: float | None = 0.0,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Like ``chat`` but asks for JSON format and tries to parse ``content``."""
    res = chat(
        messages,
        model=model,
        think=think,
        num_predict=num_predict,
        temperature=temperature,
        timeout=timeout,
        format="json",
    )
    parsed = None
    text = res.get("content") or ""
    if text:
        try:
            parsed = json.loads(text)
        except Exception:
            # crude extract object
            m = re.search(r"\{[\s\S]*\}", text)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = None
    res["parsed"] = parsed
    return res


__all__ = [
    "ollama_host",
    "default_model",
    "strip_think_tags",
    "message_text",
    "chat",
    "chat_json",
]
