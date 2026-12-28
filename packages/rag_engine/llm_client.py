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


def chat_ollama(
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



# --- OpenAI-compatible (Strata, Ollama /v1, etc.) ---------------------------------

def default_backend() -> str:
    return (os.environ.get("TUTOR_BACKEND") or os.environ.get("LLM_BACKEND") or "ollama").strip().lower()


def default_api_base() -> str:
    raw = (os.environ.get("TUTOR_API_BASE") or os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    if raw:
        return raw
    if default_backend() in ("openai", "strata"):
        return "http://127.0.0.1:8081/v1"
    return default_host() + "/v1"


def chat_openai(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.4,
    think: bool = False,
    num_predict: int | None = None,
    timeout: float = 900.0,
    api_base: str | None = None,
) -> tuple[str, dict]:
    """Non-stream OpenAI /v1/chat/completions (Strata). Never promote reasoning to content."""
    import time
    import requests

    base = (api_base or default_api_base()).rstrip("/")
    model_name = (model or default_model()).strip()
    url = f"{base}/chat/completions"
    max_tokens = int(num_predict) if num_predict else 1400
    body: dict = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    # Best-effort disable reasoning/CoT on Strata / Qwen-style servers
    if not think:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}

    t0 = time.perf_counter()
    r = requests.post(url, json=body, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    elapsed = time.perf_counter() - t0

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or msg.get("thinking") or "")
    reasoning = str(reasoning).strip()
    # Tutor policy: never use reasoning as the answer
    text = strip_think_tags(content)

    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    stats = {
        "model": data.get("model") or model_name,
        "backend": "openai",
        "think_requested": bool(think),
        "thinking_returned": bool(reasoning),
        "thinking_chars": len(reasoning),
        "eval_count": usage.get("completion_tokens"),
        "prompt_eval_count": usage.get("prompt_tokens"),
        "total_s": round(elapsed, 3),
        "ttft_s": None,
        "out_tok_per_s": None,
        "done_reason": choice.get("finish_reason"),
        "streamed": False,
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
    }
    if stats["eval_count"] and timings.get("predicted_ms"):
        try:
            stats["out_tok_per_s"] = round(
                float(stats["eval_count"]) / (float(timings["predicted_ms"]) / 1000.0), 1
            )
        except Exception:
            pass
    if timings.get("prompt_ms") is not None:
        try:
            stats["ttft_s"] = round(float(timings["prompt_ms"]) / 1000.0, 3)
        except Exception:
            pass
    return text, stats


def chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.4,
    think: bool = False,
    num_predict: int | None = None,
    timeout: float = 900.0,
    **kwargs,
):
    """Dispatch ollama vs openai from TUTOR_BACKEND."""
    backend = default_backend()
    if backend in ("openai", "strata"):
        return chat_openai(
            messages,
            model=model,
            temperature=temperature,
            think=think,
            num_predict=num_predict,
            timeout=timeout,
            api_base=kwargs.get("api_base"),
        )
    # existing ollama path — call original body if we renamed
    return chat_ollama(
        messages,
        model=model,
        temperature=temperature,
        think=think,
        num_predict=num_predict,
        timeout=timeout,
    )

__all__ = [
    "ollama_host",
    "default_model", "default_backend", "default_api_base", "chat_openai", "chat_ollama",
    "strip_think_tags",
    "message_text",
    "chat",
    "chat_json",
]
