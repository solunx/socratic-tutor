#!/usr/bin/env python3
"""Add OpenAI-compatible backend (Strata) next to Ollama for tutor llm.py + llm_client.py.

Env:
  TUTOR_BACKEND=ollama|openai   (default ollama)
  TUTOR_API_BASE=http://127.0.0.1:8081/v1
  TUTOR_MODEL=qwen3.8-flash-next-iq3_s
  TUTOR_THINK=0
  TUTOR_NUM_CTX=65536   (optional; sent as extra when supported)
"""
from __future__ import annotations

from pathlib import Path

# ---------- llm_client.py ----------
client_path = Path("packages/rag_engine/llm_client.py")
ct = client_path.read_text(encoding="utf-8")

if "def chat_openai" in ct:
    print("llm_client: chat_openai already present")
else:
    # Append OpenAI helpers before __all__ or at end
    extra = r'''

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
'''
    # Rename existing chat to chat_ollama if needed
    if "def chat_ollama" not in ct and "def chat(" in ct:
        ct = ct.replace("def chat(", "def chat_ollama(", 1)
        # fix chat_json calling chat -> chat_ollama or leave chat dispatcher
        if "def chat_json" in ct and "chat(" in ct.split("def chat_json")[1][:800]:
            # chat_json will use dispatcher after we add chat()
            pass
    if "def chat_openai" not in ct:
        # Remove old chat if we already renamed - append openai + dispatcher
        # If chat already exists as dispatcher, only add chat_openai
        if "def chat_ollama" in ct and 'backend in ("openai"' not in ct:
            # strip any simple chat that is only ollama - we added rename
            pass
        # Insert before __all__
        if "__all__" in ct:
            ct = ct.replace(
                "\n__all__",
                extra + "\n__all__",
                1,
            )
        else:
            ct = ct + extra
        # Ensure __all__ exports
        if '"chat_openai"' not in ct and "__all__" in ct:
            ct = ct.replace(
                '"default_model"',
                '"default_model", "default_backend", "default_api_base", "chat_openai", "chat_ollama"',
                1,
            )
        client_path.write_text(ct, encoding="utf-8")
        print("llm_client: added OpenAI backend + dispatcher")
    else:
        print("llm_client: skip")

# ---------- tutor llm.py: non-stream OpenAI branch in ask_model ----------
llm_path = Path("packages/tutor_app/llm.py")
lt = llm_path.read_text(encoding="utf-8")

if "TUTOR_BACKEND" in lt and "chat/completions" in lt:
    print("llm.py: openai path already present")
else:
    marker = "def ask_model(messages, stream=None, on_response_delta=None, live_print=None, think=None, num_predict=None):"
    if marker not in lt:
        raise SystemExit("ask_model not found")
    # Inject backend helper near top after imports if needed
    if "def _inference_backend" not in lt:
        helper = '''
def _inference_backend() -> str:
    return (os.environ.get("TUTOR_BACKEND") or os.environ.get("LLM_BACKEND") or "ollama").strip().lower()


def _api_base() -> str:
    raw = (os.environ.get("TUTOR_API_BASE") or os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    if raw:
        return raw
    if _inference_backend() in ("openai", "strata"):
        return "http://127.0.0.1:8081/v1"
    return OLLAMA_HOST.rstrip("/") + "/v1"


def _ask_model_openai(messages, *, think_val, num_predict, temperature=None):
    """Non-stream OpenAI/Strata chat. Completions only; never use reasoning as content."""
    import time
    temp = TEMPERATURE if temperature is None else temperature
    model_name = MODEL_NAME
    base = _api_base()
    url = f"{base}/chat/completions"
    max_tokens = int(num_predict) if num_predict else MAX_OUTPUT_TOKENS
    body = {
        "model": model_name,
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if not think_val:
        body["reasoning_effort"] = "none"
        body["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.perf_counter()
    r = requests.post(url, json=body, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    elapsed = time.perf_counter() - t0
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or msg.get("thinking") or "")
    reasoning = str(reasoning).strip()
    # Tutor policy: never promote reasoning/CoT to learner-facing answer
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    stats = {
        "thinking_returned": bool(reasoning),
        "thinking_chars": len(reasoning),
        "eval_count": usage.get("completion_tokens"),
        "prompt_eval_count": usage.get("prompt_tokens"),
        "total_s": round(elapsed, 3),
        "prompt_eval_s": round(float(timings["prompt_ms"]) / 1000.0, 3) if timings.get("prompt_ms") is not None else None,
        "eval_s": round(float(timings["predicted_ms"]) / 1000.0, 3) if timings.get("predicted_ms") is not None else None,
        "load_s": None,
        "ttft_s": round(float(timings["prompt_ms"]) / 1000.0, 3) if timings.get("prompt_ms") is not None else None,
        "out_tok_per_s": timings.get("predicted_per_second"),
        "done_reason": choice.get("finish_reason"),
        "streamed": False,
        "model": data.get("model") or model_name,
        "backend": "openai",
        "think_requested": think_val,
        "json_retry": False,
    }
    return content, stats

'''
        # place after MODEL_NAME block / THINK
        if "def ask_model(" in lt:
            lt = lt.replace(marker, helper + "\n" + marker, 1)
        else:
            raise SystemExit("cannot inject helper")

    # At start of ask_model body, branch to openai for non-stream
    # Find think_val = line and after it inject branch
    needle = "think_val = _normalize_think(THINK if think is None else think)"
    if needle not in lt:
        raise SystemExit("think_val line not found")
    branch = """
    # OpenAI/Strata path (sim uses non-stream)
    if _inference_backend() in ("openai", "strata") and not (stream if stream is not None else STREAM):
        return _ask_model_openai(messages, think_val=think_val, num_predict=num_predict)
"""
    if "OpenAI/Strata path" not in lt:
        lt = lt.replace(needle, needle + branch, 1)

    llm_path.write_text(lt, encoding="utf-8")
    print("llm.py: OpenAI/Strata non-stream branch added")

compile(client_path.read_text(encoding="utf-8"), str(client_path), "exec")
compile(llm_path.read_text(encoding="utf-8"), str(llm_path), "exec")
print("syntax ok both")
