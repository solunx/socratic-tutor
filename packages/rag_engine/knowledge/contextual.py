"""
Contextual chunk enrichment (Anthropic Contextual Retrieval, 2024).

At ingest time, prepend a short LLM-written situating prefix to each chunk
so sparse (BM25/keyword) and dense indexes see document context that the
raw chunk lost when split.

Industry pattern:
  - One-time (or cached) cost at index build — not at query time
  - Prefix is for *retrieval only*; citations still use the original text
  - No per-tenant finetuning; works for any document set

Env
---
* ``KNOWLEDGE_CONTEXTUAL=1``     — enable (default off until explicitly on)
* ``KNOWLEDGE_CONTEXTUAL_MODEL`` — Ollama model (default: same as tutor / qwen3.8:27b)
* ``OLLAMA_HOST``                — default http://localhost:11434
* ``KNOWLEDGE_CONTEXTUAL_MAX_DOC_CHARS`` — doc window fed to the LLM (default 12000)

Cache: ``knowledge/.cache/contextual/{doc_fp}/{chunk_hash}.txt``
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CACHE_ROOT = Path(__file__).resolve().parent / ".cache" / "contextual"

_DEFAULT_MODEL = os.environ.get(
    "KNOWLEDGE_CONTEXTUAL_MODEL",
    os.environ.get("TUTOR_MODEL", "qwen3.8:27b"),
).strip()

# Anthropic-style situating prompt. Language is deliberately not fixed:
# the model must mirror the document/chunk language (NL/EN/FR/…) so BM25
# and dense retrieval share the same token space as user queries.
_PROMPT = """\
<document>
{document}
</document>
Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>
Write a short succinct context (1–2 sentences) that situates this chunk within the overall document, so search can find it.
Rules:
- Write in the same language as the document and chunk (if the chunk is Dutch, write Dutch; if English, write English; same for any other language).
- Name the section or topic and the key concepts or rules that appear in the chunk itself (terms a reader would search for).
- Describe only what the document already states — do not add facts that are not in the document.
- Do not start with meta phrases like "This chunk is…" / "This section…" unless needed; prefer content-bearing situating text.
- Answer only with the succinct context and nothing else."""


def enabled() -> bool:
    v = os.environ.get("KNOWLEDGE_CONTEXTUAL", "0").strip().lower()
    return v in ("1", "true", "yes", "on")


def _ollama_host() -> str:
    return (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")


def _max_doc_chars() -> int:
    raw = os.environ.get("KNOWLEDGE_CONTEXTUAL_MAX_DOC_CHARS", "12000")
    try:
        return max(2000, int(raw))
    except (TypeError, ValueError):
        return 12000


def _doc_window(document: str, chunk: str = "") -> str:
    """Fit document into the LLM window.

    Long docs: prefer a window *centered on the chunk* so middle sections are
    not invisible (head+tail alone biases prefixes to intro/outro).
    Fallback: head + mid + tail thirds.
    """
    doc = (document or "").strip()
    limit = _max_doc_chars()
    if len(doc) <= limit:
        return doc

    ch = (chunk or "").strip()
    idx = -1
    if ch:
        for n in (120, 80, 40):
            probe = " ".join(ch.split())[:n]
            if len(probe) >= 12:
                idx = doc.find(probe)
                if idx < 0:
                    idx = doc.find(ch[: min(n, len(ch))])
            if idx >= 0:
                break
    if idx >= 0:
        start = max(0, idx - limit // 3)
        end = min(len(doc), start + limit)
        start = max(0, end - limit)
        prefix = "…\n" if start > 0 else ""
        suffix = "\n…" if end < len(doc) else ""
        return prefix + doc[start:end] + suffix

    body = max(400, (limit - 80) // 3)
    mid_start = max(0, (len(doc) - body) // 2)
    return (
        doc[:body]
        + "\n\n[...]\n\n"
        + doc[mid_start : mid_start + body]
        + "\n\n[...]\n\n"
        + doc[-body:]
    )


def _chunk_hash(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8", errors="replace")).hexdigest()[:16]


def _doc_fp(doc_id: str, document: str) -> str:
    h = hashlib.sha1()
    h.update((doc_id or "").encode("utf-8", errors="replace"))
    h.update(b"|")
    h.update((document or "").encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]


def _cache_path(doc_fp: str, chunk_hash: str) -> Path:
    return _CACHE_ROOT / doc_fp / f"{chunk_hash}.txt"


def _read_cache(doc_fp: str, chunk_hash: str) -> str | None:
    p = _cache_path(doc_fp, chunk_hash)
    if not p.is_file():
        return None
    try:
        t = p.read_text(encoding="utf-8").strip()
        return t or None
    except Exception:
        return None


def _write_cache(doc_fp: str, chunk_hash: str, context: str) -> None:
    p = _cache_path(doc_fp, chunk_hash)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text((context or "").strip() + "\n", encoding="utf-8")
    except Exception:
        logger.exception("knowledge.contextual: cache write failed")


def _strip_think_tags(text: str) -> str:
    """Remove Qwen/DeepSeek-style <think>…</think> blocks if present."""
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.I).strip()


def _normalize_context_text(raw: str) -> str | None:
    """Clean model output into a short situating prefix, or None if unusable."""
    text = _strip_think_tags(raw or "")
    text = re.sub(r"^```\w*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(
        r"^(context|samenvatting|summary|situating context)\s*:\s*",
        "",
        text,
        flags=re.I,
    )
    text = " ".join(text.split())
    if len(text) < 12:
        return None
    if len(text) > 400:
        text = text[:400].rsplit(" ", 1)[0] + "…"
    return text


def _extract_message_text(data: dict) -> str:
    """Pull final answer text from Ollama /api/chat (and quirky variants).

    Qwen3 / thinking models (2025–2026 Ollama):
      - prefer message.content
      - fall back to message.thinking when think:false was ignored
      - also check reasoning / reasoning_content (OpenAI-compat bleed-through)
    """
    message = data.get("message") if isinstance(data, dict) else None
    if not isinstance(message, dict):
        message = {}
    candidates = [
        message.get("content"),
        message.get("thinking"),
        message.get("reasoning"),
        message.get("reasoning_content"),
        data.get("response"),  # /api/generate shape if misrouted
        data.get("thinking"),
    ]
    for c in candidates:
        s = str(c or "").strip()
        if s:
            return s
    return ""


def _debug_dump_raw(payload: dict, data: dict | None, err: str | None = None) -> None:
    """Optional raw dump when KNOWLEDGE_CONTEXTUAL_DEBUG=1."""
    flag = os.environ.get("KNOWLEDGE_CONTEXTUAL_DEBUG", "").strip().lower()
    if flag not in ("1", "true", "yes", "on"):
        return
    try:
        import json
        from datetime import datetime, timezone

        dump_dir = _CACHE_ROOT / "_debug"
        dump_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        path = dump_dir / f"ollama_{ts}.json"
        path.write_text(
            json.dumps(
                {"error": err, "request_model": payload.get("model"), "response": data},
                ensure_ascii=False,
                indent=2,
                default=str,
            )[:50000],
            encoding="utf-8",
        )
        logger.warning("knowledge.contextual: debug dump → %s", path)
    except Exception:
        pass


def _call_llm(document: str, chunk: str) -> str | None:
    """Single Ollama call via shared ``llm_client``; returns plain context or None."""
    from llm_client import chat

    model = _DEFAULT_MODEL
    prompt = _PROMPT.format(
        document=_doc_window(document, chunk),
        chunk=(chunk or "").strip()[:2000],
    )
    num_predict = int(os.environ.get("KNOWLEDGE_CONTEXTUAL_NUM_PREDICT", "512"))
    timeout = int(os.environ.get("KNOWLEDGE_CONTEXTUAL_TIMEOUT", "180"))
    res = chat(
        [{"role": "user", "content": prompt}],
        model=model,
        think=False,
        num_predict=max(64, num_predict),
        temperature=0.0,
        timeout=timeout,
    )
    raw = res.get("content") or ""
    text = _normalize_context_text(raw)
    if text is None:
        preview = (raw or "")[:200].replace("\n", " ")
        logger.warning(
            "knowledge.contextual: empty/short context from %s (preview=%r err=%s)",
            model,
            preview,
            res.get("error"),
        )
        _debug_dump_raw(
            {"model": model, "think": False},
            res.get("raw"),
            err=res.get("error") or "empty_or_short",
        )
        return None
    return text



def generate_context(
    document: str,
    chunk: str,
    *,
    doc_id: str = "",
    use_cache: bool = True,
    allow_llm: bool = True,
) -> str | None:
    """
    Return a short situating prefix for ``chunk`` within ``document``, or None.

    Cached by (doc content fingerprint, chunk hash). Never raises.

    ``allow_llm=False`` → cache lookup only (safe for query-time paths).
    Ingest / reindex should use ``allow_llm=True`` once.
    """
    if not enabled():
        return None
    chunk = (chunk or "").strip()
    document = (document or "").strip()
    if not chunk or not document:
        return None

    doc_fp = _doc_fp(doc_id, document)
    ch = _chunk_hash(chunk)
    if use_cache:
        hit = _read_cache(doc_fp, ch)
        if hit is not None:
            return hit

    if not allow_llm:
        return None

    ctx = _call_llm(document, chunk)
    if ctx and use_cache:
        _write_cache(doc_fp, ch, ctx)
    return ctx


def enrich_chunks(
    document: str,
    chunks: list[dict[str, Any]],
    *,
    doc_id: str = "",
    use_cache: bool = True,
    allow_llm: bool = True,
) -> list[dict[str, Any]]:
    """
    Return a new chunk list with retrieval text enriched.

    Each output chunk keeps:
      - ``text``       — original display/citation text (unchanged)
      - ``index_text`` — ``[Context: …]\n{text}`` when enrichment succeeds,
                         else same as ``text``
      - ``context``    — the prefix string or None

    **Ingest / reindex:** ``allow_llm=True`` (default) — may call Ollama once
    per uncached chunk, then disk-cache.

    **Query path (search_local):** ``allow_llm=False`` — cache only, never
    block on the LLM. Missing cache → index_text equals original text.

    Safe when disabled or LLM unavailable: ``index_text == text``.
    """
    out: list[dict[str, Any]] = []
    for ch in chunks or []:
        item = dict(ch)
        raw = (item.get("text") or "").strip()
        ctx = (
            generate_context(
                document,
                raw,
                doc_id=doc_id,
                use_cache=use_cache,
                allow_llm=allow_llm,
            )
            if raw
            else None
        )
        item["context"] = ctx
        if ctx:
            item["index_text"] = "[Context: " + ctx + "]\n" + raw
        else:
            item["index_text"] = raw
        out.append(item)
    return out


def index_text_of(chunk: dict[str, Any]) -> str:
    """Text to feed BM25 / dense embedders."""
    return (chunk.get("index_text") or chunk.get("text") or "").strip()


__all__ = [
    "enabled",
    "enrich_chunks",
    "generate_context",
    "index_text_of",
]
