"""Tests for knowledge.contextual — Anthropic-style chunk enrichment."""
from __future__ import annotations

from knowledge import contextual as C


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_CONTEXTUAL", raising=False)
    assert C.enabled() is False


def test_enabled_env(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL", "1")
    assert C.enabled() is True


def test_enrich_chunks_passthrough_when_disabled(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL", "0")
    chunks = [{"text": "7. EV Boost, no import. De enige knop is de ampère.", "index": 0}]
    out = C.enrich_chunks("full document about EV Boost without import", chunks, doc_id="ems.md")
    assert len(out) == 1
    assert out[0]["text"] == chunks[0]["text"]
    assert out[0]["index_text"] == chunks[0]["text"]
    assert out[0].get("context") is None


def test_enrich_chunks_uses_llm_and_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL", "1")
    monkeypatch.setattr(C, "_CACHE_ROOT", tmp_path)

    calls = {"n": 0}

    def fake_llm(document, chunk):
        calls["n"] += 1
        return "This section describes EV Boost mode without grid import."

    monkeypatch.setattr(C, "_call_llm", fake_llm)

    doc = "EV Boost zonder import ontlaadt de packs tot de ingestelde rest."
    chunks = [{"text": "7. EV Boost, no import. De enige knop is de ampère.", "index": 0}]
    out = C.enrich_chunks(doc, chunks, doc_id="ems.md", use_cache=True)
    assert calls["n"] == 1
    assert out[0]["context"]
    assert out[0]["index_text"].startswith("[Context:")
    assert "EV Boost, no import" in out[0]["index_text"]
    # Original text preserved for citations
    assert out[0]["text"] == chunks[0]["text"]

    # Second call hits cache — no extra LLM
    out2 = C.enrich_chunks(doc, chunks, doc_id="ems.md", use_cache=True)
    assert calls["n"] == 1
    assert out2[0]["context"] == out[0]["context"]


def test_index_text_of_prefers_enriched():
    ch = {"text": "raw", "index_text": "[Context: about X]\nraw"}
    assert "Context" in C.index_text_of(ch)


def test_generate_context_none_when_disabled(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL", "0")
    assert C.generate_context("doc", "chunk") is None


def test_query_path_never_calls_llm(monkeypatch, tmp_path):
    """search_local / allow_llm=False must not hit Ollama on cache miss."""
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL", "1")
    monkeypatch.setattr(C, "_CACHE_ROOT", tmp_path)

    def boom(document, chunk):
        raise AssertionError("LLM must not be called on query path")

    monkeypatch.setattr(C, "_call_llm", boom)
    chunks = [{"text": "unseen chunk without cache", "index": 0}]
    out = C.enrich_chunks("document body", chunks, doc_id="x.md", allow_llm=False)
    assert out[0]["context"] is None
    assert out[0]["index_text"] == chunks[0]["text"]


def test_normalize_strips_think_tags():
    raw = "<think>internal reasoning</think>This chunk covers EV Boost without grid import."
    out = C._normalize_context_text(raw)
    assert out is not None
    assert "think" not in out.lower()
    assert "EV Boost" in out


def test_normalize_rejects_too_short():
    assert C._normalize_context_text("ok") is None
    assert C._normalize_context_text("") is None


def test_call_llm_sends_think_false(monkeypatch):
    """Payload must disable Qwen3 think mode so content is not empty."""
    captured = {}

    class FakeResp:
        def raise_for_status(self):
            return None
        def json(self):
            return {"message": {"content": "This section describes EV Boost no-import mode."}}

    def fake_post(url, json=None, timeout=None):
        captured["payload"] = json
        return FakeResp()

    import requests
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL", "1")
    out = C._call_llm("full document about EMS and EV Boost", "7. EV Boost, no import.")
    assert captured["payload"].get("think") is False
    assert out and "EV Boost" in out
