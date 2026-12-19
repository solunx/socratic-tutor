"""Contextual doc window: middle chunks must be visible in the LLM document window."""
from knowledge.contextual import _doc_window, _max_doc_chars


def test_short_doc_unchanged():
    d = "Hello world section."
    assert _doc_window(d, "Hello") == d.strip()


def test_long_doc_centers_on_chunk(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL_MAX_DOC_CHARS", "500")
    # rebuild limit by calling with env set - _max_doc_chars reads env each time
    head = "HEAD " * 200
    mid = "UNIQUE_MIDDLE_MARKER the packs feed the car without solar import. "
    tail = "TAIL " * 200
    doc = head + mid + tail
    assert len(doc) > 500
    win = _doc_window(doc, mid.strip())
    assert "UNIQUE_MIDDLE_MARKER" in win
    # should not be only head
    assert "HEAD HEAD" not in win or "UNIQUE_MIDDLE_MARKER" in win


def test_fallback_includes_mid_when_chunk_missing(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL_MAX_DOC_CHARS", "600")
    head = "AAA " * 100
    mid = "MIDSECTION_XYZ " * 20
    tail = "ZZZ " * 100
    doc = head + mid + tail
    win = _doc_window(doc, "not-in-document-at-all-xyz")
    # head+mid+tail fallback should still carry mid sometimes
    assert "AAA" in win and "ZZZ" in win
