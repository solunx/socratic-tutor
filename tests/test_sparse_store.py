"""Persistent FTS5 sparse store (Neon #8)."""
from pathlib import Path
import os
import tempfile

import pytest


def test_rebuild_and_search_roundtrip(tmp_path, monkeypatch):
    # Point docs + db at an isolated tree
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "alpha.md").write_text(
        "# Alpha\n\n"
        "The red widget opens only when the battery is above reserve.\n\n"
        "## Other\n\nUnrelated blue gadget material.\n",
        encoding="utf-8",
    )
    (docs / "beta.md").write_text(
        "# Beta\n\n"
        "Solar threshold starts the stationary unit at six amperes.\n",
        encoding="utf-8",
    )
    db = tmp_path / "sparse.sqlite"
    monkeypatch.setenv("TUTOR_KNOWLEDGE_DIR", str(docs))
    monkeypatch.setenv("KNOWLEDGE_SPARSE_DB", str(db))
    monkeypatch.setenv("KNOWLEDGE_SPARSE_STORE", "1")
    monkeypatch.setenv("KNOWLEDGE_CONTEXTUAL", "0")

    from knowledge import sparse_store
    # reload path helpers
    import importlib
    import knowledge.local_docs as ld
    importlib.reload(ld)
    importlib.reload(sparse_store)

    n = sparse_store.rebuild_index(db_path=db)
    assert n >= 2
    assert sparse_store.index_ready(db)
    st = sparse_store.stats(db)
    assert st["n_chunks"] >= 2

    hits = sparse_store.search("battery above reserve", limit=5, db_path=db)
    assert hits, "expected at least one hit"
    blob = " ".join(h.get("text") or "" for h in hits).lower()
    assert "reserve" in blob or "widget" in blob
    assert hits[0].get("sparse_backend") == "fts5"
    assert hits[0].get("chunk_id")


def test_disabled_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_SPARSE_STORE", "0")
    from knowledge import sparse_store
    assert sparse_store.search("anything", db_path=tmp_path / "x.sqlite") == []
