"""Unit tests for knowledge.hybrid / dense fusion (no GPU required)."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from knowledge.hybrid import rrf_fuse, hybrid_search, multi_query_search, enabled


def test_rrf_fuse_merges_and_prefers_consensus():
    a = [
        {"source": "local:x", "text": "alpha passage about solar", "heading": "A"},
        {"source": "local:x", "text": "beta passage about packs", "heading": "B"},
    ]
    b = [
        {"source": "local:x", "text": "beta passage about packs", "heading": "B"},
        {"source": "local:x", "text": "gamma only in dense", "heading": "C"},
    ]
    fused = rrf_fuse([a, b], top_k=3, k=60)
    assert len(fused) == 3
    # beta appears in both lists → highest RRF
    assert "packs" in (fused[0].get("text") or "")
    assert fused[0].get("rrf_score") is not None
    assert fused[0]["rrf_score"] >= fused[1]["rrf_score"]


def test_rrf_fuse_empty():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_rrf_fuse_single_list():
    only = [{"source": "s", "text": "one", "heading": "H"}]
    out = rrf_fuse([only], top_k=5)
    assert len(out) == 1
    assert out[0]["text"] == "one"


def test_hybrid_search_falls_back_to_sparse_when_dense_off(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_DENSE", "0")
    monkeypatch.setenv("KNOWLEDGE_HYBRID", "1")
    sparse_hits = [
        {
            "source": "local:demo.md",
            "title": "Demo",
            "text": "A generic rule about thresholds and reserves.",
            "kind": "local",
            "score": 4.0,
            "heading": "Rules",
        }
    ]
    with patch("knowledge.local_docs.search_local", return_value=sparse_hits):
        out = hybrid_search("thresholds and reserves", limit=3)
    assert len(out) == 1
    assert "thresholds" in out[0]["text"]


def test_hybrid_search_rrf_when_both_present(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_HYBRID", "1")
    # Same chunk_id on sparse excerpt vs dense full text → must fuse
    sparse_hits = [
        {"source": "local:a", "text": "sparse only", "heading": "S", "score": 3.0, "kind": "local", "chunk_id": "a:0"},
        {"source": "local:a", "text": "shared … excerpt window", "heading": "Both", "score": 2.0, "kind": "local", "chunk_id": "a:1"},
    ]
    dense_hits = [
        {"source": "local:a", "text": "shared chunk text full body", "heading": "Both", "dense_score": 0.9, "kind": "local", "chunk_id": "a:1"},
        {"source": "local:a", "text": "dense only paraphrase", "heading": "D", "dense_score": 0.8, "kind": "local", "chunk_id": "a:2"},
    ]
    with patch("knowledge.local_docs.search_local", return_value=sparse_hits):
        with patch("knowledge.dense.enabled", return_value=True):
            with patch("knowledge.dense.available", return_value=True):
                with patch("knowledge.dense.search_index", return_value=dense_hits) as dens:
                    out = hybrid_search("paraphrase query", limit=5, focus_tokens=["boost"])
                    assert dens.call_args.kwargs.get("focus_tokens") == ["boost"]
    assert len(out) >= 2
    # Shared chunk_id appears in both lists → highest RRF
    assert out[0].get("chunk_id") == "a:1"
    assert out[0].get("rrf_score") is not None


def test_rrf_prefers_chunk_id_over_divergent_text():
    """Sparse excerpt text ≠ dense full text; chunk_id still merges."""
    sparse = [{"source": "local:x", "text": "… packs boven reserve …", "chunk_id": "ems.md:3"}]
    dense = [{"source": "local:x", "text": "EV Boost zonder import ontlaadt de packs tot de ingestelde rest.", "chunk_id": "ems.md:3"}]
    fused = rrf_fuse([sparse, dense], top_k=3, k=60)
    assert len(fused) == 1
    assert fused[0]["chunk_id"] == "ems.md:3"
    assert fused[0]["rrf_score"] > 1.0 / 61  # credit from both lists


def test_expand_claim_queries_focus_and_only_if():
    from knowledge.hybrid import expand_claim_queries
    qs = expand_claim_queries(
        "EV Boost kan alleen als er zonneproductie is",
        focus_tokens=["boost"],
        focus_label="EV Boost",
    )
    assert qs[0].startswith("EV Boost kan alleen")
    joined = " || ".join(qs)
    assert "alleen als" in joined
    # Head without restrictive clause should appear
    assert any("alleen" not in q.lower() for q in qs[1:])


def test_multi_query_dedupes_and_fuses(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_DENSE", "0")
    calls: list[str] = []

    def fake_hybrid(q, **kwargs):
        calls.append(q)
        return [{
            "source": "local:x",
            "text": f"hit for {q}",
            "heading": q[:20],
            "kind": "local",
            "score": 1.0,
        }]

    with patch("knowledge.hybrid.hybrid_search", side_effect=fake_hybrid):
        out = multi_query_search(
            ["same claim", "same claim", "other phrasing"],
            limit=5,
        )
    assert calls == ["same claim", "other phrasing"]
    assert len(out) == 2


def test_hybrid_enabled_env(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_HYBRID", "0")
    assert enabled() is False
    monkeypatch.setenv("KNOWLEDGE_HYBRID", "1")
    assert enabled() is True
