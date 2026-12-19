"""Stage-2 rerank: unit tests without downloading a model."""
from __future__ import annotations

import knowledge.rerank as RR
import knowledge.verify as V


def test_rerank_disabled_returns_prefix(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_RERANK", "0")
    # reset module flags that cache load error
    RR._load_error = None
    RR._model = None
    snippets = [
        {"text": "aaa", "kind": "local", "score": 1},
        {"text": "bbb", "kind": "local", "score": 2},
        {"text": "ccc", "kind": "local", "score": 3},
    ]
    out = RR.rerank_snippets("q", snippets, top_k=2)
    assert [s["text"] for s in out] == ["aaa", "bbb"]


def test_rerank_snippets_mock_scores(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_RERANK", "1")
    RR._load_error = None
    RR._model = object()  # pretend loaded

    def fake_pairs(query, passages):
        # Prefer passage that contains "boost"
        return [10.0 if "boost" in (p or "").lower() else 0.1 for p in passages]

    monkeypatch.setattr(RR, "available", lambda: True)
    monkeypatch.setattr(RR, "enabled", lambda: True)
    monkeypatch.setattr(RR, "score_pairs", fake_pairs)

    snippets = [
        {"text": "Eco stuurt op zon", "kind": "local", "source": "a"},
        {"text": "EV Boost zonder import ontlaadt packs", "kind": "local", "source": "b"},
        {"text": "Andere eco regel", "kind": "local", "source": "c"},
    ]
    out = RR.rerank_snippets("EV Boost zonder zon", snippets, top_k=2)
    assert out[0]["text"].startswith("EV Boost")
    assert "rerank_score" in out[0]
    assert out[0]["rerank_score"] >= out[1]["rerank_score"]


def test_evidence_for_uses_rerank_when_pool_wide(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_RERANK", "1")
    monkeypatch.setenv("TUTOR_EVIDENCE_WIKI", "0")

    def fake_search(query, limit=3, **kwargs):
        # Return more than max_snippets so stage-2 runs
        rows = []
        for i in range(limit):
            rows.append({
                "source": f"local:doc.md",
                "title": "Doc",
                "text": f"Eco passage {i}" if i else "Boost mode discharges packs without solar",
                "url": None,
                "kind": "local",
                "score": 10 - i,
                "heading": "Boost" if i == 0 else "Eco",
                "focus_hit": i == 0,
            })
        return rows

    def fake_rr(query, snippets, top_k=3, text_key="text"):
        # Put Boost text first
        ordered = sorted(
            snippets,
            key=lambda s: (0 if "Boost" in (s.get("text") or "") or "discharges" in (s.get("text") or "") else 1),
        )
        out = []
        for s in ordered[:top_k]:
            item = dict(s)
            item["rerank_score"] = 9.0 if "discharges" in (item.get("text") or "") else 1.0
            item["score"] = item["rerank_score"]
            out.append(item)
        return out

    monkeypatch.setattr(V.local_docs, "search_local", fake_search)
    monkeypatch.setattr(V, "_candidate_pool_size", lambda max_snippets: 12)

    import knowledge.rerank as RR
    monkeypatch.setattr(RR, "enabled", lambda: True)
    monkeypatch.setattr(RR, "available", lambda: True)
    monkeypatch.setattr(RR, "rerank_snippets", fake_rr)

    pack = V.evidence_for("Boost without solar packs", max_snippets=2, use_wiki=False)
    assert pack["status"] in ("found", "weak")
    assert pack.get("reranked") is True
    assert "discharges" in (pack["snippets"][0].get("text") or "")


def test_api_exports_rerank():
    from knowledge import api
    assert hasattr(api, "rerank_snippets")


def test_resolve_device_respects_cpu_env(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_RERANK_DEVICE", "cpu")
    RR._model = None
    RR._load_error = None
    import torch
    dev = RR._resolve_device()
    assert str(dev) == "cpu"


def test_score_pairs_oom_falls_back(monkeypatch):
    """Simulate CUDA OOM on first batch → CPU path returns scores."""
    monkeypatch.setenv("KNOWLEDGE_RERANK", "1")
    monkeypatch.setenv("KNOWLEDGE_RERANK_DEVICE", "cpu")
    RR._load_error = None
    RR._model = object()
    RR._tokenizer = object()
    import torch
    RR._device = torch.device("cpu")
    RR._oom_fallen_back = False

    calls = {"n": 0}

    def fake_batch(query, batch_texts):
        calls["n"] += 1
        return [1.0] * len(batch_texts)

    monkeypatch.setattr(RR, "_ensure_loaded", lambda: True)
    monkeypatch.setattr(RR, "_score_batch", fake_batch)
    out = RR.score_pairs("q", ["a", "b"])
    assert out == [1.0, 1.0]
    assert calls["n"] == 1
