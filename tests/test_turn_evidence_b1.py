"""B1 — query building, inject, footer (no live network)."""
from tutor_adapters.turn_evidence import (
    query_for_turn,
    query_for_verify,
    sources_payload,
    format_sources_footer,
    inject_evidence_into_messages,
    gather_turn_evidence,
    snippets_for_verify,
)


def test_query_includes_learner_and_concept():
    st = {"active_session": {
        "subject_id": "zon",
        "current_concept_id": "pp_keten",
        "open_threads": [{
            "q": "Welke keten domineert?",
            "status": "open",
            "gap_card": {"key": "dichtheid ratio", "target": "pp vs cno"},
            "premises": ["zelfde T"],
        }],
    }}
    q = query_for_turn(st, "de verhouding blijft gelijk")
    assert "verhouding" in q.lower() or "gelijk" in q.lower()
    assert "pp" in q.lower() or "keten" in q.lower() or "domineert" in q.lower()


def test_footer_and_payload():
    pack = {
        "status": "found",
        "snippets": [{
            "kind": "local", "title": "PP", "source": "local:pp_keten.md",
            "text": "Stap 1 p+p.", "url": None,
        }],
    }
    src = sources_payload(pack)
    assert src[0]["source"] == "local:pp_keten.md"
    foot = format_sources_footer(pack)
    assert "Bronnen:" in foot and ("pp_keten" in foot or "local:pp" in foot)


def test_inject_appends_to_system():
    msgs = [{"role": "system", "content": "BASE"}, {"role": "user", "content": "hi"}]
    pack = {
        "status": "found",
        "wiki_ok": False,
        "local_ok": True,
        "query": "pp",
        "snippets": [{"kind": "local", "title": "PP", "source": "local:x", "text": "hello evidence", "url": None}],
    }
    inject_evidence_into_messages(msgs, pack)
    assert "SOURCE EVIDENCE" in msgs[0]["content"]
    assert "hello evidence" in msgs[0]["content"]


def test_inject_skips_not_found():
    msgs = [{"role": "system", "content": "BASE"}]
    inject_evidence_into_messages(msgs, {"status": "not_found", "snippets": []})
    assert msgs[0]["content"] == "BASE"


def test_gather_respects_disable(monkeypatch):
    monkeypatch.setenv("TUTOR_EVIDENCE", "0")
    pack = gather_turn_evidence(
        {"active_session": {"current_concept_id": "pp_keten"}},
        "deuterium stap",
    )
    assert pack.get("status") == "not_found"
    assert pack.get("enabled") is False


def test_sources_payload_dedupes_same_local_doc():
    from tutor_adapters.turn_evidence import sources_payload, format_sources_footer
    pack = {
        "status": "found",
        "snippets": [
            {"kind": "local", "source": "local:ems.md", "title": "A", "text": "chunk one about eco"},
            {"kind": "local", "source": "local:ems.md", "title": "A", "text": "chunk two about boost"},
            {"kind": "local", "source": "local:other.md", "title": "B", "text": "other doc"},
        ],
    }
    src = sources_payload(pack)
    paths = [s.get("source") for s in src]
    assert paths.count("local:ems.md") == 1
    assert "local:other.md" in paths
    foot = format_sources_footer(pack)
    assert foot.count("[local] ems.md") == 1


def test_query_for_verify_is_claim_first_no_tutor_gap():
    """Verify retrieval must not pull the tutor question / bulky gap into the query."""
    state = {
        "active_session": {
            "subject_id": "ems",
            "focus_mode": {"id": "ev_boost", "label": "EV Boost"},
            "open_threads": [{
                "status": "open",
                "q": "Wat is voor jou het verschil tussen gewone eco en EV Boost in één zin?",
                "gap_card": {
                    "key": "Clarify the direction of energy flow in EV Boost mode.",
                    "target": "boost discharge",
                },
                "premises": ["packs op 0.4 kWh", "zon 500 W"],
            }],
        }
    }
    claim = "Bij EV Boost mag de auto laden zonder zon zolang de packs boven de reserve zitten."
    qv = query_for_verify(state, claim)
    assert "laden zonder zon" in qv or "reserve" in qv
    assert "EV Boost" in qv  # focus or claim
    assert "Clarify the direction" not in qv
    assert "0.4 kWh" not in qv
    assert "zon 500" not in qv
    # claim text should appear before optional subject tail
    assert qv.index("Bij EV Boost") < qv.index("ems") if "ems" in qv else True


def test_snippets_for_verify_prefers_verify_path():
    pack = {
        "snippets": [{"kind": "local", "text": "lesson eco chunk"}],
        "verify_snippets": [{"kind": "local", "text": "claim-first boost chunk"}],
    }
    got = snippets_for_verify(pack)
    assert len(got) == 1
    assert "boost" in got[0]["text"]


def test_select_verify_prefers_rerank_and_focus():
    from tutor_adapters.turn_evidence import select_verify_snippets
    snips = [
        {"text": "Eco zon 6A start", "score": 9.0, "rerank_score": 0.1, "focus_hit": False},
        {"text": "Boost packs ontlaadt zonder import", "score": 5.0, "rerank_score": 8.5, "focus_hit": True},
        {"text": "Andere eco regel", "score": 8.0, "rerank_score": 0.2, "focus_hit": False},
    ]
    out = select_verify_snippets(snips, claim="EV Boost packs zonder zon", max_n=2)
    assert len(out) == 1  # only focus_hit when any exist
    assert "Boost" in out[0]["text"]


def test_select_verify_rerank_order_without_focus():
    from tutor_adapters.turn_evidence import select_verify_snippets
    snips = [
        {"text": "low relevance passage about weather", "rerank_score": 0.2},
        {"text": "high relevance EV Boost without solar packs discharge", "rerank_score": 9.0},
        {"text": "mid", "rerank_score": 3.0},
    ]
    out = select_verify_snippets(snips, claim="EV Boost without solar", max_n=2)
    assert "high relevance" in out[0]["text"]
    assert len(out) <= 2


def test_snippets_for_verify_uses_verify_path():
    from tutor_adapters.turn_evidence import snippets_for_verify
    pack = {
        "query_verify": "Boost packs reserve",
        "verify_snippets": [
            {"text": "Eco intro zon", "rerank_score": 1.0, "focus_hit": False},
            {"text": "Boost keep packs naar auto", "rerank_score": 7.0, "focus_hit": True},
        ],
        "snippets": [{"text": "lesson eco only", "rerank_score": 9.0}],
    }
    out = snippets_for_verify(pack, max_n=2)
    assert out and "Boost keep" in out[0]["text"]


def test_relative_decay_drops_weak_second():
    from tutor_adapters.turn_evidence import select_verify_snippets
    snips = [
        {"text": "Boost packs discharge to car without solar import", "rerank_score": 0.92},
        {"text": "Eco intro solar 6A threshold unrelated noise", "rerank_score": 0.30},
        {"text": "Boost packs keep energy above reserve without solar", "rerank_score": 0.88},
    ]
    out = select_verify_snippets(
        snips, claim="boost packs", max_n=3, score_ratio=0.80, require_focus_if_any=False
    )
    texts = " ".join(s["text"] for s in out)
    assert "Boost packs discharge" in texts
    assert "Boost packs keep" in texts
    assert "Eco intro" not in texts


def test_relative_decay_keeps_close_scores():
    from tutor_adapters.turn_evidence import select_verify_snippets
    snips = [
        {"text": "rule A main condition", "rerank_score": 0.90},
        {"text": "rule A exception clause", "rerank_score": 0.85},
    ]
    out = select_verify_snippets(
        snips, claim="rule condition exception", max_n=3, score_ratio=0.80, require_focus_if_any=False
    )
    assert len(out) == 2
