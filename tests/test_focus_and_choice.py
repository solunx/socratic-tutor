"""Focus + path boosts — domain-agnostic (no fixed eco/boost tables)."""
from tutor_adapters.focus import detect_focus_mode, path_boost_tokens, focus_policy_line, update_session_focus
from knowledge.local_docs import search_local


def test_detect_phrase_after_over():
    m = detect_focus_mode("ik wil verder leren over EV Boost onder EMS")
    assert m is not None
    assert "boost" in m["id"]
    assert "Boost" in m["label"] or "boost" in m["label"].lower()


def test_detect_phrase_after_naar():
    m = detect_focus_mode("terug naar de eco wet")
    assert m is not None
    assert "eco" in m["id"]
    assert "eco" in m["label"].lower()


def test_detect_no_phrase():
    assert detect_focus_mode("ja dat klopt") is None
    assert detect_focus_mode("") is None


def test_focus_policy_line():
    st = {"active_session": {"focus_mode": {"id": "ev_boost", "label": "EV Boost"}}}
    line = focus_policy_line(st)
    assert "EV Boost" in line and "FOCUS MODE" in line


def test_update_session_focus():
    st = {"active_session": {}}
    update_session_focus(st, "nu over ev boost")
    assert "boost" in st["active_session"]["focus_mode"]["id"]


def test_path_boost_tokens():
    st = {"active_session": {"subject_id": "ems", "focus_mode": {"id": "ev_boost", "label": "EV Boost"}}}
    toks = path_boost_tokens(st, "boost packs")
    assert any("ems" in t for t in toks)
    assert any("boost" in t for t in toks)


def test_search_skips_nothing_smoke():
    search_local("ems eco 6A", path_boosts=["ems"])


def test_detect_focus_from_this_is_mode_claim():
    from tutor_adapters.focus import detect_focus_mode
    m = detect_focus_mode("Dit is EV Boost, geen Eco: er is geen 6A-startdrempel")
    assert m is not None
    assert "boost" in m["id"] or "Boost" in m["label"]


def test_focus_content_tokens_exclude_claim_bag():
    from tutor_adapters.focus import focus_content_tokens
    st = {"active_session": {"subject_id": "ems", "focus_mode": {"id": "ev_boost", "label": "EV Boost"}}}
    # Claim words like "zonneproductie" must NOT become focus tokens
    toks = focus_content_tokens(st, "EV Boost kan alleen als er zonneproductie is")
    joined = " ".join(toks)
    assert "boost" in joined
    assert "zonneproductie" not in joined
    assert "alleen" not in joined


def test_search_prefers_focus_section_over_other_regime(tmp_path, monkeypatch):
    """With focus_tokens, a section that never names the focus loses to one that does."""
    import knowledge.local_docs as ld
    root = tmp_path / "docs"
    root.mkdir()
    (root / "sys.md").write_text(
        "# System\n\n"
        "## Mode Alpha intro\n"
        "Mode Alpha steers the car on measured solar only. Under 6 A a stopped car stays off.\n\n"
        "## Mode Beta discharge\n"
        "Mode Beta without import discharges the packs down to the set remainder. "
        "Everything above that keep may go to the car even with zero solar.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TUTOR_KNOWLEDGE_DIR", str(root))

    hits = ld.search_local(
        "Mode Beta only works when there is solar production",
        limit=2,
        path_boosts=["sys"],
        focus_tokens=["beta", "modebeta"],
    )
    assert hits, "expected at least one hit"
    top = (hits[0].get("text") or "") + " " + (hits[0].get("heading") or "")
    assert "Beta" in top or "beta" in top.lower()
    assert "discharges the packs" in top or "remainder" in top
