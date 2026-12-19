"""Generic chunking: sentence integrity, decimals, vector-DB-friendly splits."""
from knowledge.chunking import split_into_chunks


def test_preserves_decimal_amounts():
    text = (
        "On average, TreeC and MPC achieved cost reductions of 82.5 euro "
        "and 116.6 euro, respectively, compared to the RBC EMS. "
        "TreeC achieves higher EV charge completion (93.3% vs 88.8% for MPC)."
    )
    chunks = split_into_chunks(text, max_chars=120)
    joined = " ".join(c["text"] for c in chunks)
    assert "82.5" in joined
    assert "116.6" in joined
    # No orphan decimal cut "82." without digit after
    for c in chunks:
        assert not c["text"].rstrip().endswith("82.")
        assert not c["text"].rstrip().endswith("116.")


def test_prefers_sentence_boundary_on_long_prose():
    sent = (
        "The simulation covers five hundred representative Belgian dwellings "
        "with heat pumps and EV chargers installed. "
    )
    text = sent * 8
    chunks = split_into_chunks(text, max_chars=200)
    assert len(chunks) >= 2
    # Most chunks should end at sentence end
    good = sum(1 for c in chunks if c["text"].rstrip().endswith("."))
    assert good >= len(chunks) // 2


def test_heading_sections_still_split():
    md = "# Title\n\nIntro text.\n\n## Later section\n\nImportant fact about 500 dwellings.\n"
    chunks = split_into_chunks(md, max_chars=200)
    assert any("500" in c["text"] for c in chunks)
    assert any(c.get("heading") for c in chunks)


def test_parent_child_links_section_to_leaves(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_PARENT_CHILD", "1")
    from knowledge.chunking import split_into_chunks
    md = (
        "# Title\n\n"
        "Intro paragraph about the system.\n\n"
        "## Mode rules\n\n"
        "Rule one: packs may discharge without import when above reserve. "
        "Rule two: solar is optional for this mode.\n\n"
        "## Other\n\n"
        "Unrelated material about weather sensors.\n"
    )
    chunks = split_into_chunks(md, max_chars=200)
    assert chunks
    assert all(c.get("level") == "child" for c in chunks)
    # At least one child under Mode rules carries full parent text
    mode = [c for c in chunks if c.get("heading") and "Mode" in (c.get("heading") or "")]
    assert mode, "expected Mode rules children"
    assert any("Rule one" in (c.get("parent_text") or "") for c in mode)
    assert any(c.get("parent_id") for c in mode)


def test_parent_expand_swaps_text(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_PARENT_CHILD", "1")
    monkeypatch.setenv("KNOWLEDGE_PARENT_EXPAND", "1")
    from knowledge.chunking import apply_parent_expand
    hit = {
        "text": "short child",
        "parent_text": "FULL SECTION with rule one and rule two about packs.",
        "parent_id": "p0",
    }
    out = apply_parent_expand(hit)
    assert "FULL SECTION" in out["text"]
    assert out.get("expanded_from_child") is True


def test_flat_mode_no_parent(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_PARENT_CHILD", "0")
    from knowledge.chunking import split_into_chunks
    chunks = split_into_chunks("## H\n\nSome body text here that is long enough.\n", max_chars=200)
    assert chunks
    assert chunks[0].get("parent_id") is None
    assert chunks[0].get("level") == "flat"
