"""Dual-perspective query expansion — no GPU."""
from __future__ import annotations

from knowledge.verify import dual_perspective_enabled, refute_queries


def test_dual_default_off():
    assert dual_perspective_enabled() is False


def test_refute_only_if_pattern_nl():
    qs = refute_queries("EV Boost kan alleen als er zonneproductie is")
    assert qs
    blob = " | ".join(qs).lower()
    assert "zonder" in blob or "uitzondering" in blob or "tegenbewijs" in blob
    # should not only repeat the original
    assert all("kan alleen als er zonneproductie" not in q.lower() for q in qs)


def test_refute_english():
    qs = refute_queries("The car can only charge if there is solar production")
    assert qs
    assert any("without" in q.lower() or "false" in q.lower() for q in qs)


def test_refute_empty():
    assert refute_queries("") == []
    assert refute_queries("   ") == []
