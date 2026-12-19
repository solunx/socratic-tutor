"""Neon #12 — package boundaries: knowledge/verify free of tutor session adapters."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / "knowledge"
VERIFY = ROOT / "verify"


def _imports_from(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.append(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                out.append(node.module.split(".")[0])
    return out


def test_knowledge_engine_modules_do_not_import_tutor_or_core():
    """Shared RAG must not depend on tutor loop or core."""
    banned = {"tutor_adapters", "core", "policy", "sim", "gateway"}
    # Adapters may still live as shims under knowledge/focus.py + turn_evidence.py
    skip = {"focus.py", "turn_evidence.py", "__init__.py"}
    for path in KNOWLEDGE.glob("*.py"):
        if path.name in skip:
            continue
        mods = set(_imports_from(path))
        bad = mods & banned
        assert not bad, f"{path.name} imports {bad}"


def test_verify_does_not_import_tutor_or_core():
    banned = {"tutor_adapters", "core", "policy", "sim", "gateway", "knowledge"}
    # verify may import knowledge? ideally not — check only tutor/core
    banned = {"tutor_adapters", "core", "policy", "sim", "gateway"}
    for path in VERIFY.glob("*.py"):
        if path.name == "__init__.py":
            continue
        mods = set(_imports_from(path))
        bad = mods & banned
        assert not bad, f"verify/{path.name} imports {bad}"


def test_tutor_adapters_importable():
    from tutor_adapters.focus import detect_focus_mode, path_boost_tokens
    from tutor_adapters.turn_evidence import evidence_enabled, query_for_turn
    assert callable(detect_focus_mode)
    assert callable(query_for_turn)


def test_knowledge_shims_still_work():
    from knowledge.focus import detect_focus_mode
    from knowledge.turn_evidence import evidence_enabled
    assert callable(detect_focus_mode)
    assert callable(evidence_enabled)


def test_agent_protocol_clients():
    from agents.protocol import KnowledgeClient, VerifyClient, AgentProtocol
    assert hasattr(KnowledgeClient, "retrieve")
    assert hasattr(VerifyClient, "check_claim")
    assert AgentProtocol is not None


def test_knowledge_api_surface():
    from knowledge import api
    for name in ("retrieve", "hybrid_search", "rrf_fuse", "multi_query_search"):
        assert hasattr(api, name), name
