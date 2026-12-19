"""Dual-path CE ranking — unit, no GPU required for enable/disable."""
from __future__ import annotations

import os

from verify.nli import dual_path_enabled


def test_dual_path_default_off(monkeypatch):
    monkeypatch.delenv("VERIFY_NLI_DUAL_PATH", raising=False)
    assert dual_path_enabled() is False


def test_dual_path_env_on(monkeypatch):
    monkeypatch.setenv("VERIFY_NLI_DUAL_PATH", "1")
    assert dual_path_enabled() is True
    monkeypatch.setenv("VERIFY_NLI_DUAL_PATH", "0")
    assert dual_path_enabled() is False
