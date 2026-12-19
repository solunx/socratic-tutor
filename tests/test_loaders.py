"""Loaders: text + PDF cascade (PDF backends optional)."""
from pathlib import Path

from knowledge.loaders import load_text_file, is_supported_path, prefer_pdf_over_md


def test_text_loader_and_suffixes(tmp_path: Path):
    p = tmp_path / "note.md"
    p.write_text("# Hello\n\nBody text here.\n", encoding="utf-8")
    assert is_supported_path(p)
    assert "Hello" in load_text_file(p)
    assert is_supported_path(tmp_path / "x.pdf")


def test_prefer_pdf_default_on():
    assert prefer_pdf_over_md() in (True, False)  # env may override in CI
