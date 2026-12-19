"""Dense index fingerprint must notice PDF (and device env is parseable)."""
from pathlib import Path

import knowledge.dense as dense


def test_fingerprint_includes_pdf(tmp_path, monkeypatch):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# hello\n", encoding="utf-8")
    fp1 = dense._docs_fingerprint(root)

    (root / "paper.pdf").write_bytes(b"%PDF-1.4 fake")
    fp2 = dense._docs_fingerprint(root)
    assert fp1 != fp2, "adding a PDF must change the dense fingerprint"


def test_fingerprint_pdf_mtime_changes(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    pdf = root / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 aaa")
    fp1 = dense._docs_fingerprint(root)
    pdf.write_bytes(b"%PDF-1.4 bbbbbbbb")
    fp2 = dense._docs_fingerprint(root)
    assert fp1 != fp2


def test_fingerprint_ignores_non_doc_files(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("x", encoding="utf-8")
    fp1 = dense._docs_fingerprint(root)
    (root / "noise.bin").write_bytes(b"\x00\x01")
    fp2 = dense._docs_fingerprint(root)
    assert fp1 == fp2


def test_resolve_device_cpu_env(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_DENSE_DEVICE", "cpu")
    # import torch only if available; function still returns cpu
    dev = dense._resolve_device()
    assert str(dev) == "cpu" or getattr(dev, "type", None) == "cpu"
