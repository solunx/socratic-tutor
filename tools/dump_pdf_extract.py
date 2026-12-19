#!/usr/bin/env python3
"""Smoke-test PDF → text/markdown extraction (knowledge.loaders)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path, help="Path to PDF")
    ap.add_argument("--backend", default=None, help="docling|pymupdf|pypdf|auto")
    ap.add_argument("--out", type=Path, default=None, help="Write full extract here")
    ap.add_argument("--chars", type=int, default=1200, help="Preview length")
    args = ap.parse_args()
    if args.backend:
        import os
        os.environ["KNOWLEDGE_PDF_BACKEND"] = args.backend

    from knowledge.loaders import load_pdf, pdf_backend

    if not args.pdf.is_file():
        print(f"missing: {args.pdf}", file=sys.stderr)
        return 1
    print(f"backend={pdf_backend()}  file={args.pdf}")
    text = load_pdf(args.pdf)
    print(f"chars={len(text)}")
    if not text:
        print("EMPTY — install docling and/or pymupdf4llm (see requirements-pdf.txt)")
        return 2
    preview = text[: args.chars]
    print("--- preview ---")
    print(preview)
    print("--- end preview ---")
    # Quick quality heuristics
    bad = sum(1 for w in ("lgium", "ysttems", "ich is expected") if w in text)
    print(f"broken_ctrl_a_markers={bad}  (0 is good)")
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
