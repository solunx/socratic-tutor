#!/usr/bin/env python3
"""Dump enriched chunks vs original text for manual review.

Usage:
  KNOWLEDGE_CONTEXTUAL=1 python tools/dump_contextual_sample.py
  KNOWLEDGE_CONTEXTUAL=1 python tools/dump_contextual_sample.py --doc ems.md --limit 8

Does NOT call the LLM: only reads the on-disk cache + current chunking.
If a chunk has no cache entry, shows "(no context yet)".

Cache layout (Anthropic-style, not a rewritten source file):
  knowledge/.cache/contextual/{doc_fp}/{chunk_hash}.txt
Original docs stay untouched under knowledge/docs/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default="", help="Filename filter, e.g. ems.md")
    ap.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()

    from knowledge.chunking import split_into_chunks
    from knowledge.contextual import (
        _CACHE_ROOT,
        _chunk_hash,
        _doc_fp,
        _read_cache,
        enabled,
    )
    from knowledge.local_docs import load_all

    print(f"KNOWLEDGE_CONTEXTUAL enabled={enabled()}")
    print(f"cache root: {_CACHE_ROOT}")
    print(f"cache exists: {_CACHE_ROOT.is_dir()}")
    if _CACHE_ROOT.is_dir():
        n = sum(1 for _ in _CACHE_ROOT.rglob("*.txt"))
        print(f"cache files: {n}")

    docs = load_all()
    shown = 0
    for doc in docs:
        doc_id = doc.get("id") or ""
        if args.doc and args.doc not in str(doc_id):
            continue
        text = doc.get("text") or ""
        chunks = split_into_chunks(text)
        doc_fp = _doc_fp(str(doc_id), text)
        print("\n" + "=" * 72)
        print(f"DOC {doc_id}  chunks={len(chunks)}  doc_fp={doc_fp}")
        for i, ch in enumerate(chunks):
            if shown >= args.limit:
                break
            raw = (ch.get("text") if isinstance(ch, dict) else str(ch)) or ""
            chash = _chunk_hash(raw)
            ctx = _read_cache(doc_fp, chash)
            print("-" * 72)
            print(f"[{i}] chunk_hash={chash}")
            print("ORIGINAL:")
            print(raw[:500])
            print("CONTEXT PREFIX:")
            print(ctx if ctx else "(no context yet)")
            if ctx:
                print("INDEX_TEXT (what BM25/dense see):")
                print(f"[Context: {ctx}]\n{raw[:240]}")
            shown += 1
        if shown >= args.limit:
            break

    if shown == 0:
        print("No chunks shown — check --doc filter or knowledge/docs/*.md")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
