#!/usr/bin/env python3
"""Rebuild local knowledge indexes (dense + optional contextual enrichment).

Usage::

    KNOWLEDGE_CONTEXTUAL=1 python tools/knowledge_reindex.py

Safe to run offline; enrichment calls Ollama when KNOWLEDGE_CONTEXTUAL=1.
LLM work happens **only here** (ingest). Query-time search never calls Ollama.

Progress (stderr):
  - per-chunk lines with % done and ETA
  - heartbeat every 15s while waiting on Ollama
  - STALL/SLOW flags when a chunk exceeds 120s
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ctx = os.environ.get("KNOWLEDGE_CONTEXTUAL", "0")
    print(f"KNOWLEDGE_CONTEXTUAL={ctx}", flush=True)
    try:
        from knowledge import dense
        from knowledge.contextual import (
            enabled,
            generate_context,
            _read_cache,
            _doc_fp,
            _chunk_hash,
        )
        from knowledge.local_docs import load_all
        from knowledge.chunking import split_into_chunks
        from tools.progress import Progress
    except Exception as e:
        print("import failed:", e, file=sys.stderr)
        return 1

    print(f"contextual.enabled={enabled()}", flush=True)

    if enabled():
        docs = load_all()
        # Flatten work units for ETA
        units: list[tuple[str, str, str, dict]] = []
        for doc in docs:
            body = doc.get("text") or ""
            doc_id = str(doc.get("id") or "")
            for ch in split_into_chunks(body):
                raw = (ch.get("text") or "").strip()
                if not raw:
                    continue
                units.append((doc_id, body, raw, ch))

        print(
            f"contextual ingest: {len(docs)} docs, {len(units)} chunks "
            f"(LLM only for cache misses)",
            flush=True,
        )
        prog = Progress(
            total=len(units),
            label="contextual",
            stall_secs=float(os.environ.get("KNOWLEDGE_CONTEXTUAL_STALL_SECS", "120")),
            heartbeat_secs=float(os.environ.get("KNOWLEDGE_CONTEXTUAL_HEARTBEAT_SECS", "15")),
        )

        for doc_id, body, raw, ch in units:
            short = (raw[:48] + "…") if len(raw) > 48 else raw
            short = short.replace("\n", " ")
            label = f"{doc_id}::{short}"
            prog.start_unit(label)

            # Cache probe first (no LLM)
            doc_fp = _doc_fp(doc_id, body)
            chash = _chunk_hash(raw)
            cached = _read_cache(doc_fp, chash)
            if cached is not None:
                prog.finish_unit(ok=True, cache=True)
                continue

            # LLM path with heartbeat thread while blocked on Ollama
            stop = threading.Event()

            def _hb():
                while not stop.wait(prog.heartbeat_secs):
                    prog.heartbeat("waiting on Ollama")

            t = threading.Thread(target=_hb, daemon=True)
            t.start()
            try:
                ctx_text = generate_context(
                    body,
                    raw,
                    doc_id=doc_id,
                    use_cache=True,
                    allow_llm=True,
                )
            finally:
                stop.set()
                t.join(timeout=1.0)

            if ctx_text:
                prog.finish_unit(ok=True, cache=False, detail=f"ctx={len(ctx_text)}c")
            else:
                prog.finish_unit(ok=False, cache=False, detail="no context")

        prog.summary()

    # Force dense rebuild by clearing in-memory key
    print("dense: rebuilding index …", flush=True)
    t0 = time.monotonic()
    if hasattr(dense, "_index_key"):
        dense._index_key = None  # type: ignore[attr-defined]
    if hasattr(dense, "_index"):
        dense._index = []  # type: ignore[attr-defined]

    n = dense.rebuild_index_from_local()
    print(f"dense_chunks={n}  ({time.monotonic() - t0:.1f}s)", flush=True)

    # Persistent sparse (FTS5/BM25) — Neon #8
    print("sparse: rebuilding FTS5 index …", flush=True)
    t1 = time.monotonic()
    try:
        from knowledge import sparse_store
        ns = sparse_store.rebuild_index()
        print(f"sparse_chunks={ns}  ({time.monotonic() - t1:.1f}s)", flush=True)
    except Exception as ex:
        print(f"sparse rebuild failed: {ex}", flush=True)
        ns = -1

    return 0 if n >= 0 and ns >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
