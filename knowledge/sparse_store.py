"""
Persistent sparse (lexical) index — SQLite FTS5 + BM25.

Neon audit §2 / checklist #8: stop re-reading every doc and re-chunking on
each ``search_local`` call. Industry-standard first stage for hybrid RAG.

Public API (agent-agnostic)::

    from knowledge.sparse_store import rebuild_index, search, enabled, stats

    n = rebuild_index()          # after docs change
    hits = search("query", limit=8)

Env:
  KNOWLEDGE_SPARSE_STORE=1|0     default 1 (use FTS when index exists)
  KNOWLEDGE_SPARSE_DB=path       optional DB path override

The on-disk schema is generic: doc_id, chunk_id, path, heading, text,
index_text. No tutor/session fields. Dense fusion stays in knowledge.hybrid.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[A-Za-zÀ-ÿ0-9]{2,}")


def _default_db_path() -> Path:
    override = (os.environ.get("KNOWLEDGE_SPARSE_DB") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parent / ".cache" / "sparse_fts.sqlite"


def enabled() -> bool:
    v = os.environ.get("KNOWLEDGE_SPARSE_STORE", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _current_docs_root() -> str:
    try:
        from knowledge.local_docs import docs_root
        return str(docs_root().resolve())
    except Exception:
        return ""


def index_ready(db_path: Path | None = None) -> bool:
    """True only if DB has rows AND was built for the current docs root."""
    path = db_path or _default_db_path()
    if not path.is_file():
        return False
    try:
        con = sqlite3.connect(str(path))
        try:
            n = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if int(n) <= 0:
                return False
            row = con.execute(
                "SELECT value FROM meta WHERE key='docs_root'"
            ).fetchone()
            if row is None:
                # Legacy index without root stamp — treat as unusable so we
                # do not mix corpora when TUTOR_KNOWLEDGE_DIR changes.
                return False
            return str(row[0]) == _current_docs_root()
        finally:
            con.close()
    except Exception:
        return False


def stats(db_path: Path | None = None) -> dict[str, Any]:
    path = db_path or _default_db_path()
    if not path.is_file():
        return {"path": str(path), "exists": False, "n_chunks": 0}
    try:
        con = sqlite3.connect(str(path))
        try:
            n = int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            meta = {}
            try:
                for k, v in con.execute("SELECT key, value FROM meta"):
                    meta[str(k)] = v
            except sqlite3.OperationalError:
                pass
            return {"path": str(path), "exists": True, "n_chunks": n, "meta": meta}
        finally:
            con.close()
    except Exception as ex:
        return {"path": str(path), "exists": True, "error": str(ex)}


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


def _init_schema(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            path TEXT,
            heading TEXT,
            text TEXT NOT NULL,
            index_text TEXT NOT NULL,
            parent_id TEXT,
            parent_text TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

        -- FTS5 content-sync table (BM25 via bm25())
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            doc_id UNINDEXED,
            heading,
            index_text,
            content='chunks',
            content_rowid='rowid'
        );
        """
    )


def _fts_query(query: str) -> str:
    """
    Build a safe FTS5 query: OR of quoted tokens (prefix match on longer terms).
    No user-controlled operators.
    """
    toks = _WORD.findall(query or "")
    parts: list[str] = []
    seen: set[str] = set()
    for t in toks:
        low = t.lower()
        if low in seen or len(low) < 2:
            continue
        seen.add(low)
        # Escape double quotes inside token
        safe = low.replace('"', '""')
        if len(safe) >= 4:
            parts.append(f'"{safe}"*')
        else:
            parts.append(f'"{safe}"')
        if len(parts) >= 24:
            break
    if not parts:
        return ""
    return " OR ".join(parts)


def rebuild_index(*, db_path: Path | None = None) -> int:
    """
    Full rebuild from knowledge docs (same chunking as live search).

    Returns number of indexed chunks. Safe to call from tools/knowledge_reindex.py.
    """
    from knowledge.local_docs import load_all
    from knowledge.chunking import split_into_chunks

    path = db_path or _default_db_path()
    t0 = time.monotonic()
    docs = load_all()
    rows: list[tuple] = []

    for doc in docs:
        doc_id = str(doc.get("id") or doc.get("path") or "doc").strip() or "doc"
        body = doc.get("text") or ""
        rel = str(doc.get("path") or doc_id)
        chunks = split_into_chunks(body)
        # Optional contextual index_text (cache only — no LLM here)
        try:
            from knowledge.contextual import enrich_chunks, enabled as _ctx_on
            if _ctx_on():
                chunks = enrich_chunks(
                    body, chunks, doc_id=doc_id, allow_llm=False,
                )
        except Exception:
            logger.exception("sparse_store: contextual enrich skipped")

        for ch in chunks:
            ctext = (ch.get("text") or "").strip()
            if not ctext:
                continue
            itext = (ch.get("index_text") or ctext).strip()
            head = (ch.get("heading") or "") or ""
            # Always {doc_id}:{index} — never content-hash (overlap → UNIQUE fail)
            idx = int(ch.get("index", 0))
            cid = f"{doc_id}:{idx}"
            rows.append((
                cid, doc_id, rel, head, ctext, itext,
                ch.get("parent_id"),
                ch.get("parent_text"),
            ))

    # Dedupe by chunk_id (last wins) — hard-split overlap / double load_all
    dedup: dict[str, tuple] = {}
    for row in rows:
        dedup[row[0]] = row
    rows = list(dedup.values())

    con = _connect(path)
    try:
        # Full rebuild: drop physical tables so schema always matches code
        con.execute("DROP TABLE IF EXISTS chunks_fts")
        con.execute("DROP TABLE IF EXISTS chunks")
        con.execute("DROP TABLE IF EXISTS meta")
        _init_schema(con)
        con.executemany(
            "INSERT INTO chunks(chunk_id, doc_id, path, heading, text, index_text, parent_id, parent_text) "
            "VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        # Populate FTS from content table
        con.execute(
            "INSERT INTO chunks_fts(rowid, chunk_id, doc_id, heading, index_text) "
            "SELECT rowid, chunk_id, doc_id, heading, index_text FROM chunks"
        )
        con.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('built_at', ?)",
            (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('n_chunks', ?)",
            (str(len(rows)),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('n_docs', ?)",
            (str(len(docs)),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('docs_root', ?)",
            (_current_docs_root(),),
        )
        con.commit()
    finally:
        con.close()

    dt = time.monotonic() - t0
    logger.info("sparse_store: indexed %d chunks from %d docs in %.2fs → %s",
                len(rows), len(docs), dt, path)
    return len(rows)


def search(
    query: str,
    *,
    limit: int = 8,
    snippet_chars: int = 800,
    path_boosts: list[str] | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """
    BM25 search over the persistent FTS index.

    Return shape matches ``search_local`` hits so hybrid RRF stays unchanged.
    """
    if not enabled() or not index_ready(db_path):
        return []

    fts_q = _fts_query(query)
    if not fts_q:
        return []

    path = db_path or _default_db_path()
    boosts = [b.lower() for b in (path_boosts or []) if b]
    con = _connect(path)
    try:
        # bm25() → lower is better; we negate for "higher is better" score
        sql = """
            SELECT c.chunk_id, c.doc_id, c.path, c.heading, c.text,
                   c.parent_id, c.parent_text,
                   bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """
        try:
            cur = con.execute(sql, (fts_q, max(limit * 3, limit)))
            rows = cur.fetchall()
        except sqlite3.OperationalError as ex:
            logger.warning("sparse_store FTS query failed (%s); q=%r", ex, fts_q[:80])
            return []
    finally:
        con.close()

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows:
        text = r["text"] or ""
        key = (r["chunk_id"] or text[:120]).strip()
        if key in seen:
            continue
        seen.add(key)
        score = -float(r["rank"] or 0.0)  # higher is better
        # Soft path boost (same idea as local_docs, no domain words)
        path_s = (r["path"] or r["doc_id"] or "").lower()
        for b in boosts:
            if b and b in path_s:
                score += 1.5
        snippet = text if len(text) <= snippet_chars else text[: snippet_chars - 1] + "…"
        hit = {
            "source": f"local:{r['doc_id']}",
            "text": snippet,
            "heading": r["heading"] or None,
            "score": score,
            "kind": "local",
            "path": r["path"],
            "chunk_id": r["chunk_id"],
            "parent_id": r["parent_id"],
            "parent_text": r["parent_text"],
            "sparse_backend": "fts5",
        }
        try:
            from knowledge.chunking import apply_parent_expand
            hit = apply_parent_expand(hit)
        except Exception:
            pass
        out.append(hit)
        if len(out) >= limit:
            break
    return out


__all__ = [
    "enabled",
    "index_ready",
    "stats",
    "rebuild_index",
    "search",
]
