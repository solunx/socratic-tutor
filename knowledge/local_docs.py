"""Load and search lesson notes under knowledge/docs/.

Retrieval is generic: text files are split into chunks (see knowledge.chunking),
ranked by keyword overlap with the query, and best chunks returned.

PDF is converted via knowledge.loaders (Docling → pymupdf → pypdf), then the same
chunk + rank path — callers still only use knowledge.api.retrieve.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from knowledge.chunking import excerpt_for_query, split_into_chunks, structural_rank_bonus, tokens as _tokens

logger = logging.getLogger(__name__)

DOCS_DIR = Path(__file__).resolve().parent / "docs"
_WORD = re.compile(r"[a-zA-Zà-öø-ÿÀ-ÖØ-ß0-9]{3,}")


def docs_root() -> Path:
    import os
    override = (os.environ.get("TUTOR_KNOWLEDGE_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return DOCS_DIR


def list_docs() -> list[Path]:
    """List indexable docs (.md/.txt/.pdf). Optional: skip .md when sibling .pdf exists."""
    from knowledge.loaders import prefer_pdf_over_md

    root = docs_root()
    if not root.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf not in (".md", ".txt", ".markdown", ".pdf"):
            continue
        if p.name.upper() in ("README.MD", "README.TXT"):
            continue
        parts_lower = {x.lower() for x in p.relative_to(root).parts}
        if "archive" in parts_lower or "archives" in parts_lower:
            continue
        out.append(p)

    if prefer_pdf_over_md():
        stems_with_pdf = {p.stem for p in out if p.suffix.lower() == ".pdf"}
        filtered: list[Path] = []
        for p in out:
            if p.suffix.lower() in (".md", ".markdown", ".txt") and p.stem in stems_with_pdf:
                logger.info("list_docs: prefer PDF, skip text sibling %s", p.name)
                continue
            filtered.append(p)
        out = filtered
    return out


def _read(path: Path) -> str:
    """Load path via knowledge.loaders (text or PDF cascade)."""
    try:
        from knowledge.loaders import load_document
        return load_document(path)
    except Exception:
        logger.exception("read failed %s", path)
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""


def load_all() -> list[dict[str, Any]]:
    items = []
    for p in list_docs():
        text = _read(p).strip()
        if not text:
            continue
        title = p.stem.replace("_", " ")
        for line in text.splitlines()[:15]:
            if line.startswith("#"):
                title = line.lstrip("#").strip() or title
                break
        rel = str(p.relative_to(docs_root()))
        items.append({
            "id": rel,
            "path": str(p),
            "title": title,
            "text": text,
            "source": f"local:{rel}",
            "format": p.suffix.lower().lstrip(".") or "txt",
        })
    return items


def _path_boost_score(doc_id: str, boosts: list[str]) -> float:
    if not boosts:
        return 0.0
    doc_id = (doc_id or "").lower().replace("\\", "/")
    compact = doc_id.replace("_", "").replace("-", "").replace("/", "")
    for b in boosts:
        if not b:
            continue
        if b in compact:
            return 2.5
        if b in doc_id:
            return 2.0
    return 0.0


def _chunk_has_focus(text: str, heading: str, focus: list[str]) -> bool:
    """True if any focus token appears in chunk body or heading (generic substring)."""
    if not focus:
        return True
    blob = f"{heading or ''}\n{text or ''}".lower()
    compact = re.sub(r"[^a-z0-9]+", "", blob)
    for b in focus:
        if len(b) < 3:
            continue
        if b in blob or b in compact:
            return True
    return False


def search_local(
    query: str,
    *,
    limit: int = 3,
    snippet_chars: int = 800,
    path_boosts: list[str] | None = None,
    focus_tokens: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Sparse first-stage retrieval over local docs.

    Prefer persistent FTS5/BM25 (``knowledge.sparse_store``) when the index
    exists — Neon checklist #8. Fall back to in-process chunk scan otherwise
    (tests, first boot before reindex).

    ``focus_tokens`` still applied on the fallback path; FTS path uses path_boosts
    only (focus demotion remains available via hybrid / rerank).
    """
    # --- persistent store (generic, multi-agent) ---
    try:
        from knowledge import sparse_store as _ss
        if _ss.enabled() and _ss.index_ready():
            hits = _ss.search(
                query,
                limit=limit,
                snippet_chars=snippet_chars,
                path_boosts=path_boosts,
            )
            if hits:
                return hits[:limit]
    except Exception:
        logger.exception("search_local: sparse_store failed; falling back")

    qtok = _tokens(query)
    if not qtok:
        return []
    boosts = [b.lower() for b in (path_boosts or []) if b]
    focus = []
    for b in focus_tokens or []:
        t = re.sub(r"[^a-z0-9]+", "", str(b).lower())
        if len(t) >= 3 and t not in focus:
            focus.append(t)
    # Significant query terms (length >= 4) for phrase emphasis
    q_sig = sorted((t for t in qtok if len(t) >= 4), key=len, reverse=True)
    scored: list[tuple[float, dict[str, Any]]] = []

    for doc in load_all():
        body = doc["text"]
        title_tok = _tokens(doc["title"])
        path_bonus = _path_boost_score(doc.get("id") or "", boosts)
        chunks = split_into_chunks(body)
        if not chunks:
            continue
        # Optional Anthropic-style contextual prefixes for retrieval ranking.
        # Citations still use original chunk text (see snippet below).
        try:
            from knowledge.contextual import enrich_chunks, enabled as _ctx_on
            if _ctx_on():
                # Query path: cache only — never call Ollama mid-search.
                chunks = enrich_chunks(
                    body,
                    chunks,
                    doc_id=str(doc.get("id") or ""),
                    allow_llm=False,
                )
        except Exception:
            logger.exception("knowledge.local_docs: contextual enrich skipped")

        for ch in chunks:
            ctext = ch["text"]  # original — for display / focus / citations
            itext = (ch.get("index_text") or ctext)  # enriched — for ranking
            ctok = _tokens(itext)
            if not ctok:
                continue
            clow = itext.lower()
            overlap = len(qtok & ctok)
            head = ch.get("heading") or ""
            # Path-boost alone must not admit a zero-overlap chunk (audit):
            # need lexical overlap and/or focus mention in the chunk itself.
            has_focus = bool(focus and _chunk_has_focus(ctext, head, focus))
            if overlap == 0 and not has_focus:
                continue
            title_hit = len(qtok & title_tok) * 0.5
            head_tok = _tokens(head)
            head_hit = len(qtok & head_tok) * 1.25
            density = overlap / max(1, len(ctok)) ** 0.5
            # Path bonus only reinforces real content hits — never sole signal
            score = float(overlap) + title_hit + head_hit + density
            if overlap > 0 or has_focus:
                score += path_bonus

            # Phrase / significant-term hits inside index text (generic)
            sig_hits = sum(1 for t in q_sig if t in clow)
            score += sig_hits * 1.5
            # Heading that shares a significant query term is a strong signal
            hlow = head.lower()
            score += sum(1.0 for t in q_sig if t in hlow) * 2.0

            # Focus constraint: only the *named focus* tokens (not full claim bag)
            if focus:
                if _chunk_has_focus(ctext, head, focus):
                    score += 4.0
                    # Extra for heading match
                    if any(b in hlow or b in re.sub(r"[^a-z0-9]+", "", hlow) for b in focus):
                        score += 2.0
                else:
                    score -= 5.0

            # Prefer definition-like prose over diagrams/timelines (generic, query-aware)
            score += structural_rank_bonus(ctext, query)

            excerpt = excerpt_for_query(ctext, query, max_chars=snippet_chars)
            # Stable id shared with dense index: {doc_id}:{chunk_index}
            doc_id = doc.get("id") or doc.get("source") or "doc"
            chunk_index = ch.get("index", 0)
            chunk_id = f"{doc_id}:{int(chunk_index)}"
            scored.append((score, {
                "source": doc["source"],
                "title": doc["title"],
                "text": excerpt,
                "url": None,
                "kind": "local",
                "score": round(score, 3),
                "heading": head or None,
                "path": doc.get("id"),
                "chunk_id": chunk_id,
                "parent_id": ch.get("parent_id"),
                "parent_text": ch.get("parent_text"),
                "focus_hit": bool(focus and _chunk_has_focus(ctext, head, focus)),
            }))

    scored.sort(key=lambda x: (-x[0], x[1].get("path") or "", x[1].get("heading") or ""))
    out: list[dict[str, Any]] = []
    seen_txt: set[str] = set()

    def _is_noise_snippet(item: dict[str, Any]) -> bool:
        t = (item.get("text") or "").lower()
        if "```" in (item.get("text") or "") or "mermaid" in t or "xychart" in t:
            return True
        return False

    def _append_from(pred) -> None:
        for _score, item in scored:
            if len(out) >= limit:
                return
            if not pred(item):
                continue
            if _is_noise_snippet(item):
                continue
            key = (item.get("text") or "")[:120].lower()
            if key in seen_txt:
                continue
            seen_txt.add(key)
            try:
                from knowledge.chunking import apply_parent_expand
                item = apply_parent_expand(item)
            except Exception:
                pass
            out.append(item)

    # When focus is active: prefer focus-hitting non-diagram chunks first
    if focus:
        _append_from(lambda it: it.get("focus_hit"))
    _append_from(lambda it: True)
    # Last resort: diagrams if still empty
    if len(out) < limit:
        for _score, item in scored:
            if len(out) >= limit:
                break
            key = (item.get("text") or "")[:120].lower()
            if key in seen_txt:
                continue
            seen_txt.add(key)
            out.append(item)
    return out
