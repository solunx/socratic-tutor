"""Load and search lesson notes under knowledge/docs/.

Retrieval is generic: text files are split into chunks (see knowledge.chunking),
ranked by keyword overlap with the query, and best chunks returned.

Future file types (pdf, docx, xlsx) should convert to text, then use the same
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
    root = docs_root()
    if not root.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".md", ".txt"):
            continue
        if p.name.upper() == "README.MD":
            continue
        parts_lower = {x.lower() for x in p.relative_to(root).parts}
        if "archive" in parts_lower or "archives" in parts_lower:
            continue
        out.append(p)
    return out


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        logger.exception("read failed %s", path)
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
    Keyword overlap ranking over chunks (not document prefixes).

    Snippet text is query-centered when clipped so decisive sentences
    near the end of a chunk are not dropped.

    ``focus_tokens`` (optional): when the learner is in a named focus/mode,
    chunks that never mention those tokens are strongly demoted so an
    intro section about a *different* regime cannot outrank the focus section
    just because it shares generic words with the claim.
    """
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

        for ch in chunks:
            ctext = ch["text"]
            ctok = _tokens(ctext)
            if not ctok:
                continue
            clow = ctext.lower()
            overlap = len(qtok & ctok)
            if overlap == 0 and path_bonus <= 0 and not focus:
                continue
            if overlap == 0 and path_bonus <= 0 and focus and not _chunk_has_focus(ctext, ch.get("heading") or "", focus):
                continue
            title_hit = len(qtok & title_tok) * 0.5
            head = ch.get("heading") or ""
            head_tok = _tokens(head)
            head_hit = len(qtok & head_tok) * 1.25
            density = overlap / max(1, len(ctok)) ** 0.5
            score = float(overlap) + title_hit + head_hit + density + path_bonus

            # Phrase / significant-term hits inside chunk body (generic)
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
            scored.append((score, {
                "source": doc["source"],
                "title": doc["title"],
                "text": excerpt,
                "url": None,
                "kind": "local",
                "score": round(score, 3),
                "heading": head or None,
                "path": doc.get("id"),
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
