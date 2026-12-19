"""
Document chunking + query-centered excerpts.

Industry-aligned defaults (no domain hardcoding):
  - Prefer markdown/section boundaries, then size limits with soft breaks
  - Hard-split on paragraph → sentence → clause → word (avoid mid-sentence)
  - Soft overflow (~18%) to finish a sentence; do not cut decimals (82.5)
  - When truncating for a model window, center on query term hits (not prefix-only)

Used by the local backend; other backends can reuse the same helpers.
Chunks are the embed unit for dense search and any vector DB (Qdrant, etc.):
same split_into_chunks → embed → upsert; no tutor-specific fields required.

Parent-child (Neon #9, default on): children are the rank/embed unit; optional
parent_text expand at read time mirrors LlamaIndex ParentDocumentRetriever —
useful for fact-check *and* long-form agent summaries. Env: KNOWLEDGE_PARENT_CHILD,
KNOWLEDGE_PARENT_EXPAND.

Future: swap in LangChain/LlamaIndex splitters behind the same functions
without changing knowledge.api.retrieve.
"""
from __future__ import annotations

import re
from typing import Any

_WORD = re.compile(r"[a-zA-Zà-öø-ÿÀ-ÖØ-ß0-9]{3,}")
_HEADING = re.compile(r"^(#{1,6})\s+\S", re.M)

# ~512-token ballpark in characters for Latin text; soft industry default
_MIN_CHUNK = 80
_MAX_CHUNK = 900
_MERGE_UNDER = 120

# Soft overflow: allow completing a sentence past max_chars (vector-DB friendly:
# slightly larger chunks beat mid-sentence cuts for embedding + NLI).
_SOFT_MAX_RATIO = 1.18

# Sentence-end: period/question/exclaim + space/end — not decimals (82.5)
# or common abbreviations.
_SENT_END = re.compile(
    r"(?<![0-9])(?<!e\.g)(?<!i\.e)(?<!Fig)(?<!Eq)(?<!Dr)(?<!Mr)(?<!Ms)(?<!vs)"
    r"[\.!?]"
    r"(?:\s+|$)"
)


def _best_break(window: str, *, min_pos: int) -> int | None:
    """
    Best split index inside window (search from end). Returns index *after*
    the break, or None.
    Order: paragraph → line → sentence → clause → word.
    """
    if not window or len(window) < min_pos:
        return None
    for sep, advance in (("\n\n", 2), ("\n", 1)):
        pos = window.rfind(sep)
        if pos >= min_pos:
            return pos + advance
    best = None
    for m in _SENT_END.finditer(window):
        cut = m.start() + 1
        if cut >= min_pos:
            best = cut
    if best is not None:
        j = best
        while j < len(window) and window[j] in " \t":
            j += 1
        return j
    for sep, advance in (("; ", 2), (") ", 2), (", ", 2), (" ", 1)):
        pos = window.rfind(sep)
        if pos >= min_pos:
            return pos + advance
    return None


def _hard_split(block: str, max_chars: int, overlap: int) -> list[str]:
    """
    Split oversized block; prefer not cutting mid-sentence.
    Soft-extend up to max_chars * _SOFT_MAX_RATIO to finish a sentence.
    Overlap keeps boundary context (BM25, dense, vector DB).
    """
    soft_max = int(max_chars * _SOFT_MAX_RATIO)
    out: list[str] = []
    start = 0
    n = len(block)
    while start < n:
        if n - start <= max_chars:
            piece = block[start:].strip()
            if piece:
                out.append(piece)
            break
        end = start + max_chars
        window = block[start:end]
        min_pos = max(20, max_chars // 3)
        br = _best_break(window, min_pos=min_pos)
        if br is not None:
            end = start + br
        else:
            extend_to = min(start + soft_max, n)
            ext = block[start:extend_to]
            br2 = _best_break(ext, min_pos=min_pos)
            if br2 is not None:
                end = start + br2
            else:
                sp = window.rfind(" ")
                if sp >= min_pos:
                    end = start + sp + 1
        piece = block[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        start = nxt if nxt > start else end
    return out




def tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD.finditer(text or "")}


# Parent section size for hierarchical retrieval (Neon #9 / parent-document pattern).
# Children stay at _MAX_CHUNK for precise BM25/dense match; parents hold section context
# for expand-at-read (summaries, NLI bag, agent answers). No tutor-specific fields.
_PARENT_MAX = 2400


def parent_child_enabled() -> bool:
    """Hierarchical parent/child chunks (default ON). KNOWLEDGE_PARENT_CHILD=0 disables."""
    import os as _os
    v = (_os.environ.get("KNOWLEDGE_PARENT_CHILD", "1") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def parent_expand_enabled() -> bool:
    """
    When ON, search hits may substitute child text with parent section for
    downstream LLM context. Ranking still used the child. Default ON with
    parent-child; set KNOWLEDGE_PARENT_EXPAND=0 for child-only snippets.
    """
    import os as _os
    if not parent_child_enabled():
        return False
    v = (_os.environ.get("KNOWLEDGE_PARENT_EXPAND", "1") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _heading_of_block(block: str) -> str:
    first = (block or "").split("\n", 1)[0]
    if _HEADING.match(first):
        return first.lstrip("#").strip()
    return ""


def _split_heading_sections(raw: str) -> list[dict[str, str]]:
    """Coarse section split on markdown headings (parents)."""
    parts: list[str] = []
    buf: list[str] = []
    for line in raw.split("\n"):
        if _HEADING.match(line) and buf:
            parts.append("\n".join(buf).strip())
            buf = [line]
        else:
            buf.append(line)
    if buf:
        parts.append("\n".join(buf).strip())
    sections: list[dict[str, str]] = []
    for block in parts:
        if not block.strip():
            continue
        sections.append({
            "heading": _heading_of_block(block),
            "text": block.strip(),
        })
    return sections


def _chunk_leaf_blocks(
    block: str,
    *,
    max_chars: int,
    min_chars: int,
    heading: str,
) -> list[str]:
    """Paragraph/blank + hard-split into leaf texts."""
    parts: list[str] = []
    buf: list[str] = []
    for line in block.split("\n"):
        if line.strip() == "" and buf:
            parts.append("\n".join(buf).strip())
            buf = []
        else:
            buf.append(line)
    if buf:
        parts.append("\n".join(buf).strip())
    parts = [p for p in parts if p]

    overlap = min(max(40, int(max_chars * 0.12)), max(20, max_chars // 4))
    final_blocks: list[str] = []
    for p in parts:
        if len(p) <= max_chars:
            final_blocks.append(p)
        else:
            final_blocks.extend(_hard_split(p, max_chars, overlap))

    merged: list[str] = []
    for display in final_blocks:
        if heading and not _HEADING.match(display.split("\n", 1)[0]):
            disp = f"## {heading}\n{display}"
        else:
            disp = display
        disp = disp.strip()
        if len(disp) < min_chars and merged:
            combined = (merged[-1] + "\n\n" + disp).strip()
            if len(combined) <= int(max_chars * 1.25):
                merged[-1] = combined
                continue
        merged.append(disp)
    return merged


def split_into_chunks(
    text: str,
    *,
    max_chars: int = _MAX_CHUNK,
    min_chars: int = _MIN_CHUNK,
    merge_under: int = _MERGE_UNDER,
    parent_max_chars: int | None = None,
) -> list[dict[str, Any]]:
    """
    Split plain text / markdown into retrieval chunks.

    Default path (``KNOWLEDGE_PARENT_CHILD=1``, Neon #9):
      1. Section parents on markdown headings (capped at parent_max_chars).
      2. Children = leaf chunks inside each parent (max_chars).
      3. Each child carries ``parent_id``, ``parent_text``, ``heading``.

    Ranking / embeddings use **child** text (precise match). Optional expand
    (``KNOWLEDGE_PARENT_EXPAND``) substitutes parent text at read time for
    richer LLM context — same pattern as LlamaIndex ParentDocumentRetriever.

    Flat path (``KNOWLEDGE_PARENT_CHILD=0``): previous single-level split;
    parent_* fields are None.
    """
    raw = (text or "").replace("\r\n", "\n").strip()
    if not raw:
        return []

    pmax = int(parent_max_chars) if parent_max_chars else _PARENT_MAX
    use_pc = parent_child_enabled()

    if use_pc:
        sections = _split_heading_sections(raw)
        parents: list[dict[str, str]] = []
        for sec in sections:
            body = sec["text"]
            head = sec["heading"]
            if len(body) <= pmax:
                parents.append(sec)
            else:
                overlap = min(80, pmax // 8)
                for piece in _hard_split(body, pmax, overlap):
                    parents.append({
                        "heading": head or _heading_of_block(piece),
                        "text": piece.strip(),
                    })

        chunks: list[dict[str, Any]] = []
        for pi, parent in enumerate(parents):
            ptext = parent["text"]
            phead = parent["heading"] or _heading_of_block(ptext)
            parent_id = f"p{pi}"
            leaves = _chunk_leaf_blocks(
                ptext, max_chars=max_chars, min_chars=min_chars, heading=phead,
            )
            if not leaves:
                leaves = [ptext[:max_chars]]
            for leaf in leaves:
                chunks.append({
                    "text": leaf.strip(),
                    "heading": phead or None,
                    "index": len(chunks),
                    "parent_id": parent_id,
                    "parent_text": ptext,
                    "level": "child",
                })
        return chunks

    # ---- flat path (legacy / opt-out) ----
    parts: list[str] = []
    buf: list[str] = []
    for line in raw.split("\n"):
        if _HEADING.match(line) and buf:
            parts.append("\n".join(buf).strip())
            buf = [line]
        elif line.strip() == "" and buf:
            parts.append("\n".join(buf).strip())
            buf = []
        else:
            buf.append(line)
    if buf:
        parts.append("\n".join(buf).strip())

    parts = [p for p in parts if p]
    overlap = min(max(40, int(max_chars * 0.12)), max(20, max_chars // 4))

    final_blocks: list[str] = []
    for block in parts:
        if len(block) <= max_chars:
            final_blocks.append(block)
        else:
            final_blocks.extend(_hard_split(block, max_chars, overlap))

    chunks: list[dict[str, Any]] = []
    last_heading = ""
    for block in final_blocks:
        heading = ""
        first = block.split("\n", 1)[0]
        if _HEADING.match(first):
            heading = first.lstrip("#").strip()
            last_heading = heading
        elif last_heading:
            heading = last_heading

        if heading and not _HEADING.match(block.split("\n", 1)[0]):
            display = f"## {heading}\n{block}"
        else:
            display = block

        if len(display.strip()) < min_chars and chunks:
            prev = chunks[-1]
            combined = (prev["text"] + "\n\n" + display).strip()
            if len(combined) <= int(max_chars * 1.25):
                prev["text"] = combined
                continue

        chunks.append({
            "text": display.strip(),
            "heading": heading or None,
            "index": len(chunks),
            "parent_id": None,
            "parent_text": None,
            "level": "flat",
        })
    return chunks


def apply_parent_expand(item: dict[str, Any], *, max_chars: int = _PARENT_MAX) -> dict[str, Any]:
    """
    If parent expand is on and the hit has parent_text, return a copy whose
    ``text`` is the parent section (capped). Ranking fields unchanged.
    Generic — any agent can call this on retrieve hits.
    """
    if not parent_expand_enabled():
        return item
    parent = (item.get("parent_text") or "").strip()
    if not parent:
        return item
    out = dict(item)
    if len(parent) > max_chars:
        parent = parent[: max_chars - 1] + "…"
    out["text"] = parent
    out["expanded_from_child"] = True
    return out


def structural_rank_bonus(text: str, query: str = "") -> float:
    """
    Optional soft preference for definition/rule prose over walkthroughs.

    **Default OFF** (Neon audit 2026-12-15): timestamp/table/example penalties
    encode doc-bias against papers, protocols and financial tables. Enable only
    via KNOWLEDGE_STRUCTURAL_BONUS=1 when you explicitly want walkthrough demotion.
    """
    import os as _os
    if _os.environ.get("KNOWLEDGE_STRUCTURAL_BONUS", "0").strip().lower() not in (
        "1", "true", "yes", "on",
    ):
        return 0.0
    t = text or ""
    if not t.strip():
        return -2.0
    low = t.lower()
    bonus = 0.0

    # Fenced code / diagram languages common in technical notes
    if "```" in t:
        bonus -= 4.0
    if "mermaid" in low or "xychart" in low or "flowchart" in low:
        bonus -= 3.0
    # Wide markdown tables
    if t.count("|") >= 10 and t.count("\n") >= 3:
        bonus -= 1.5

    # Clock times / timeline walkthroughs (09:15, 11:00, ...) — examples, not rules
    import re as _re
    times = _re.findall(r"\b\d{1,2}:\d{2}\b", t)
    if len(times) >= 3:
        bonus -= 4.0
    elif len(times) >= 2:
        bonus -= 2.5
    elif len(times) == 1:
        bonus -= 0.8

    # Explicit example/scenario markers (small multilingual set; structure still dominates)
    for marker in ("voorbeeld", "example", "scenario", "walkthrough", "for example", "bijvoorbeeld"):
        if marker in low:
            bonus -= 1.5
            break

    n = len(t)
    non_space = max(1, sum(1 for c in t if not c.isspace()))
    special = sum(
        1
        for c in t
        if not (c.isalnum() or c.isspace() or c in ".,;:?!-'" + '"' + "()[]{}")
    )
    special_ratio = special / non_space
    if special_ratio > 0.28:
        bonus -= 2.5
    elif special_ratio > 0.16:
        bonus -= 1.0

    # Prefer compact rule-sized prose
    if 60 <= n <= 550:
        bonus += 1.2
    elif 550 < n <= 900:
        bonus += 0.3
    elif n > 1400:
        bonus -= 1.2

    sentences = t.count(". ") + t.count(".\n") + t.count("? ") + t.count("! ")
    if n >= 80 and sentences >= 1:
        bonus += min(1.2, 0.4 * sentences)

    # High digit density without many sentences → table/timeline residue
    digits = sum(1 for c in t if c.isdigit())
    if n >= 100 and digits / n > 0.12 and sentences <= 1:
        bonus -= 2.0

    # Query-aware: if the ask is about absence/only, prefer chunks that also
    # state absence/contrast (generic tokens, no subject vocabulary).
    qlow = (query or "").lower()
    absence_q = {"zonder", "without", "alleen", "only", "nooit", "never", "geen", "not"}
    qtok = set(_re.findall(r"[a-zA-Zà-öø-ÿÀ-ÖØ-ß0-9]{3,}", qlow))
    if qtok & absence_q:
        if any(a in low for a in absence_q):
            bonus += 2.0
        # Timeline-heavy chunks are especially bad for absence claims
        if len(times) >= 2:
            bonus -= 1.5

    return bonus




def excerpt_for_query(text: str, query: str = "", *, max_chars: int = 350) -> str:
    """
    Truncate text for a narrow model window (e.g. judge).

    If query tokens appear in the text, return a window centered on the densest
    hit region so decisive sentences are not lost to a blind prefix cut.
    """
    t = (text or "").strip()
    if not t:
        return ""
    if len(t) <= max_chars:
        return t
    qtok = tokens(query)
    if not qtok:
        return t[:max_chars]

    lower = t.lower()
    # Score sliding windows by how many distinct query tokens they contain
    best_start = 0
    best_score = -1
    step = max(40, max_chars // 6)
    for start in range(0, max(1, len(t) - max_chars + 1), step):
        window = lower[start : start + max_chars]
        score = sum(1 for tok in qtok if tok in window)
        # Prefer earlier windows on ties (stable)
        if score > best_score:
            best_score = score
            best_start = start

    if best_score <= 0:
        return t[:max_chars]

    # Snap start slightly earlier to keep a sentence beginning when possible
    start = best_start
    if start > 0:
        snap = t.rfind(". ", max(0, start - 80), start)
        if snap != -1:
            start = snap + 2
    end = min(len(t), start + max_chars)
    out = t[start:end].strip()
    if start > 0:
        out = "…" + out
    if end < len(t):
        out = out + "…"
    return out
