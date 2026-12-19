"""
Atomic claim decomposition — domain-agnostic, document-independent.

Industry pattern (FActScore / Ragas faithfulness / MiniCheck usage notes):
  1. Split a learner utterance into short self-contained factual claims.
  2. Drop non-checkable material (questions, pure hedges, pure meta).
  3. Verify each claim against evidence; aggregate later.

This module does *not* call an LLM. Heuristic split is deterministic and cheap.
Callers that already have LLM-produced atomic claims (e.g. tutor judge) should
prefer those texts and only fall back to ``decompose_claims`` when missing.

No domain word lists. Works for NL/EN and similar European orthographies.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# Sentence end after . ! ? (any following token), or newlines.
_SENT_SPLIT = re.compile(
    r"(?<=[.!?])\s+|(?<=[.!?])\s*$|\n+",
)

# Pure questions (after strip)
_QUESTION_END = re.compile(r"\?\s*$")

# Hedge / uncertainty only (no separate factual payload worth NLI)
_HEDGE_ONLY = re.compile(
    r"(?is)^("
    r"(i\s+)?(don'?t|do\s+not)\s+know|"
    r"not\s+sure|unsure|uncertain|"
    r"ik\s+weet\s+het\s+niet|niet\s+zeker|onzeker|"
    r"geen\s+idee|no\s+idea|"
    r"maybe|misschien|perhaps"
    r")[\s.]*$"
)

# Meta / discourse about the tutor or the conversation (not domain facts)
_META_START = re.compile(
    r"(?is)^("
    r"you\s+(keep|are\s+stuck|said|asked|claimed)|"
    r"je\s+(blijft|zei|vroeg|beweert)|"
    r"that('s|\s+is)\s+not\s+what\s+i|"
    r"dat\s+is\s+niet\s+wat\s+ik|"
    r"we\s+(already|just)\s+|"
    r"ik\s+zei\s+dat\s+al|"
    r"as\s+i\s+(said|already)|"
    r"terug\s+naar\s+|"
    r"back\s+to\s+"
    r")"
)

# Strip trailing hedge clauses for cleaner atomic text (keep the fact part)
_TRAILING_HEDGE = re.compile(
    r"(?is)\s*[—–-]\s*(daar\s+ben\s+ik\s+nog\s+onzeker\s+over|"
    r"i\s+am\s+still\s+uncertain|"
    r"not\s+sure(?:\s+about\s+that)?|"
    r"nog\s+onzeker)\s*\.?\s*$"
)

_CONTENT_TOK = re.compile(r"[A-Za-zÀ-öø-ÿÀ-ÖØ-ß0-9]{3,}")


@dataclass
class AtomicClaim:
    """One checkable factual unit."""

    text: str
    kind: str = "fact"  # fact | skipped
    reason: str = ""  # why skipped, if any

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "kind": self.kind, "reason": self.reason}


@dataclass
class DecomposeResult:
    claims: list[AtomicClaim] = field(default_factory=list)
    skipped: list[AtomicClaim] = field(default_factory=list)
    source: str = "heuristic"  # heuristic | judge | empty

    @property
    def checkable_texts(self) -> list[str]:
        return [c.text for c in self.claims if c.kind == "fact" and c.text.strip()]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claims": [c.to_dict() for c in self.claims],
            "skipped": [c.to_dict() for c in self.skipped],
            "source": self.source,
            "checkable": self.checkable_texts,
        }


def _split_sentences(text: str) -> list[str]:
    t = (text or "").strip()
    if not t:
        return []
    # Prefer newline paragraphs first
    parts: list[str] = []
    for block in re.split(r"\n+", t):
        block = block.strip()
        if not block:
            continue
        # Light sentence split inside block
        chunks = _SENT_SPLIT.split(block)
        for c in chunks:
            c = (c or "").strip(" \t\"'“”«»")
            if c:
                parts.append(c)
    if not parts:
        parts = [t]
    return parts


def _is_checkable(sentence: str) -> tuple[bool, str]:
    s = (sentence or "").strip()
    if len(s) < 12:
        return False, "too_short"
    # Interrogatives are not factual claims (FActScore / MiniCheck: statements only).
    if _QUESTION_END.search(s):
        return False, "question"
    if _HEDGE_ONLY.match(s):
        return False, "hedge_only"
    if _META_START.match(s):
        return False, "meta"
    # Need at least a few content tokens
    if len(_CONTENT_TOK.findall(s)) < 3:
        return False, "low_content"
    return True, ""


def _clean_fact(sentence: str) -> str:
    s = _TRAILING_HEDGE.sub("", (sentence or "").strip()).strip(" \t,;")
    # Drop leading discourse markers that do not change the proposition
    s = re.sub(
        r"(?is)^(maar|but|en|and|dus|so|want|because)\s+",
        "",
        s,
    ).strip()
    return s


def decompose_claims(
    text: str,
    *,
    max_claims: int = 3,
    prior_atoms: list[str] | None = None,
) -> DecomposeResult:
    """
    Produce up to ``max_claims`` checkable atomic claims.

    Parameters
    ----------
    text:
        Full learner utterance.
    max_claims:
        Cap (FActScore-style small sets; tutor judge uses 1–3).
    prior_atoms:
        If the upstream judge already emitted claim texts, prefer those
        (still filtered for checkability). ``source`` becomes ``judge``.
    """
    max_claims = max(1, min(8, int(max_claims)))
    out = DecomposeResult()

    if prior_atoms:
        out.source = "judge"
        for raw in prior_atoms:
            s = _clean_fact(str(raw or ""))
            ok, reason = _is_checkable(s)
            if ok:
                out.claims.append(AtomicClaim(text=s, kind="fact"))
            else:
                out.skipped.append(AtomicClaim(text=s or str(raw)[:120], kind="skipped", reason=reason))
            if len(out.claims) >= max_claims:
                break
        if out.claims:
            return out
        # Judge atoms all non-checkable → fall through to heuristic on full text
        out.source = "heuristic"

    sentences = _split_sentences(text)
    if not sentences and (text or "").strip():
        sentences = [(text or "").strip()]

    for sent in sentences:
        cleaned = _clean_fact(sent)
        ok, reason = _is_checkable(cleaned)
        if not ok:
            out.skipped.append(AtomicClaim(text=cleaned or sent[:120], kind="skipped", reason=reason))
            continue
        # Dedup near-identical
        if any(_norm_key(cleaned) == _norm_key(c.text) for c in out.claims):
            continue
        out.claims.append(AtomicClaim(text=cleaned, kind="fact"))
        if len(out.claims) >= max_claims:
            break

    # Only fall back to the whole utterance when we could not segment it.
    # If every segment was intentionally skipped (question / hedge / meta),
    # return empty checkable — do not re-accept the concatenated blob.
    if not out.claims and (text or "").strip() and not out.skipped:
        blob = _clean_fact(text)
        ok, reason = _is_checkable(blob)
        if ok:
            out.claims.append(AtomicClaim(text=blob, kind="fact"))
        else:
            out.skipped.append(AtomicClaim(text=blob[:200], kind="skipped", reason=reason or "no_fact"))
            out.source = "empty"
    elif not out.claims and out.skipped:
        out.source = "empty"

    return out


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip(" .")


def claims_from_judge(d: dict | None) -> list[str]:
    """Extract atomic claim texts from a judge dict ``claims`` list."""
    if not isinstance(d, dict):
        return []
    raw = d.get("claims")
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            t = str(item.get("text") or "").strip()
        else:
            t = str(item or "").strip()
        if t:
            out.append(t)
    return out


__all__ = [
    "AtomicClaim",
    "DecomposeResult",
    "decompose_claims",
    "claims_from_judge",
]
