"""
Multilingual NLI backend (entailment / neutral / contradiction).

Default model: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
  - XNLI + MNLI; strong Dutch (and ~100 languages)
  - ~279M params; runs on CPU; optional CUDA

No tutor imports. Lazy-loads weights on first call.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get(
    "VERIFY_NLI_MODEL",
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
).strip()

# Softmax thresholds (calibrate later on your domain; conservative defaults).
ENTAIL_THRESHOLD = float(os.environ.get("VERIFY_NLI_ENTAIL_T", "0.45"))
CONTRA_THRESHOLD = float(os.environ.get("VERIFY_NLI_CONTRA_T", "0.45"))

_LABELS = ("entailment", "neutral", "contradiction")

_model = None
_tokenizer = None
_device = None
_id2label: dict[int, str] = {}
_load_error: str | None = None


def available() -> bool:
    """True if transformers+torch import and model load succeeded (or can be tried)."""
    if _load_error:
        return False
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: F401
        return True
    except Exception:
        return False


def _env_device() -> str:
    return (os.environ.get("VERIFY_NLI_DEVICE") or "auto").strip().lower()


def _min_free_vram_bytes() -> int:
    try:
        return int(float(os.environ.get("VERIFY_NLI_MIN_FREE_GB", "1.0")) * (1024**3))
    except (TypeError, ValueError):
        return 1024**3


def _resolve_device():
    import torch

    prefer = _env_device()
    if prefer in ("cpu", "none"):
        return torch.device("cpu")
    if prefer == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("verify.nli: cuda requested but unavailable → CPU")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        free, _total = torch.cuda.mem_get_info()
        if free < _min_free_vram_bytes():
            logger.info(
                "verify.nli: free VRAM %.0f MiB < threshold → CPU",
                free / (1024**2),
            )
            return torch.device("cpu")
    except Exception:
        pass
    return torch.device("cuda")


def _ensure_loaded() -> bool:
    global _model, _tokenizer, _device, _id2label, _load_error
    if _model is not None:
        return True
    if _load_error:
        return False
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = DEFAULT_MODEL
        _device = _resolve_device()
        logger.info("verify.nli: loading %s on %s", name, _device)
        _tokenizer = AutoTokenizer.from_pretrained(name)
        if _device.type == "cuda":
            _model = AutoModelForSequenceClassification.from_pretrained(
                name, torch_dtype=torch.float16
            )
        else:
            _model = AutoModelForSequenceClassification.from_pretrained(name)
        _model.to(_device)
        _model.eval()
        # Prefer model config labels when present
        cfg = getattr(_model, "config", None)
        raw = getattr(cfg, "id2label", None) or {}
        if raw:
            _id2label = {int(k): str(v).lower() for k, v in raw.items()}
        else:
            _id2label = {i: lab for i, lab in enumerate(_LABELS)}
        return True
    except Exception as e:
        _load_error = f"{type(e).__name__}: {e}"
        logger.warning("verify.nli: backend unavailable (%s)", _load_error)
        return False


def _move_to_cpu() -> None:
    global _device
    import torch

    if _model is None:
        return
    if _device is not None and _device.type == "cpu":
        return
    try:
        _model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _device = torch.device("cpu")
        logger.warning("verify.nli: CUDA OOM → fell back to CPU for this process")
    except Exception as e:
        logger.warning("verify.nli: CPU fallback failed (%s)", e)


def score_pair(premise: str, hypothesis: str) -> dict[str, float]:
    """
    Score one (premise, hypothesis) pair.

    Returns dict with keys entailment / neutral / contradiction (probabilities).
    Empty dict if backend unavailable or inputs empty.
    """
    premise = (premise or "").strip()
    hypothesis = (hypothesis or "").strip()
    if not premise or not hypothesis:
        return {}
    if not _ensure_loaded():
        return {}
    try:
        import torch

        assert _tokenizer is not None and _model is not None
        inputs = _tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(_device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = _model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()
        out: dict[str, float] = {lab: 0.0 for lab in _LABELS}
        for i, p in enumerate(probs):
            lab = _id2label.get(i, _LABELS[i] if i < len(_LABELS) else f"label_{i}")
            # Normalize common variants
            lab = lab.lower().replace("label_", "")
            if "entail" in lab:
                out["entailment"] = float(p)
            elif "contradict" in lab:
                out["contradiction"] = float(p)
            elif "neutral" in lab:
                out["neutral"] = float(p)
        return out
    except Exception as e:
        is_oom = "out of memory" in str(e).lower() or e.__class__.__name__ in (
            "OutOfMemoryError",
            "CUDAOutOfMemoryError",
        )
        if is_oom and _device is not None and getattr(_device, "type", None) == "cuda":
            _move_to_cpu()
            try:
                inputs = _tokenizer(
                    premise,
                    hypothesis,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                inputs = {k: v.to(_device) for k, v in inputs.items()}
                with torch.no_grad():
                    logits = _model(**inputs).logits[0]
                    probs = torch.softmax(logits, dim=-1).tolist()
                out = {lab: 0.0 for lab in _LABELS}
                for i, p in enumerate(probs):
                    lab = _id2label.get(i, _LABELS[i] if i < len(_LABELS) else f"label_{i}")
                    lab = lab.lower().replace("label_", "")
                    if "entail" in lab:
                        out["entailment"] = float(p)
                    elif "contradict" in lab:
                        out["contradiction"] = float(p)
                    elif "neutral" in lab:
                        out["neutral"] = float(p)
                return out
            except Exception as e2:
                logger.warning("verify.nli: score_pair failed after CPU fallback (%s)", type(e2).__name__)
                return {}
        logger.warning("verify.nli: score_pair failed (%s: %s)", type(e).__name__, e)
        return {}


def label_from_scores(
    scores: dict[str, float],
    *,
    entail_t: float | None = None,
    contra_t: float | None = None,
) -> str:
    """Map probability dict → entailment | contradiction | neutral."""
    if not scores:
        return "neutral"
    et = ENTAIL_THRESHOLD if entail_t is None else entail_t
    ct = CONTRA_THRESHOLD if contra_t is None else contra_t
    e = float(scores.get("entailment") or 0)
    c = float(scores.get("contradiction") or 0)
    if c >= ct and c >= e:
        return "contradiction"
    if e >= et and e > c:
        return "entailment"
    return "neutral"


def _content_tokens(text: str) -> set[str]:
    import re
    return {t for t in re.findall(r"[a-zA-Zà-öø-ÿÀ-ÖØ-ß0-9]{3,}", (text or "").lower())}


def _is_heading_unit(text: str) -> bool:
    """True for pure section titles (markdown or short title-only lines).

    FEVEROUS keeps titles as *context*, not as sole evidence units. Scoring a
    claim against ``### De jacht…`` alone produces noisy high-contra.
    """
    import re
    s = (text or "").strip()
    if not s:
        return True
    if re.match(r"^#{1,6}\s+\S", s):
        # Markdown heading: pure if no sentence body after the title line
        rest = re.sub(r"^#{1,6}\s+[^\n]+\n?", "", s).strip()
        return not rest
    # Short title-like line without sentence punctuation
    if len(s) < 80 and "\n" not in s and not re.search(r"[.!?]", s):
        words = s.split()
        if 1 <= len(words) <= 12:
            # Likely a bare heading / path fragment, not a rule sentence
            return True
    return False


def _extract_section_heading(chunk: str) -> str:
    """Pull a leading markdown/section heading from a chunk for context prefix."""
    import re
    raw = (chunk or "").strip()
    if not raw:
        return ""
    first = raw.split("\n", 1)[0].strip()
    m = re.match(r"^#{1,6}\s+(.+)$", first)
    if m:
        return m.group(1).strip()[:120]
    # Chunking sometimes stores heading without hashes on first line
    if len(first) < 80 and not re.search(r"[.!?]$", first) and len(first.split()) <= 12:
        body = raw[len(first):].strip()
        if body:
            return first[:120]
    return ""


def _sentence_units(text: str, *, min_len: int = 24, max_units: int = 12) -> list[str]:
    """
    Split a passage into sentence-ish units for NLI.

    Industry pattern (FEVER / SciFact / DocNLI pipelines): score the claim
    against *sentences*, not whole multi-regime paragraphs. A single chunk that
    mixes a true rule with a neighbouring contrast sentence otherwise produces
    muddy entailment on the full string.

    Generic punctuation/newline split — no domain vocabulary.
    """
    import re

    raw = (text or "").strip()
    if not raw:
        return []
    # Keep short passages whole (but not pure headings)
    if len(raw) < 120 and raw.count(". ") + raw.count(".\n") <= 1:
        return [] if _is_heading_unit(raw) else [raw]

    parts = re.split(r"(?<=[.!?])\s+|\n+", raw)
    units: list[str] = []
    for p in parts:
        s = re.sub(r"\s+", " ", (p or "").strip())
        if not s:
            continue
        # Strip leading markdown hashes from a unit that is only a heading
        if _is_heading_unit(s):
            continue
        s = re.sub(r"^#{1,6}\s+", "", s).strip()
        if len(s) < min_len:
            # Glue tiny fragments onto previous unit when possible
            if units and len(s) >= 8:
                units[-1] = (units[-1] + " " + s).strip()
            continue
        units.append(s)
        if len(units) >= max_units:
            break
    return units or ([] if _is_heading_unit(raw) else [raw])


def _overlap_count(claim_tok: set[str], text: str) -> int:
    if not claim_tok:
        return 0
    return len(claim_tok & _content_tokens(text))


def _expand_to_sentence_premises(
    evidence: list[str],
    *,
    claim: str = "",
    max_chunks: int,
    max_units_total: int,
) -> list[str]:
    """
    Expand top evidence chunks into sentence premises (cap total units).

    FEVEROUS-style: section titles are *context*, not sole premises.
    - Pure heading units are skipped.
    - Content sentences get the section heading prepended when available
      (``Heading. Sentence…``) so NLI sees regime/scope.
    - When ``claim`` is set, prefer units with content-token overlap; zero-
      overlap units are dropped when any overlapping unit exists.
    - Output is ranked by overlap (desc) so best-of / cascade see aligned
      premises first.
    """
    claim_tok = _content_tokens(claim) if claim else set()
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    for chunk in evidence[: max(1, max_chunks)]:
        heading = _extract_section_heading(chunk)
        for unit in _sentence_units(chunk):
            if _is_heading_unit(unit):
                continue
            # Prepend section context (once) — do not drop titles entirely
            if heading:
                h_low = heading.lower()
                u_low = unit.lower()
                if h_low not in u_low and not u_low.startswith(h_low[:20]):
                    unit = f"{heading}. {unit}"
            key = unit[:160].lower()
            if key in seen:
                continue
            seen.add(key)
            ov = _overlap_count(claim_tok, unit)
            scored.append((ov, unit))
            if len(scored) >= max_units_total * 2:
                break
        if len(scored) >= max_units_total * 2:
            break

    if not scored:
        return []

    # Prefer overlapping units; only fall back to zero-overlap if nothing else
    with_ov = [u for ov, u in scored if ov > 0]
    if claim_tok and with_ov:
        ranked = sorted(
            ((ov, u) for ov, u in scored if ov > 0),
            key=lambda x: (-x[0], -len(x[1])),
        )
    else:
        ranked = sorted(scored, key=lambda x: (-x[0], -len(x[1])))

    out: list[str] = []
    for _ov, u in ranked:
        out.append(u)
        if len(out) >= max_units_total:
            break
    return out


def _sentence_rerank_enabled() -> bool:
    v = os.environ.get("VERIFY_NLI_SENTENCE_RERANK", "1").strip()
    return v not in ("0", "false", "False", "no", "off")


def dual_path_enabled() -> bool:
    """
    Dual-path CE (support vs refute) — industry FEVER / RAG-verify pattern.

    Support path: CE(claim, premise) ranks evidence for entailment.
    Refute path:  CE(refute_query, premise) ranks evidence for contradiction.

    High-contra may only force/fill false when the premise is top-ranked on
    the *refute* path (not the claim-similarity path). Prevents lexical
    topic-overlap (shared content words) from blocking genuine refutes.

    Env: VERIFY_NLI_DUAL_PATH=1|true|yes|on  (default off — measure first)
    Generic: uses knowledge.verify.refute_queries (no domain lexicon).
    """
    v = os.environ.get("VERIFY_NLI_DUAL_PATH", "0").strip().lower()
    return v in ("1", "true", "yes", "on")



def multi_agg_enabled() -> bool:
    """
    Multi-premise aggregation (FActScore / support-first style).

    If any premise has strong entailment (E >= 0.5), the claim is treated as
    supported — even if another premise scores high contradiction on a
    partial string match. Contradiction wins only when no strong support exists.

    Generic; no domain rules. Env: VERIFY_NLI_MULTI_AGG (default 1).
    """
    v = os.environ.get("VERIFY_NLI_MULTI_AGG", "1").strip()
    return v not in ("0", "false", "False", "no", "off")


def _thin_premise_penalty(text: str) -> float:
    """Soft penalty for label-like / numbered section leads (generic).

    Cross-encoders often rank short section titles highly because they share
    the topic word with the claim, yet they carry little verifiable content.
    Penalise — do not drop — so substantive sentences can win the tie.
    """
    import re
    s = (text or "").strip()
    if not s:
        return 0.35
    pen = 0.0
    # Leading "12. Title…" / "7. Section, subtitle"
    if re.match(r"^\d{1,3}\.\s+\S", s):
        pen += 0.15
    ntok = len(_content_tokens(s))
    if ntok <= 4:
        pen += 0.20
    elif ntok <= 6:
        pen += 0.08
    if len(s) < 60:
        pen += 0.08
    return min(0.45, pen)


def _rerank_sentence_premises(
    claim: str,
    units: list[str],
    *,
    top_k: int,
    full_meta: bool = False,
) -> tuple[list[str], dict[str, tuple[int, float]]]:
    """
    Cross-encoder rank of sentence premises vs claim (industry stage-2).

    Returns (ranked_units, ce_meta) where ce_meta maps unit text →
    (rank, adjusted_score). Rank 0 is most relevant. Used as dual-signal
    gate in reconcile: high-contra may only force false on top-ranked
    premises (no lexical heuristics).

    ``full_meta=True``: assign ranks to *all* units (needed for dual-path
    refute axis so a high-contra sentence outside the display top-k still
    carries a refute rank for the gate). Ranked list is still truncated
    to ``top_k``.

    Reuses ``knowledge.rerank`` (BAAI/bge-reranker-v2-m3 by default).
    Falls back to overlap order when CE is disabled / unavailable.
    """
    if not units or not (claim or "").strip():
        out = list(units[: max(1, top_k)])
        return out, {u: (i, 0.0) for i, u in enumerate(out)}
    k = max(1, int(top_k))
    claim_tok = _content_tokens(claim)

    def _overlap_order() -> tuple[list[str], dict[str, tuple[int, float]]]:
        ranked = sorted(
            units,
            key=lambda u: (-_overlap_count(claim_tok, u), -len(u)),
        )
        out = list(ranked[:k])
        src = ranked if full_meta else out
        # No CE scores — mark rank but signal absence with score None via -inf
        return out, {u: (i, float("-inf")) for i, u in enumerate(src)}

    if not _sentence_rerank_enabled():
        return _overlap_order()
    try:
        from knowledge import rerank as RR
        if not RR.enabled() or not RR.available():
            return _overlap_order()
        scores = RR.score_pairs(claim, list(units))
    except Exception:
        return _overlap_order()
    if not scores or all(abs(float(x)) < 1e-12 for x in scores):
        return _overlap_order()

    # CE score only. Optional thin-title penalty = model-bias correction.
    # Disable: VERIFY_NLI_THIN_PENALTY=0
    use_thin = os.environ.get("VERIFY_NLI_THIN_PENALTY", "1").strip() not in (
        "0", "false", "False", "no", "off",
    )
    blended: list[tuple[float, str]] = []
    for sc, u in zip(scores, units):
        adj = float(sc)
        if use_thin:
            adj -= _thin_premise_penalty(u)
        blended.append((adj, u))
    blended.sort(key=lambda x: -x[0])
    out = [u for _, u in blended[:k]]
    src = blended if full_meta else blended[:k]
    meta = {u: (i, sc) for i, (sc, u) in enumerate(src)}
    return out, meta


def score_claim_against_evidence(
    claim: str,
    evidence: list[str],
    *,
    max_premises: int = 6,
    cascade: bool | None = None,
) -> dict[str, Any]:
    """
    Score claim against evidence (sentence-level by default).

    Pipeline (aligned with FEVER-style fact verification + production RAG):
      1. Take top evidence passages (max_premises chunks).
      2. Split each into sentence units (``VERIFY_NLI_SENTENCE=0`` disables).
      3. Optional cross-encoder sentence rank (``VERIFY_NLI_SENTENCE_RERANK``,
         default on) via ``knowledge.rerank`` — same BGE model as chunk stage.
      4. Score claim vs each unit; aggregate best-of by strength.
      5. Never max-pool class scores across units.

    Cascade (``VERIFY_NLI_CASCADE=1``):
      Stop at the first decisive entailment/contradiction in list order.

    Conflict: both labels appear with *close mid-range* scores → neutral.
    A clearly stronger side (gap > 0.12) keeps its label — so a sharp
    contradiction sentence can beat a soft entailment from a contrast clause.

    Returns label, scores, best_premise, per_premise, backend, conflict, cascade_stopped.
    """
    claim = (claim or "").strip()
    texts = [str(t).strip() for t in (evidence or []) if str(t).strip()]
    texts = texts[: max(1, max_premises)]
    empty = {
        "label": "neutral",
        "scores": {lab: 0.0 for lab in _LABELS},
        "best_premise": None,
        "per_premise": [],
        "backend": DEFAULT_MODEL if available() else "unavailable",
        "cascade_stopped": False,
        "conflict": False,
        "sentence_reranked": False,
        "best_ce_rank": None,
        "best_ce_score": None,
        "ce_available": False,
    }
    if not claim or not texts:
        return empty
    if not _ensure_loaded():
        empty["backend"] = f"unavailable:{_load_error or 'no-deps'}"
        return empty

    # Sentence expansion (default on) — the main fix for mixed-regime chunks
    use_sentences = os.environ.get("VERIFY_NLI_SENTENCE", "1").strip() not in (
        "0", "false", "False", "no", "off",
    )
    sentence_reranked = False
    ce_meta: dict[str, tuple[int, float]] = {}
    refute_meta: dict[str, tuple[int, float]] = {}
    dual_path = dual_path_enabled()
    refute_query_used: str | None = None
    if use_sentences:
        # Wider pool for CE rank, then cut to what NLI will score
        max_units = max(12, max_premises * 5)
        texts = _expand_to_sentence_premises(
            texts,
            claim=claim,
            max_chunks=max_premises,
            max_units_total=max_units,
        ) or texts
        before = list(texts)
        top_k = max(max_premises, min(8, len(texts) or 1))
        # Support path: CE(claim, unit)
        # full_meta when dual-path so every NLI unit keeps a support rank
        support_ranked, ce_meta = _rerank_sentence_premises(
            claim, texts, top_k=top_k, full_meta=bool(dual_path)
        )
        # Refute path (optional): CE(refute_query, unit) — separate rank axis
        if dual_path and texts:
            try:
                from knowledge.verify import refute_queries
                rqs = refute_queries(claim) or []
            except Exception:
                rqs = []
            if rqs:
                refute_query_used = rqs[0]
                # Rank FULL unit pool; full_meta so every unit gets a refute rank
                # (gate needs rank on the NLI-best high-contra even if not top-k)
                _ref_ranked, refute_meta = _rerank_sentence_premises(
                    refute_query_used,
                    list(before),
                    top_k=max(top_k, min(12, len(before) or 1)),
                    full_meta=True,
                )
                # Ensure NLI also sees top refute-ranked units (not only claim-similar)
                merged: list[str] = []
                seen: set[str] = set()
                for u in list(support_ranked) + list(_ref_ranked):
                    k = (u or "")[:160]
                    if k in seen:
                        continue
                    seen.add(k)
                    merged.append(u)
                    if len(merged) >= max(top_k, 8):
                        break
                texts = merged
            else:
                texts = support_ranked
        else:
            texts = support_ranked
        sentence_reranked = texts != before[: len(texts)] or (
            _sentence_rerank_enabled() and len(before) > 1
        )
    else:
        ce_meta = {u: (i, float("-inf")) for i, u in enumerate(texts)}

    # True CE scores present when any adjusted score is finite
    ce_available = any(
        sc != float("-inf") for (_rank, sc) in ce_meta.values()
    ) or any(
        sc != float("-inf") for (_rank, sc) in refute_meta.values()
    )

    if cascade is None:
        cascade = os.environ.get("VERIFY_NLI_CASCADE", "0").strip() in (
            "1", "true", "True", "yes", "on",
        )

    claim_tok = _content_tokens(claim)
    per: list[dict[str, Any]] = []
    best_premise = None
    best_scores: dict[str, float] = {lab: 0.0 for lab in _LABELS}
    best_label = "neutral"
    best_strength = -1.0
    best_overlap = -1
    best_ce_rank: int | None = None
    best_ce_score: float | None = None
    saw_entail = False
    saw_contra = False
    best_entail_s = -1.0
    best_contra_s = -1.0
    best_entail_prem: str | None = None
    best_contra_prem: str | None = None
    best_entail_ce: tuple[int | None, float | None] = (None, None)
    best_contra_ce: tuple[int | None, float | None] = (None, None)
    cascade_stopped = False

    for prem in texts:
        sc = score_pair(prem, claim)
        if not sc:
            continue
        lab = label_from_scores(sc)
        ov = _overlap_count(claim_tok, prem)
        rank_sc = ce_meta.get(prem)
        support_rank = int(rank_sc[0]) if rank_sc is not None else None
        support_sc = float(rank_sc[1]) if rank_sc is not None else None
        if support_sc is not None and support_sc == float("-inf"):
            support_sc = None
        ref_sc_t = refute_meta.get(prem)
        refute_rank = int(ref_sc_t[0]) if ref_sc_t is not None else None
        refute_sc = float(ref_sc_t[1]) if ref_sc_t is not None else None
        if refute_sc is not None and refute_sc == float("-inf"):
            refute_sc = None
        # Gate axis: contradiction → refute path rank; else support path
        if dual_path and lab == "contradiction" and refute_rank is not None:
            ce_rank, ce_sc = refute_rank, refute_sc
        else:
            ce_rank, ce_sc = support_rank, support_sc
        per.append({
            "premise": prem[:400],
            "scores": sc,
            "label": lab,
            "overlap": ov,
            "ce_rank": ce_rank,
            "ce_score": ce_sc,
            "support_ce_rank": support_rank,
            "support_ce_score": support_sc,
            "refute_ce_rank": refute_rank,
            "refute_ce_score": refute_sc,
        })
        e = float(sc.get("entailment") or 0)
        c = float(sc.get("contradiction") or 0)
        if e >= best_entail_s:
            best_entail_s = e
            best_entail_prem = prem
            best_entail_ce = (ce_rank, ce_sc)
        if c >= best_contra_s:
            best_contra_s = c
            best_contra_prem = prem
            best_contra_ce = (ce_rank, ce_sc)
        if lab == "entailment":
            saw_entail = True
        elif lab == "contradiction":
            saw_contra = True
        # Pure NLI strength. Scope selection is the CE stage above.
        strength = max(c, e)
        if lab != "neutral":
            strength += 0.5
        better = strength > best_strength + 1e-9
        # Stable tie-break: earlier CE rank wins (list order)
        tied = abs(strength - best_strength) <= 1e-9 and best_premise is None
        if better or tied:
            best_strength = strength
            best_overlap = ov
            best_premise = prem
            best_scores = dict(sc)
            best_label = lab
            best_ce_rank = ce_rank
            best_ce_score = ce_sc

        if cascade and lab in ("entailment", "contradiction"):
            best_premise = prem
            best_scores = dict(sc)
            best_label = lab
            best_ce_rank = ce_rank
            best_ce_score = ce_sc
            cascade_stopped = True
            break

    # Close *mid-strength* opposition → neutral; clear winner keeps label
    conflict = (not cascade_stopped) and saw_entail and saw_contra
    if conflict and best_entail_s >= 0 and best_contra_s >= 0:
        gap = abs(best_entail_s - best_contra_s)
        if gap <= 0.12 and max(best_entail_s, best_contra_s) < 0.85:
            best_label = "neutral"
            best_scores = {
                "entailment": best_entail_s,
                "neutral": 0.0,
                "contradiction": best_contra_s,
            }
        elif best_contra_s > best_entail_s:
            best_label = "contradiction"
            best_scores = {
                "entailment": best_entail_s,
                "neutral": 0.0,
                "contradiction": best_contra_s,
            }
        elif best_entail_s > best_contra_s:
            best_label = "entailment"
            best_scores = {
                "entailment": best_entail_s,
                "neutral": 0.0,
                "contradiction": best_contra_s,
            }

    # Multi-premise aggregation (VERIFY_NLI_MULTI_AGG).
    # Fact-verification polarity (VeriScore / FEVER evidence-sets):
    #   strong contradiction anywhere in the bag beats softer support.
    #   Support-first only when no high-contra premise exists.
    # (FActScore-style support-first alone misses false student claims.)
    if multi_agg_enabled() and per and not cascade_stopped:
        support_thr = float(os.environ.get("VERIFY_NLI_SUPPORT_THR", "0.5"))
        high_c = float(os.environ.get("TUTOR_NLI_HIGH_CONTRA", "0.75"))
        if best_contra_s >= high_c:
            best_label = "contradiction"
            best_scores = {
                "entailment": float(max(0.0, best_entail_s)),
                "neutral": float(max(0.0, 1.0 - best_contra_s - max(0.0, best_entail_s))),
                "contradiction": float(best_contra_s),
            }
            if best_contra_prem is not None:
                best_premise = best_contra_prem
                best_ce_rank, best_ce_score = best_contra_ce
        elif best_entail_s >= support_thr:
            best_label = "entailment"
            best_scores = {
                "entailment": float(best_entail_s),
                "neutral": float(max(0.0, 1.0 - best_entail_s - max(0.0, best_contra_s))),
                "contradiction": float(max(0.0, best_contra_s)),
            }
            if best_entail_prem is not None:
                best_premise = best_entail_prem
                best_ce_rank, best_ce_score = best_entail_ce

    # Dual-path: for contradiction, prefer the strongest high-contra premise
    # that ranks best on the *refute* CE axis (not claim-similarity).
    if dual_path and refute_meta and per:
        contra_cands = [
            p for p in per
            if p.get("label") == "contradiction"
            and float((p.get("scores") or {}).get("contradiction") or 0) >= 0.75
        ]
        if contra_cands:
            def _ref_key(p: dict) -> tuple:
                rr = p.get("refute_ce_rank")
                rs = p.get("refute_ce_score")
                # lower rank better; missing rank sorts last
                rank_k = int(rr) if rr is not None else 10**9
                score_k = -float(rs) if rs is not None else 0.0
                c = -float((p.get("scores") or {}).get("contradiction") or 0)
                return (rank_k, score_k, c)
            pick = sorted(contra_cands, key=_ref_key)[0]
            # Only promote if refute axis is available for this premise
            if pick.get("refute_ce_rank") is not None:
                best_label = "contradiction"
                best_scores = dict(pick.get("scores") or best_scores)
                best_premise = pick.get("premise")
                best_ce_rank = pick.get("refute_ce_rank")
                best_ce_score = pick.get("refute_ce_score")
            elif best_label == "contradiction":
                # Fall back: use refute rank of current best if known
                for p in per:
                    if (p.get("premise") or "")[:400] == (best_premise or "")[:400]:
                        if p.get("refute_ce_rank") is not None:
                            best_ce_rank = p.get("refute_ce_rank")
                            best_ce_score = p.get("refute_ce_score")
                        break
        elif best_label == "contradiction" and best_premise:
            for p in per:
                if (p.get("premise") or "")[:400] == (best_premise or "")[:400]:
                    if p.get("refute_ce_rank") is not None:
                        best_ce_rank = p.get("refute_ce_rank")
                        best_ce_score = p.get("refute_ce_score")
                    break

    result = {
        "label": best_label if per else "neutral",
        "scores": best_scores if per else {lab: 0.0 for lab in _LABELS},
        "best_premise": (best_premise[:400] if best_premise else None),
        "per_premise": per,
        "backend": DEFAULT_MODEL,
        "conflict": conflict,
        "cascade_stopped": cascade_stopped,
        "sentence_split": use_sentences,
        "sentence_reranked": bool(sentence_reranked) if use_sentences else False,
        "best_ce_rank": best_ce_rank,
        "best_ce_score": best_ce_score,
        "ce_available": bool(ce_available),
        "dual_path": bool(dual_path),
        "refute_query": refute_query_used,
    }
    # Optional second stage: only when NLI is neutral (MiniCheck / local LLM)
    try:
        from verify.neutral_fallback import apply_to_nli_result
        result = apply_to_nli_result(claim, result)
    except Exception:
        pass
    return result
