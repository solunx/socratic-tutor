#!/usr/bin/env python3
"""
Gold-claim eval for knowledge + verify (document-agnostic).

Loads JSONL: doc_id, claim_id, claim, label in {true,false,not_in_doc}
For each claim:
  - evidence_for(claim)
  - optional NLI score_claim_against_evidence
  - maps to predicted label (heuristic + NLI)
  - compares to gold

Usage:
  KNOWLEDGE_CONTEXTUAL=1 TUTOR_NLI=1 \\
    KNOWLEDGE_RERANK_DEVICE=cpu VERIFY_NLI_DEVICE=cpu \\
    python tools/eval_gold_claims.py evals/gold_claims_heliogate.jsonl

  python tools/eval_gold_claims.py evals/gold_claims_heliogate.jsonl evals/gold_claims_ems_shared.jsonl
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(json.loads(line))
    return rows


def _nli_scores(nli: dict) -> tuple[str, float, float, float]:
    """Read label + C/E/N from score_claim_against_evidence return shape."""
    label = (nli.get("label") or nli.get("nli_label") or "neutral").lower()
    sc = nli.get("scores") if isinstance(nli.get("scores"), dict) else {}
    c = float(sc.get("contradiction") if sc.get("contradiction") is not None else nli.get("contradiction") or nli.get("C") or 0.0)
    e = float(sc.get("entailment") if sc.get("entailment") is not None else nli.get("entailment") or nli.get("E") or 0.0)
    n = float(sc.get("neutral") if sc.get("neutral") is not None else nli.get("neutral") or nli.get("N") or 0.0)
    return label, c, e, n



def _snip_texts(pack: dict, *, limit: int = 8) -> list[str]:
    out: list[str] = []
    for s in (pack.get("snippets") or pack.get("evidence") or [])[:limit]:
        if isinstance(s, dict):
            tx = (s.get("text") or s.get("snippet") or "").strip()
        else:
            tx = str(s).strip()
        if tx:
            out.append(tx)
    return out


def _print_miss_detail(pack: dict, nli: dict | None) -> None:
    """Measure-only: show what retrieve+NLI actually used on MISS rows."""
    st = (pack or {}).get("status")
    snips = _snip_texts(pack or {}, limit=3)
    print(f"       --- miss detail (ev={st}) ---")
    if isinstance(nli, dict) and "error" not in nli:
        bp = nli.get("best_premise") or ""
        ce_r = nli.get("best_ce_rank")
        ce_s = nli.get("best_ce_score")
        print(f"       best_premise: {(bp or '')[:220]!r}")
        print(f"       best_ce_rank={ce_r}  best_ce_score={ce_s}")
        per = nli.get("per_premise") or []
        if isinstance(per, list) and per:
            print("       nli top premises:")
            for i, row in enumerate(per[:3]):
                if not isinstance(row, dict):
                    continue
                lab = row.get("label")
                sc = row.get("scores") or {}
                c = float(sc.get("contradiction") or 0)
                e = float(sc.get("entailment") or 0)
                tx = (row.get("premise") or row.get("text") or "")[:160]
                print(f"         [{i}] {lab} C={c:.3f} E={e:.3f} | {tx}")
    if snips:
        print("       retrieve top-3:")
        for i, tx in enumerate(snips):
            print(f"         [{i}] {tx[:180]}")
    else:
        print("       retrieve top-3: (empty)")

def _predict_label(claim: str, pack: dict, nli: dict | None) -> tuple[str, str]:
    """
    Map evidence pack + optional NLI to true | false | not_in_doc.
    Conservative, generic — no domain rules, no per-doc thresholds.

    Universal rules:
      1. no / weak evidence → never hard false (absence ≠ contradiction)
      2. NLI label neutral → never hard false
      3. optional extreme CE floor (default -8): only abstain contradiction when
         reranker score is extremely anti-relevant (rare; off via VERIFY_NLI_CE_MIN_SCORE=none)
    """
    status = (pack or {}).get("status") or "not_found"
    snippets = (pack or {}).get("snippets") or (pack or {}).get("evidence") or []
    n_snip = len(snippets) if isinstance(snippets, list) else 0

    if status in ("not_found",) or n_snip == 0:
        return "not_in_doc", "no_evidence"

    # 1) Weak retrieval: abstain by default (absence ≠ proof).
    #    Only promote to true if entailment is strong *and* the premise is
    #    CE-relevant (rank ≤ 1 and score ≥ 0). Generic — no domain rules.
    if status == "weak":
        if not nli:
            return "not_in_doc", "weak_no_nli"
        label, c, e, n = _nli_scores(nli)
        # Weak evidence + high NLI-contra is *not* reliable false:
        # not_in_doc claims often retrieve loosely related text that NLI
        # contradicts spuriously (CE scores are typically largely negative).
        # Abstain unless CE says the premise is actually on-topic.
        high = float(os.environ.get("TUTOR_NLI_HIGH_CONTRA", "0.75"))
        max_c_bag = c
        for row in (nli.get("per_premise") or []):
            if isinstance(row, dict):
                sc = row.get("scores") if isinstance(row.get("scores"), dict) else {}
                max_c_bag = max(max_c_bag, float(sc.get("contradiction") or 0.0))
        try:
            ce_rank_i = int(nli["best_ce_rank"]) if nli.get("best_ce_rank") is not None else None
        except (TypeError, ValueError):
            ce_rank_i = None
        try:
            ce_sc = float(nli["best_ce_score"]) if nli.get("best_ce_score") is not None else None
        except (TypeError, ValueError):
            ce_sc = None
        # CE-ok aligned with live reconcile (verify.api._ce_quality_ok):
        # rank ≤ VERIFY_NLI_CE_MAX_RANK (default 0). Score floor is optional;
        # do NOT require score ≥ 0 — BGE often scores true on-topic refutes negative.
        try:
            max_rank = int(os.environ.get("VERIFY_NLI_CE_MAX_RANK", "0"))
        except ValueError:
            max_rank = 0
        ce_ok = ce_rank_i is not None and ce_rank_i <= max_rank
        # Evidence-bag grounded decisions (same path as check_claim / diagnose)
        bag = nli.get("evidence_bag") if isinstance(nli.get("evidence_bag"), dict) else {}
        bag_applied = bool(nli.get("evidence_bag_applied"))
        if bag_applied and bag.get("grounded") and bag.get("decision") == "contradicted":
            return "false", f"weak_bag_contra_{float(bag.get('confidence') or c):.3f}"
        if bag_applied and bag.get("grounded") and bag.get("decision") == "supported":
            # Exclusive/necessity claims: bag support alone on weak retrieval is
            # not enough if a strong ungrounded-looking contra existed in the bag
            # of sentences — prefer abstain over false true (live uses CE gate).
            if max_c_bag >= high and not ce_ok:
                return "not_in_doc", f"weak_bag_support_vs_contra_c{max_c_bag:.3f}"
            return "true", f"weak_bag_support_{float(bag.get('confidence') or e):.3f}"
        if (label == "contradiction" and c >= high and ce_ok) or (
            max_c_bag >= high and ce_ok
        ):
            return "false", f"weak_ce_ok_contra_{max(max_c_bag, c):.3f}"
        if max_c_bag >= 0.5 and not ce_ok:
            return "not_in_doc", f"weak_ungrounded_contra_{max_c_bag:.3f}"

        if label == "entailment" and e >= 0.5:
            ce_rank = nli.get("best_ce_rank")
            try:
                ce_rank_i = int(ce_rank) if ce_rank is not None else None
            except (TypeError, ValueError):
                ce_rank_i = None
            try:
                ce_sc = float(nli["best_ce_score"]) if nli.get("best_ce_score") is not None else None
            except (TypeError, ValueError):
                ce_sc = None
            if ce_rank_i is not None and ce_rank_i > 1:
                return "not_in_doc", f"weak_entail_ce_rank{ce_rank_i}_e{e:.3f}"
            if ce_sc is not None and ce_sc < 0.0:
                return "not_in_doc", f"weak_entail_neg_ce{ce_sc:.2f}_e{e:.3f}"
            if ce_rank_i is None and ce_sc is None and not nli.get("ce_available"):
                return "not_in_doc", f"weak_entail_no_ce_e{e:.3f}"
            return "true", f"weak_but_entail_{e:.3f}"
        return "not_in_doc", f"weak_abstain_e{e:.3f}_c{c:.3f}"

    if not nli:
        if status == "found":
            return "true", "retrieve_found_no_nli"
        return "not_in_doc", "retrieve_other_no_nli"

    label, c, e, n = _nli_scores(nli)
    high = float(os.environ.get("TUTOR_NLI_HIGH_CONTRA", "0.75"))

    # 3) Extreme CE ungrounded only (default -8; set none to disable)
    ce_min_raw = os.environ.get("VERIFY_NLI_CE_MIN_SCORE", "-8.0")
    ce_floor = None
    if ce_min_raw not in ("", "none", "None", "off"):
        try:
            ce_floor = float(ce_min_raw)
        except ValueError:
            ce_floor = -8.0
    ce_sc_f = None
    try:
        if nli.get("best_ce_score") is not None:
            ce_sc_f = float(nli.get("best_ce_score"))
    except (TypeError, ValueError):
        ce_sc_f = None
    if (
        ce_floor is not None
        and ce_sc_f is not None
        and ce_sc_f < ce_floor
        and bool(nli.get("ce_available"))
        and label == "contradiction"
    ):
        return "not_in_doc", f"ce_ungrounded_sc{ce_sc_f:.2f}_c{c:.3f}"

    # Clear NLI decisions
    if label == "contradiction" and c >= high:
        return "false", f"nli_contra_{c:.3f}"
    if label == "entailment" and e >= 0.5:
        return "true", f"nli_entail_{e:.3f}"
    if label == "contradiction" and c >= 0.5:
        return "false", f"nli_soft_contra_{c:.3f}"

    # 2) Neutral (or weak scores) → abstain, never false via fallback
    if label == "neutral" or (c < 0.4 and e < 0.35):
        return "not_in_doc", f"neutral_abstain_e{e:.3f}_c{c:.3f}_n{n:.3f}"

    if status == "found" and e >= 0.35:
        return "true", f"found_soft_entail_{e:.3f}"
    if e >= c:
        return "true", f"fallback_e{e:.3f}"
    # Remaining low-confidence contradiction without strong label → abstain
    return "not_in_doc", f"low_conf_abstain_c{c:.3f}_e{e:.3f}"


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2

    paths = [Path(p) for p in argv[1:]]
    rows: list[dict] = []
    for p in paths:
        if not p.is_file():
            print(f"missing: {p}", file=sys.stderr)
            return 1
        rows.extend(_load_jsonl(p))

    from knowledge.verify import evidence_for

    nli_on = os.environ.get("TUTOR_NLI", "0").strip() not in ("0", "false", "False", "no", "off")
    score_fn = None
    use_check_claim = False
    if nli_on:
        try:
            # Prefer check_claim so evidence-bag + neutral-fallback match live/diagnose.
            from verify.api import check_claim as _check_claim

            def score_fn(claim, snips, max_premises=6):
                r = _check_claim(claim, snips, max_premises=max_premises)
                d = {
                    "label": r.label,
                    "scores": dict(r.scores or {}),
                    "best_premise": r.best_premise,
                    "backend": r.backend,
                }
                d.update(dict(r.detail or {}))
                return d

            use_check_claim = True
        except Exception as ex:
            try:
                from verify.nli import score_claim_against_evidence
                score_fn = score_claim_against_evidence
                print(f"check_claim unavailable ({ex}); using score_claim_against_evidence")
            except Exception as ex2:
                print(f"NLI import failed: {ex2}", file=sys.stderr)

    print("=" * 72)
    print("GOLD CLAIM EVAL")
    print(f"  claims={len(rows)}  nli={bool(score_fn)}  check_claim={use_check_claim}  contextual={os.environ.get('KNOWLEDGE_CONTEXTUAL', '0')}")
    print("=" * 72)

    tallies = {
        "n": 0,
        "ok": 0,
        "by_gold": {"true": [0, 0], "false": [0, 0], "not_in_doc": [0, 0]},
    }
    confusions: dict[str, int] = {}

    for row in rows:
        claim = (row.get("claim") or "").strip()
        gold = (row.get("label") or "").strip().lower()
        cid = row.get("claim_id") or "?"
        doc = row.get("doc_id") or "?"
        if gold not in ("true", "false", "not_in_doc"):
            print(f"SKIP {cid}: bad label {gold!r}")
            continue

        pack = evidence_for(claim)
        nli = None
        if score_fn:
            snips = _snip_texts(pack, limit=8)
            try:
                nli = score_fn(claim, snips)
            except Exception as ex:
                nli = {"error": str(ex)}

        pred, reason = _predict_label(claim, pack, nli if isinstance(nli, dict) and "error" not in nli else None)
        ok = pred == gold
        tallies["n"] += 1
        if ok:
            tallies["ok"] += 1
        gpair = tallies["by_gold"].setdefault(gold, [0, 0])
        gpair[1] += 1
        if ok:
            gpair[0] += 1
        key = f"{gold}→{pred}"
        confusions[key] = confusions.get(key, 0) + 1

        mark = "OK" if ok else "MISS"
        st = pack.get("status")
        nlab = ""
        if isinstance(nli, dict) and "error" not in nli:
            _lab, _c, _e, _n = _nli_scores(nli)
            nlab = f" nli={_lab} C={_c:.3f} E={_e:.3f} N={_n:.3f}"
        elif isinstance(nli, dict) and nli.get("error"):
            nlab = f" nli_err={nli['error'][:60]}"
        print(f"[{mark}] {doc}/{cid}  gold={gold} pred={pred}  ev={st}{nlab}")
        print(f"       reason={reason}")
        print(f"       claim: {claim[:120]}")
        if not ok:
            _print_miss_detail(pack, nli if isinstance(nli, dict) else None)

    print("-" * 72)
    n, ok = tallies["n"], tallies["ok"]
    acc = (ok / n) if n else 0.0
    print(f"accuracy: {ok}/{n} = {acc:.1%}")
    for g, (hit, tot) in tallies["by_gold"].items():
        if tot:
            print(f"  {g:12} {hit}/{tot} = {hit/tot:.1%}")
    print("confusion (gold→pred):")
    for k, v in sorted(confusions.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    print("=" * 72)
    return 0 if ok == n and n else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
