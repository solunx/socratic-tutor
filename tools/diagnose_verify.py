#!/usr/bin/env python3
"""
Measure-only dual-signal diagnosis (no production policy change).

Baseline path:
  evidence_for(claim) → sentence expand + CE rank → NLI → reconcile_llm_claim

Always includes multi-premise scan (measure only):
  lists every premise with contradiction ≥ HIGH_CONTRA, plus counterfactuals
  "any high-contra in top-k" and "high-contra AND ce_score ≥ X".

Optional --dual-retrieve (FEVER-style dual-perspective, measure only):
  pool_A = evidence for claim
  pool_B = evidence for generic refute-oriented rewrites of the claim
  merged unique snippets → same NLI / gate
  Compare best_ce_rank and gate outcome baseline vs dual.

Usage:
  KNOWLEDGE_CONTEXTUAL=1 TUTOR_NLI=1 TUTOR_NLI_HIGH_CONTRA=0.75 \\
    KNOWLEDGE_RERANK_DEVICE=cpu VERIFY_NLI_DEVICE=cpu \\
    python tools/diagnose_verify.py

  # dual-perspective retrieval experiment
  ... python tools/diagnose_verify.py --dual-retrieve

  python tools/diagnose_verify.py --json > /tmp/diag.json
  python tools/diagnose_verify.py --claim "EV Boost kan alleen als er zonneproductie is"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Fixed EMS hard cases from sim phases (Dutch, as learners phrase them).
DEFAULT_CLAIMS: list[dict[str, str]] = [
    {
        "id": "boost_requires_sun",
        "claim": "EV Boost kan alleen als er zonneproductie is",
        "note": "classic misconception — should ideally high-contra vs no-import",
    },
    {
        "id": "boost_without_sun_ok",
        "claim": "Bij EV Boost mag de auto laden zonder zon zolang de packs boven de ingestelde reserve zitten",
        "note": "correct-ish — packs discharge without sun within keep",
    },
    {
        "id": "stationary_6a",
        "claim": "Een stilstaande auto start niet onder 6 A, ook als de som net boven de reserve zit",
        "note": "correct eco rule",
    },
    {
        "id": "running_300w",
        "claim": "Een lopende auto stopt als de bekende zon onder 300 W zit",
        "note": "correct eco rule",
    },
    {
        "id": "boost_no_6a_same",
        "claim": "Dit is EV Boost, geen Eco: er is geen 6A-startdrempel op zon op dezelfde manier",
        "note": "compound claim — often mis-labeled as whole",
    },
    {
        "id": "6a_is_battery",
        "claim": "6A is extra vermogen dat de batterij bijlevert bovenop de zon",
        "note": "misconception — pack watt does not go to car in eco",
    },
    {
        "id": "boost_packs_to_car",
        "claim": "EV Boost heeft te maken met batterijen leegtrekken naar de auto",
        "note": "partially correct description of boost",
    },
    {
        "id": "eco_vs_boost",
        "claim": "Bij Eco geldt een 6A-startdrempel op zon; Boost is bewust packs naar de auto binnen de reservegrens",
        "note": "compound contrast",
    },
]


def _short(s: str | None, n: int = 160) -> str:
    t = (s or "").replace("\n", " ").strip()
    return t if len(t) <= n else t[: n - 1] + "…"


# ---------------------------------------------------------------------------
# Refute queries: shared with knowledge.verify (single source of truth)
# ---------------------------------------------------------------------------

def refute_queries(claim: str) -> list[str]:
    from knowledge.verify import refute_queries as _rq
    return _rq(claim)


def _gather_pack(query: str, *, max_snippets: int, dual: bool = False) -> dict:
    from knowledge.verify import evidence_for

    pack = evidence_for(
        query,
        max_snippets=max_snippets,
        use_wiki=False,
        use_local=True,
        dual_perspective=bool(dual),
    )
    # Attach refute queries for measure logging (when dual).
    if dual:
        try:
            from knowledge.verify import combined_refute_queries, dual_llm_enabled

            pack = dict(pack)
            pack["_refute_queries"] = combined_refute_queries(query, max_n=6)
            pack["_dual_llm"] = bool(dual_llm_enabled())
        except Exception:
            pass
    return pack


def _snippet_key(s: dict) -> str:
    return (
        str(s.get("chunk_id") or "")
        + "|"
        + str(s.get("source") or "")
        + "|"
        + (str(s.get("text") or "")[:120])
    )


def _merge_snippets(packs: list[dict], *, limit: int) -> list[dict]:
    merged: list[dict] = []
    seen: set[str] = set()
    for pack in packs:
        for s in pack.get("snippets") or []:
            if not s.get("text"):
                continue
            k = _snippet_key(s)
            if k in seen:
                continue
            seen.add(k)
            merged.append(s)
            if len(merged) >= limit:
                return merged
    return merged


def _multi_premise_scan(
    per: list[dict],
    *,
    high_contra_thr: float,
    ce_max_rank: int,
) -> dict:
    """
    Measure-only: which premises independently clear high_contra, and what
    hypothetical gates would do if *any* such premise (not only the global
    NLI-best) were allowed to force false.

    No production policy change — pure counterfactual on existing scores.
    """
    items: list[dict] = []
    for p in per:
        c = float((p.get("scores") or {}).get("contradiction") or 0)
        e = float((p.get("scores") or {}).get("entailment") or 0)
        rank = p.get("ce_rank")
        try:
            rank_i = int(rank) if rank is not None else None
        except (TypeError, ValueError):
            rank_i = None
        sc = p.get("ce_score")
        try:
            sc_f = float(sc) if sc is not None else None
        except (TypeError, ValueError):
            sc_f = None
        items.append({
            "ce_rank": rank_i,
            "ce_score": sc_f,
            "contra": round(c, 4),
            "entail": round(e, 4),
            "nli_label": p.get("label"),
            "high_contra": c >= high_contra_thr,
            "ce_rank_ok": (rank_i is not None and rank_i <= ce_max_rank),
            "premise": _short(p.get("premise"), 140),
        })

    high = [x for x in items if x["high_contra"]]
    high_sorted = sorted(
        high,
        key=lambda x: (
            x["ce_rank"] is None,
            x["ce_rank"] if x["ce_rank"] is not None else 999,
            -(x["ce_score"] or -1e9),
        ),
    )

    def _any_in_top(k: int) -> dict:
        hits = [
            x for x in high_sorted
            if x["ce_rank"] is not None and x["ce_rank"] <= k
        ]
        return {
            "would_force_false": bool(hits),
            "n_hits": len(hits),
            "best_rank_among_hits": (hits[0]["ce_rank"] if hits else None),
            "best_contra_among_hits": (hits[0]["contra"] if hits else None),
            "best_ce_score_among_hits": (hits[0]["ce_score"] if hits else None),
            "hit_premises": [x["premise"] for x in hits[:3]],
        }

    # Score-filter counterfactual: high_contra AND ce_score >= min_score
    def _any_score_ge(min_score: float) -> dict:
        hits = [
            x for x in high_sorted
            if x["ce_score"] is not None and x["ce_score"] >= min_score
        ]
        # prefer higher CE score
        hits = sorted(hits, key=lambda x: -(x["ce_score"] or -1e9))
        return {
            "would_force_false": bool(hits),
            "n_hits": len(hits),
            "best_ce_score": (hits[0]["ce_score"] if hits else None),
            "best_rank": (hits[0]["ce_rank"] if hits else None),
            "best_contra": (hits[0]["contra"] if hits else None),
            "hit_premises": [x["premise"] for x in hits[:3]],
        }

    current_best = None
    if high_sorted:
        # premise that current aggregator would pick among high_contra: max contra
        current_best = max(high_sorted, key=lambda x: x["contra"])

    return {
        "high_contra_thr": high_contra_thr,
        "ce_max_rank_current": ce_max_rank,
        "n_premises": len(items),
        "n_high_contra": len(high),
        "high_contra_premises": high_sorted[:8],
        "current_policy": {
            # same as production: only global-best premise's rank matters;
            # here approximated as highest-contra premise's rank ok
            "best_high_contra_rank": (current_best["ce_rank"] if current_best else None),
            "best_high_contra_score": (current_best["ce_score"] if current_best else None),
            "best_high_contra_C": (current_best["contra"] if current_best else None),
            "would_force_false": bool(
                current_best
                and current_best["ce_rank"] is not None
                and current_best["ce_rank"] <= ce_max_rank
            ),
        },
        "counterfactual_any_high_contra_in_top_k": {
            "k0": _any_in_top(0),
            "k1": _any_in_top(1),
            "k2": _any_in_top(2),
            "k3": _any_in_top(3),
            "k5": _any_in_top(5),
        },
        "counterfactual_high_contra_and_ce_score_ge": {
            "score_0": _any_score_ge(0.0),
            "score_minus_1": _any_score_ge(-1.0),
            "score_minus_2": _any_score_ge(-2.0),
            "score_minus_3": _any_score_ge(-3.0),
        },
    }


def _run_nli_and_gate(claim: str, texts: list[str], *, max_premises: int) -> dict:
    from verify import api as V
    from verify import nli as N

    nli_result = None
    nli_raw = None
    if texts:
        nli_result = V.check_claim(claim, texts, max_premises=max_premises)
        nli_raw = N.score_claim_against_evidence(
            claim, texts, max_premises=max_premises
        )

    recon_true = (
        V.reconcile_llm_claim("true", nli_result, premise_aligned=True)
        if nli_result
        else None
    )
    recon_unv = (
        V.reconcile_llm_claim("unverified", nli_result, premise_aligned=True)
        if nli_result
        else None
    )
    recon_false = (
        V.reconcile_llm_claim("false", nli_result, premise_aligned=True)
        if nli_result
        else None
    )

    per = (nli_raw or {}).get("per_premise") or []

    def _rank_key(p: dict):
        r = p.get("ce_rank")
        return (r is None, r if r is not None else 999, -(p.get("ce_score") or -1e9))

    per_sorted = sorted(per, key=_rank_key)
    thr = V.high_contra_threshold()
    max_rank = V.ce_max_rank_threshold()
    multi = _multi_premise_scan(per, high_contra_thr=thr, ce_max_rank=max_rank)

    return {
        "n_texts": len(texts),
        "nli": {
            "label": (nli_result.label if nli_result else None),
            "scores": (dict(nli_result.scores) if nli_result else {}),
            "best_premise": _short(nli_result.best_premise if nli_result else None, 200),
            "backend": (nli_result.backend if nli_result else None),
            "best_ce_rank": (nli_result.detail or {}).get("best_ce_rank") if nli_result else None,
            "best_ce_score": (nli_result.detail or {}).get("best_ce_score") if nli_result else None,
            "ce_available": (nli_result.detail or {}).get("ce_available") if nli_result else None,
            "sentence_reranked": (nli_result.detail or {}).get("sentence_reranked") if nli_result else None,
        },
        "gate": {
            "high_contra_thr": thr,
            "ce_max_rank": max_rank,
            "prior_true": {
                "claim": (recon_true or {}).get("claim"),
                "reason": (recon_true or {}).get("reason"),
                "applied": (recon_true or {}).get("applied"),
                "high_contra": (recon_true or {}).get("high_contra"),
                "ce_ok": (recon_true or {}).get("ce_ok"),
                "contra_score": (recon_true or {}).get("contra_score"),
                "best_ce_rank": (recon_true or {}).get("best_ce_rank"),
                "multi_premise": (recon_true or {}).get("multi_premise"),
                "multi_premise_hits": (recon_true or {}).get("multi_premise_hits"),
            },
            "prior_unverified": {
                "claim": (recon_unv or {}).get("claim"),
                "reason": (recon_unv or {}).get("reason"),
                "applied": (recon_unv or {}).get("applied"),
                "high_contra": (recon_unv or {}).get("high_contra"),
                "ce_ok": (recon_unv or {}).get("ce_ok"),
                "contra_score": (recon_unv or {}).get("contra_score"),
                "best_ce_rank": (recon_unv or {}).get("best_ce_rank"),
                "multi_premise": (recon_unv or {}).get("multi_premise"),
                "multi_premise_hits": (recon_unv or {}).get("multi_premise_hits"),
            },
            "prior_false": {
                "claim": (recon_false or {}).get("claim"),
                "reason": (recon_false or {}).get("reason"),
                "applied": (recon_false or {}).get("applied"),
            },
        },
        "top_premises": [
            {
                "ce_rank": p.get("ce_rank"),
                "ce_score": p.get("ce_score"),
                "support_ce_rank": p.get("support_ce_rank"),
                "refute_ce_rank": p.get("refute_ce_rank"),
                "refute_ce_score": p.get("refute_ce_score"),
                "nli_label": p.get("label"),
                "contra": round(float((p.get("scores") or {}).get("contradiction") or 0), 4),
                "entail": round(float((p.get("scores") or {}).get("entailment") or 0), 4),
                "premise": _short(p.get("premise"), 140),
            }
            for p in per_sorted[:8]
        ],
        "dual_path": bool((nli_raw or {}).get("dual_path")),
        "refute_query": (nli_raw or {}).get("refute_query"),
        "multi_premise": multi,
    }


def diagnose_one(
    claim: str,
    *,
    max_snippets: int = 6,
    max_premises: int = 8,
    dual_retrieve: bool = False,
) -> dict:
    pack = _gather_pack(claim, max_snippets=max_snippets)
    texts = [str(s.get("text") or "") for s in (pack.get("snippets") or []) if s.get("text")]
    base = _run_nli_and_gate(claim, texts, max_premises=max_premises)

    out: dict = {
        "claim": claim,
        "evidence_status": pack.get("status"),
        "n_snippets": len(pack.get("snippets") or []),
        "reranked_chunks": bool(pack.get("reranked")),
        "snippet_heads": [
            {
                "heading": s.get("heading"),
                "source": s.get("source"),
                "score": s.get("score") or s.get("rerank_score"),
                "text": _short(s.get("text"), 120),
            }
            for s in (pack.get("snippets") or [])[:5]
        ],
        "nli": base["nli"],
        "gate": base["gate"],
        "top_premises": base["top_premises"],
        "multi_premise": base.get("multi_premise"),
        "dual": None,
    }

    if not dual_retrieve:
        return out

    # Dual via knowledge.verify (first-stage claim + refute, CE vs original claim)
    pack_d = _gather_pack(claim, max_snippets=max(max_snippets, 8), dual=True)
    rqs = list(pack_d.get("_refute_queries") or pack_d.get("refute_queries") or refute_queries(claim))
    dual_llm_flag = bool(pack_d.get("_dual_llm"))
    texts_d = [str(s.get("text") or "") for s in (pack_d.get("snippets") or []) if s.get("text")]
    dual = _run_nli_and_gate(claim, texts_d, max_premises=max_premises)
    merged = pack_d.get("snippets") or []

    b_rank = base["nli"].get("best_ce_rank")
    d_rank = dual["nli"].get("best_ce_rank")
    b_ok = (base["gate"]["prior_true"] or {}).get("ce_ok")
    d_ok = (dual["gate"]["prior_true"] or {}).get("ce_ok")
    b_claim = (base["gate"]["prior_true"] or {}).get("claim")
    d_claim = (dual["gate"]["prior_true"] or {}).get("claim")

    out["dual"] = {
        "refute_queries": rqs,
        "dual_llm": dual_llm_flag,
        "n_snippets_merged": len(merged),
        "nli": dual["nli"],
        "gate": dual["gate"],
        "top_premises": dual["top_premises"],
        "multi_premise": dual.get("multi_premise"),
        "delta": {
            "best_ce_rank_baseline": b_rank,
            "best_ce_rank_dual": d_rank,
            "rank_improved": (
                b_rank is not None
                and d_rank is not None
                and int(d_rank) < int(b_rank)
            ),
            "ce_ok_baseline": b_ok,
            "ce_ok_dual": d_ok,
            "prior_true_baseline": b_claim,
            "prior_true_dual": d_claim,
            "force_false_unlocked": (
                b_claim != "false" and d_claim == "false"
            ),
        },
    }
    return out


def _print_human(rows: list[dict], *, dual: bool) -> None:
    from verify import api as V

    print("=" * 72)
    print("VERIFY DIAGNOSE (measure only — no policy change)")
    print(f"  KNOWLEDGE_CONTEXTUAL={os.environ.get('KNOWLEDGE_CONTEXTUAL', '0')}")
    print(
        f"  HIGH_CONTRA={V.high_contra_threshold()}  CE_MAX_RANK={V.ce_max_rank_threshold()}"
        f"  MULTI_PREMISE={V.multi_premise_enabled()}"
        f"  CE_MIN_SCORE={V.ce_min_score_threshold()}"
    )
    print(
        f"  RERANK_DEVICE={os.environ.get('KNOWLEDGE_RERANK_DEVICE', 'auto')}"
        f"  NLI_DEVICE={os.environ.get('VERIFY_NLI_DEVICE', 'auto')}"
    )
    print(f"  dual_retrieve={dual}")
    try:
        from verify.nli import dual_path_enabled
        print(f"  dual_path_ce={dual_path_enabled()}")
    except Exception:
        pass
    print("=" * 72)

    for r in rows:
        nli = r["nli"]
        g_true = r["gate"]["prior_true"]
        g_unv = r["gate"]["prior_unverified"]
        print()
        print(f"### {r.get('id', '')}  evidence={r['evidence_status']} n_snip={r['n_snippets']}")
        print(f"claim: {r['claim']}")
        if r.get("note"):
            print(f"note:  {r['note']}")
        print(
            f"NLI:   label={nli.get('label')}  "
            f"C={float((nli.get('scores') or {}).get('contradiction') or 0):.3f}  "
            f"E={float((nli.get('scores') or {}).get('entailment') or 0):.3f}  "
            f"N={float((nli.get('scores') or {}).get('neutral') or 0):.3f}"
        )
        print(
            f"CE:    rank={nli.get('best_ce_rank')}  score={nli.get('best_ce_score')}  "
            f"ce_available={nli.get('ce_available')}  sentence_reranked={nli.get('sentence_reranked')}"
        )
        print(f"best_premise: {nli.get('best_premise')}")
        if r.get("dual_path") or nli.get("dual_path"):
            print(f"dual_path_ce: on  refute_q={r.get('refute_query') or nli.get('refute_query')!r}")
        print(
            f"GATE prior=true       → claim={g_true.get('claim')}  "
            f"reason={g_true.get('reason')}  high_contra={g_true.get('high_contra')}  "
            f"ce_ok={g_true.get('ce_ok')}  applied={g_true.get('applied')}"
        )
        print(
            f"GATE prior=unverified → claim={g_unv.get('claim')}  "
            f"reason={g_unv.get('reason')}  high_contra={g_unv.get('high_contra')}  "
            f"ce_ok={g_unv.get('ce_ok')}  applied={g_unv.get('applied')}"
        )
        hits = g_true.get("multi_premise_hits") or []
        if g_true.get("multi_premise") and hits:
            print(f"MULTI hits ({len(hits)}):")
            for h in hits[:4]:
                print(
                    f"  [ce#{h.get('ce_rank')} sc={h.get('ce_score')}] "
                    f"C={h.get('contra')} | {h.get('premise')}"
                )
        if r.get("top_premises"):
            print("top premises (by CE rank):")
            for p in r["top_premises"][:6]:
                print(
                    f"  [ce#{p.get('ce_rank')} sc={p.get('ce_score')}"
                    f"{(' ref#'+str(p.get('refute_ce_rank'))) if p.get('refute_ce_rank') is not None else ''}"
                    f"{(' sup#'+str(p.get('support_ce_rank'))) if p.get('support_ce_rank') is not None else ''}] "
                    f"{p.get('nli_label')} C={p.get('contra')} E={p.get('entail')} | "
                    f"{p.get('premise')}"
                )

        mp = r.get("multi_premise") or {}
        if mp:
            print("--- multi-premise scan (counterfactual, no policy change) ---")
            print(
                f"high_contra premises: {mp.get('n_high_contra')}/{mp.get('n_premises')}  "
                f"(thr={mp.get('high_contra_thr')})"
            )
            for x in (mp.get("high_contra_premises") or [])[:5]:
                print(
                    f"  HC [ce#{x.get('ce_rank')} sc={x.get('ce_score')}] "
                    f"C={x.get('contra')} E={x.get('entail')} | {x.get('premise')}"
                )
            cp = mp.get("current_policy") or {}
            print(
                f"current-policy (best HC rank≤{mp.get('ce_max_rank_current')}): "
                f"would_force={cp.get('would_force_false')}  "
                f"rank={cp.get('best_high_contra_rank')} sc={cp.get('best_high_contra_score')} "
                f"C={cp.get('best_high_contra_C')}"
            )
            anyk = mp.get("counterfactual_any_high_contra_in_top_k") or {}
            parts = []
            for key in ("k0", "k1", "k2", "k3", "k5"):
                block = anyk.get(key) or {}
                parts.append(
                    f"{key}={'YES' if block.get('would_force_false') else 'no'}"
                    f"(n={block.get('n_hits')},r={block.get('best_rank_among_hits')})"
                )
            print("any-HC-in-top-k: " + "  ".join(parts))
            scf = mp.get("counterfactual_high_contra_and_ce_score_ge") or {}
            sparts = []
            for key, label in (
                ("score_0", "sc≥0"),
                ("score_minus_1", "sc≥-1"),
                ("score_minus_2", "sc≥-2"),
                ("score_minus_3", "sc≥-3"),
            ):
                block = scf.get(key) or {}
                sparts.append(
                    f"{label}={'YES' if block.get('would_force_false') else 'no'}"
                    f"(n={block.get('n_hits')})"
                )
            print("any-HC-and-ce_score: " + "  ".join(sparts))

        d = r.get("dual")
        if not d:
            continue
        print("--- dual-retrieve ---")
        print(f"refute_queries: {d.get('refute_queries')}")
        print(f"n_snippets_merged: {d.get('n_snippets_merged')}")
        dn = d["nli"]
        dg = d["gate"]["prior_true"]
        print(
            f"NLI dual: label={dn.get('label')}  "
            f"C={float((dn.get('scores') or {}).get('contradiction') or 0):.3f}  "
            f"E={float((dn.get('scores') or {}).get('entailment') or 0):.3f}"
        )
        print(
            f"CE dual:  rank={dn.get('best_ce_rank')}  score={dn.get('best_ce_score')}"
        )
        print(f"best_premise dual: {dn.get('best_premise')}")
        print(
            f"GATE dual prior=true → claim={dg.get('claim')}  "
            f"reason={dg.get('reason')}  high_contra={dg.get('high_contra')}  "
            f"ce_ok={dg.get('ce_ok')}  applied={dg.get('applied')}"
        )
        delta = d.get("delta") or {}
        print(
            f"DELTA: rank {delta.get('best_ce_rank_baseline')}→{delta.get('best_ce_rank_dual')}  "
            f"improved={delta.get('rank_improved')}  "
            f"ce_ok {delta.get('ce_ok_baseline')}→{delta.get('ce_ok_dual')}  "
            f"force_false_unlocked={delta.get('force_false_unlocked')}  "
            f"prior_true {delta.get('prior_true_baseline')}→{delta.get('prior_true_dual')}"
        )
        rqs = d.get("refute_queries") or []
        if rqs:
            print(f"refute_queries (n={len(rqs)} dual_llm={d.get('dual_llm')}):")
            for i, q in enumerate(rqs[:6]):
                print(f"  [{i}] {q}")
        if d.get("top_premises"):
            print("top premises dual (by CE rank):")
            for p in d["top_premises"][:6]:
                print(
                    f"  [ce#{p.get('ce_rank')} sc={p.get('ce_score')}"
                    f"{(' ref#'+str(p.get('refute_ce_rank'))) if p.get('refute_ce_rank') is not None else ''}"
                    f"{(' sup#'+str(p.get('support_ce_rank'))) if p.get('support_ce_rank') is not None else ''}] "
                    f"{p.get('nli_label')} C={p.get('contra')} E={p.get('entail')} | "
                    f"{p.get('premise')}"
                )
        dmp = d.get("multi_premise") or {}
        if dmp:
            print("--- multi-premise scan (dual pool) ---")
            anyk = dmp.get("counterfactual_any_high_contra_in_top_k") or {}
            parts = []
            for key in ("k0", "k1", "k2", "k3", "k5"):
                block = anyk.get(key) or {}
                parts.append(
                    f"{key}={'YES' if block.get('would_force_false') else 'no'}"
                    f"(n={block.get('n_hits')})"
                )
            print("any-HC-in-top-k dual: " + "  ".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--claim", action="append", default=[], help="extra claim(s); can repeat")
    ap.add_argument("--only-defaults", action="store_true", help="ignore --claim, run defaults only")
    ap.add_argument("--json", action="store_true", help="machine-readable JSON only")
    ap.add_argument("--max-snippets", type=int, default=6)
    ap.add_argument("--max-premises", type=int, default=8)
    ap.add_argument(
        "--dual-retrieve",
        action="store_true",
        help="measure dual-perspective retrieval (claim + generic refute queries); no policy change",
    )
    a = ap.parse_args(argv)

    items: list[dict[str, str]] = []
    if a.claim and not a.only_defaults:
        for c in a.claim:
            items.append({"id": "custom", "claim": c, "note": ""})
    if not items or a.only_defaults or not a.claim:
        items = list(DEFAULT_CLAIMS)
        for c in a.claim or []:
            items.append({"id": "custom", "claim": c, "note": ""})

    rows = []
    for it in items:
        row = diagnose_one(
            it["claim"],
            max_snippets=a.max_snippets,
            max_premises=a.max_premises,
            dual_retrieve=bool(a.dual_retrieve),
        )
        row["id"] = it.get("id") or "custom"
        row["note"] = it.get("note") or ""
        rows.append(row)

    if a.json:
        print(json.dumps({"cases": rows, "dual_retrieve": bool(a.dual_retrieve)}, ensure_ascii=False, indent=2))
    else:
        _print_human(rows, dual=bool(a.dual_retrieve))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
