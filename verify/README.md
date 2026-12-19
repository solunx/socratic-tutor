# Verify / NLI module

Standalone **claim verification** via multilingual Natural Language Inference.
Not tutor-specific. Other agents import this instead of reimplementing grounding checks.

Part of the modular RAG pipeline:

```
knowledge/  →  retrieve (hybrid sparse+dense RRF)
verify/     →  check_claim + reconcile_llm_claim
agent       →  policy / response (tutor, or any other consumer)
```

## Public API

```python
from verify.api import check_claim, reconcile_llm_claim, backend_available

result = check_claim(
    "Bij EV Boost mag de auto laden zonder zon zolang de packs boven de reserve zitten",
    evidence=[
        "EV Boost zonder import ontlaadt de packs tot de ingestelde rest. "
        "Alles boven die keep mag naar de auto."
    ],
)
# result.label      → "entailment" | "contradiction" | "neutral"
# result.claim_hint → "true" | "false" | "unverified"
# result.scores     → {"entailment": …, "neutral": …, "contradiction": …}
# result.best_premise → snippet that drove the decision (or None)

# Option-1: high-confidence NLI contradiction wins over LLM judge
final = reconcile_llm_claim("false", result)
# final["claim"]    → "unverified" | "true" | "false"
# final["applied"]  → bool (did NLI change the LLM claim?)
# final["reason"]   → stable machine code (nli_blocks_false_reject, …)
```

`check_claim` and `reconcile_llm_claim` **never raise**. Missing model / empty input → `neutral` / `unverified`.

Evidence may be plain strings or knowledge-pack snippets (`{"text": "..."}`).

## Layout

| Path | Role |
|------|------|
| `api.py` | **Stable contract** for all consumers |
| `nli.py` | Multilingual cross-encoder backend (lazy load) |
| `__init__.py` | Re-exports |

## Default model

`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (MIT)

- Multilingual NLI (XNLI + MNLI), including **Dutch**
- ~279M parameters; CPU-capable; optional CUDA
- Override with `VERIFY_NLI_MODEL`

## Sentence-level premises (default on)

Long evidence passages often mix a true rule with a contrast sentence about another regime. Scoring the **whole paragraph** against the claim produces muddy entailment (classic FEVER / SciFact failure mode).

Default behaviour (`VERIFY_NLI_SENTENCE=1`) — FEVER-style pipeline:

1. Split each evidence passage into sentence units.
2. **Section titles as context, not sole premises** (FEVEROUS-style): pure
   headings are skipped as NLI units; when a heading is present it is
   prepended to content sentences so regime/scope stays visible.
3. **Cross-encoder sentence rank** (`VERIFY_NLI_SENTENCE_RERANK=1`, default):
   reuses `knowledge.rerank` (BAAI/bge-reranker-v2-m3) to score
   (claim, sentence) pairs and keep the top units for NLI — same model as
   chunk-level stage-2. Scope selection is the CE's job, not token heuristics.
4. Score the claim against each CE-ranked unit (best-of by pure NLI strength).
5. Close mid-strength conflicts → `neutral`; a clearly stronger side keeps its label.
6. `reconcile_llm_claim` is **conservative**: only high-confidence contradiction
   overrides / fills false; otherwise abstain (leave LLM claim).

Disable sentence split: `VERIFY_NLI_SENTENCE=0`.  
Disable sentence CE only: `VERIFY_NLI_SENTENCE_RERANK=0`.  
Optional thin-title CE penalty: `VERIFY_NLI_THIN_PENALTY=0` to turn off.  
Cascade rank-1 stop: `VERIFY_NLI_CASCADE=1`.

### Agent configuration (env)

| Variable | Default | Role |
|----------|---------|------|
| `VERIFY_NLI_MODEL` | mDeBERTa-v3-base-mnli-xnli | NLI backend |
| `VERIFY_NLI_ENTAIL_T` / `VERIFY_NLI_CONTRA_T` | 0.45 | Label thresholds |
| `VERIFY_NLI_HIGH_CONTRA` | 0.75 | Min contra to force/fill false |
| `VERIFY_NLI_CE_MAX_RANK` | 0 | Dual-signal: only CE ranks ≤ this may force/fill (0 = top-1) |
| `VERIFY_NLI_SENTENCE` | 1 | Sentence expansion |
| `VERIFY_NLI_SENTENCE_RERANK` | 1 | CE sentence rank |
| `KNOWLEDGE_RERANK` / `KNOWLEDGE_RERANK_MODEL` | 1 / bge-reranker-v2-m3 | Shared CE |

**Dual signal:** force/fill false requires NLI high-contra **and** the selected
premise’s CE rank ≤ `VERIFY_NLI_CE_MAX_RANK`. Weakly relevant sentences cannot
override the judge. No domain word lists. Other agents import `verify.api` only.

Dependencies (not required to *import* the package):

```
pip install torch transformers
```

First call downloads weights from Hugging Face (cached afterwards).

## Design principles

1. **Verify ≠ retrieve.** `knowledge.api.retrieve` finds text; this module judges a claim against text you already have.
2. **Verify ≠ tutor.** No policy, no session state, no Socratic language.
3. **Generic labels only.** entailment / contradiction / neutral — no domain word lists.
4. **Swappable backend.** Replace `nli.py` internals; keep `check_claim` signature.
5. **Option-1 hard-gate is reusable.** `reconcile_llm_claim` implements the industry pattern (NLI wins on high-confidence contradiction; blocks false rejects on paraphrase) so any agent can call it.

## Option-1 policy (`reconcile_llm_claim`)

| LLM claim   | NLI label              | Result ( | Notes |
|-------------|------------------------|-------------|-------|
| false       | entailment / neutral   | unverified  | cuts false rejects on paraphrases |
| true        | contradiction          | false       | catches false accepts |
| unverified  | contradiction          | false       | when confident |
| unverified  | entailment             | true        | only if premise_aligned |
| *           | high-conf contradiction (≥ HIGH_CONTRA) | false | may override weak premise alignment |

High-confidence threshold defaults to **0.75** (env: `VERIFY_NLI_HIGH_CONTRA` or legacy `TUTOR_NLI_HIGH_CONTRA`).

Callers that know about scope (token-overlap / same-regime) pass `premise_aligned=False` when the best premise is off-scope; the function still lets high-confidence contradictions through.

## Tutor integration

When `TUTOR_NLI` is not `0`, `core._judge_turn` may call `check_claim` + `reconcile_llm_claim` after the LLM judge. Detail is stored on `act["judge"]["nli"]` for logs.

Other agents never need `core`; they call `check_claim` / `reconcile_llm_claim` directly.

## Future HTTP (optional)

Same shape as the web gateway: a thin FastAPI route can wrap `check_claim` later without changing this package.

```text
POST /v1/verify
{ "claim": "...", "evidence": ["...", "..."] }
→ ClaimResult JSON
```

## Env

| Variable | Effect |
|----------|--------|
| `VERIFY_NLI_MODEL` | HF model id |
| `VERIFY_NLI_ENTAIL_T` | Min P(entailment) to accept (default 0.45) |
| `VERIFY_NLI_CONTRA_T` | Min P(contradiction) to reject (default 0.45) |
| `VERIFY_NLI_HIGH_CONTRA` | High-conf contradiction override (default 0.75) |
| `VERIFY_NLI_CASCADE` | Waterfall stop on first decisive premise (default on) |
| `TUTOR_NLI=0` | Disable NLI post-check inside the tutor loop |
| `TUTOR_NLI_HIGH_CONTRA` | Legacy alias for `VERIFY_NLI_HIGH_CONTRA` |
