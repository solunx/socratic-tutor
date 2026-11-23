# Verify / NLI module

Standalone **claim verification** via multilingual Natural Language Inference.
Not tutor-specific. Other agents import this instead of reimplementing grounding checks.

## Public API

```python
from verify.api import check_claim, backend_available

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
```

`check_claim` **never raises**. Missing model / empty input → `neutral` / `unverified`.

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

## Tutor integration

When `TUTOR_NLI` is not `0`, `core._judge_turn` may call `check_claim` after the LLM judge and:

- LLM `claim=false` but NLI `entailment`/`neutral` → downgrade to `unverified` (cuts false rejects on paraphrases)
- LLM `claim=true` but NLI `contradiction` → force `false` when NLI is confident
- NLI detail is stored on `act["judge"]["nli"]` for logs

Other agents never need `core`; they call `check_claim` directly.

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
| `TUTOR_NLI=0` | Disable NLI post-check inside the tutor loop |
