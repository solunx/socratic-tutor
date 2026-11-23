# Capability modules

How pieces of this repo are meant to stay separable so **other agents** can reuse infrastructure without taking on tutor pedagogy.

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  web/       │────▶│  gateway/    │────▶│  tutor loop │
│  (UI)       │     │  (auth, API) │     │  core/policy│
└─────────────┘     └──────┬───────┘     └──────┬──────┘
                           │                    │
                           │         ┌──────────┼──────────┐
                           │         ▼                     ▼
                           │   ┌───────────┐        ┌──────────┐
                           │   │ knowledge/│        │ verify/  │
                           │   │ retrieve  │        │ NLI claim│
                           └───┤ backends  │        │ check    │
                               └───────────┘        └──────────┘
                                     ▲                    ▲
                         future agents│                    │
```

## Rules

1. **Retrieval** (`knowledge.api`) has no Socratic policy, no learner state, no judge.
2. **Verify** (`verify.api`) has no retrieval and no pedagogy — only claim ↔ evidence NLI.
3. **Gateway** has no domain lessons; it routes users and serves files.
4. **Tutor loop** may call retrieval and verify; those packages must not import `core`/`policy`.
5. New agents: `from knowledge.api import retrieve` and/or `from verify.api import check_claim`.

## Tutor-only adapters

- `knowledge.turn_evidence` — builds a query from open threads / focus.
- `knowledge.focus` — stores a learner-named focus label on the session.

These may import tutor helpers; backends, `api.retrieve`, and `verify.api` must not.

## Verify (NLI)

```python
from verify.api import check_claim
r = check_claim(learner_claim, evidence_snippets)
# r.label: entailment | contradiction | neutral
```

Default model: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (multilingual, Dutch-capable).
Optional deps: `torch`, `transformers`. Without them the API still imports and returns neutral.
Tutor post-check: `TUTOR_NLI=0` to disable.
