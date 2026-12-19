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


## Knowledge retrieval (2026-12-15)

- **Sparse store:** `knowledge/sparse_store.py` — SQLite FTS5 + BM25 (`KNOWLEDGE_SPARSE_STORE`, rebuild via `tools/knowledge_reindex.py`).
- **Dense:** `knowledge/dense.py` — embedding index with device/VRAM guards.
- **Hybrid:** RRF fusion in `knowledge/hybrid.py`.
- **Parent-child chunks (Neon #9):** `knowledge/chunking.split_into_chunks` emits children with `parent_id` / `parent_text` when `KNOWLEDGE_PARENT_CHILD=1` (default). Rank on child; optional `KNOWLEDGE_PARENT_EXPAND=1` substitutes parent section text at read time for LLM context (summaries / verify bag). Agent-agnostic — no tutor imports.
- **Contextual enrichment:** optional Anthropic-style prefixes (`KNOWLEDGE_CONTEXTUAL`).


## Package split (Neon #12, 2026-12-16)

| Package | Role |
|---------|------|
| `knowledge/` | Ingest, chunk, sparse FTS, dense, hybrid RRF, rerank — **any agent** via `knowledge.api` |
| `verify/` | Decompose + NLI + evidence-bag — **any agent** via `verify.api` |
| `tutor_adapters/` | Focus + turn-evidence inject (Socratic session only) |
| `agents/` | `AgentProtocol`, `KnowledgeClient`, `VerifyClient` for multi-agent hosts |

Do not put session/thread/gap logic back into `knowledge/`.

## Tutor pedagogy (Neon #10)

- `tutor_adapters/analyze.py` — optional merged classify+judge (`TUTOR_MERGED_ANALYZE`)
- `tutor_adapters/moves.py` — one pedagogical move per turn (`TUTOR_SINGLE_MOVE`)
