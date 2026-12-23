# Capability modules

How pieces of this monorepo stay separable so **other agents** can reuse infrastructure without taking on tutor pedagogy.

Long-term these map to three GitHub repos (`rag-engine`, `llm-gateway`, `tutor`). Today they live under `packages/`.

```text
+----------+       +----------------+       +---------------+
|  llm_gateway/web |-->|  llm-gateway   |------>|  tutor-app    |
|  (UI)    |       |  gateway/auth  |       |  core/policy  |
+----------+       |  agentkit      |       |  adapters/sim |
                   +-------+--------+       +-------+-------+
                           |                        |
                           v                        v
                   +--------------------------------------+
                   |  rag-engine                          |
                   |  knowledge.api + verify.api          |
                   |  llm_client                          |
                   +--------------------------------------+
```

## Packages

| Path | Future repo | Role |
|------|-------------|------|
| `packages/rag_engine` | `rag-engine` | Ingest, chunk, sparse/dense/hybrid retrieve, NLI verify, evidence bag, `llm_client` |
| `packages/llm_gateway` | `llm-gateway` | FastAPI, auth, `agentkit` registry, `agents` protocol |
| `packages/tutor_app` | `tutor` | Socratic loop, policy, `tutor_adapters`, sim, prompts |

**Dependency direction:** tutor-app and llm-gateway may depend on rag-engine. rag-engine must not import tutor or gateway.

## Rules

1. **Retrieval** (`knowledge.api`) has no Socratic policy, no learner state, no judge.
2. **Verify** (`verify.api`) has no retrieval and no pedagogy — only claim vs evidence (NLI + bag).
3. **Gateway** has no domain lessons; it routes users and registers agents.
4. **Tutor loop** may call retrieval and verify; rag-engine must not import `core` / `policy` / `tutor`.
5. New agents: `from knowledge.api import retrieve` and/or `from verify.api import check_claim`.

Boundary guard: `tests/test_package_split.py` (`test_rag_engine_has_no_tutor_imports`).

## Public surfaces (rag-engine)

```python
from knowledge.api import retrieve, rebuild_indexes, index_stats, retrieve_local
from verify.api import check_claim, reconcile_llm_claim
from llm_client import chat, chat_json
```

### Knowledge retrieval

- **Sparse store:** `knowledge/sparse_store.py` — SQLite FTS5 + BM25 (`KNOWLEDGE_SPARSE_STORE`, rebuild via `packages/rag_engine/tools/knowledge_reindex.py`).
- **Dense:** `knowledge/dense.py` — embedding index with device/VRAM guards.
- **Hybrid:** RRF fusion in `knowledge/hybrid.py`.
- **Parent-child chunks:** `knowledge/chunking` when `KNOWLEDGE_PARENT_CHILD=1` (default). Rank on child; optional parent expand for LLM context.
- **Contextual enrichment:** optional prefixes (`KNOWLEDGE_CONTEXTUAL`).
- **No domain hardcoding** / no structural tutor-phrase rank bonuses in shared ranking.

### Verify (NLI)

```python
from verify.api import check_claim
r = check_claim(learner_claim, evidence_snippets)
# r.label: entailment | contradiction | neutral
```

- Default model: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (multilingual).
- Optional: evidence bag (`VERIFY_NLI_EVIDENCE_BAG=llm`), neutral fallback LLM.
- Optional deps: `torch`, `transformers`. Without them the API still imports and can return neutral.
- Tutor post-check env: `TUTOR_NLI=0` to disable in the tutor path.

## Tutor-only adapters (tutor-app)

Live under `packages/tutor_app/tutor_adapters/` — **not** in rag-engine:

| Module | Role |
|--------|------|
| `turn_evidence` | Session → query, inject evidence, sources footer |
| `focus` | Learner-named focus label on the session |
| `analyze` | Optional merged classify+judge (`TUTOR_MERGED_ANALYZE`) |
| `moves` | One pedagogical move per turn (`TUTOR_SINGLE_MOVE`) |

Compatibility stubs `knowledge.turn_evidence` / `knowledge.focus` in rag-engine only raise `ImportError` pointing here.

## Gateway / agents (llm-gateway)

| Module | Role |
|--------|------|
| `gateway.app` | FastAPI entry |
| `agentkit` | Registry; tutor registers at startup |
| `agents.protocol` | `AgentProtocol`, `KnowledgeClient`, `VerifyClient` |
| `auth` | Multi-user sessions |

## Tutor pedagogy (tutor-app)

| Module | Role |
|--------|------|
| `core` | Turn loop, gates, NLI postcheck wiring |
| `policy` | Next activity / orchestrator |
| `tutor` | State, prompts, FSRS-like fields |
| `sim/` | Personas, scenarios, rubric |
| `evals/run_evals.py` | Policy/LLM case harness (tutor-specific) |

Gold claim evals for the **shared** verify path live under `packages/rag_engine/evals/` (`tools/eval_gold_claims.py`).

## Install (monorepo)

```bash
pip install -e packages/rag_engine
pip install -e packages/llm_gateway
pip install -e packages/tutor_app
```

See also `docs/ARCHITECTURE.md` and `packages/*/README.md`.
