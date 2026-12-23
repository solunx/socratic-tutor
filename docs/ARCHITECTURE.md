# Architecture

High-level shape of the system. This repository is a **monorepo** with three installable packages. Long-term they become separate GitHub repositories.

| Package (path) | Future repo | Responsibility |
|----------------|-------------|----------------|
| `packages/rag_engine` | `rag-engine` | Document retrieval + claim verification |
| `packages/llm_gateway` | `llm-gateway` | HTTP front door, auth, agent registry |
| `packages/tutor_app` | `tutor` / `socratic-tutor` | Socratic pedagogy, learner state, sim |

**Dependency direction (never reverse):**

```text
tutor_app   -->  rag_engine
llm_gateway -->  rag_engine
tutor_app   -->  llm_gateway   (HTTP / registration only)
rag_engine  -->  (nothing else in this monorepo)
```

## Layers

| Layer | Owns |
|-------|------|
| **rag-engine** | Indexing, hybrid retrieve, NLI verify, evidence bag, shared `llm_client` |
| **llm-gateway** | Auth, multi-user isolation, FastAPI routes, agent registry (`agentkit`) |
| **tutor-app** | Policy, open gaps, FSRS-like scheduling, Socratic moves, sim, prompts |
| **LLM (Ollama)** | Wording of questions/feedback within policy; JSON assessment fields |

The model **formulates**; Python **enforces** boundaries (one open pedagogical gap, no silent topic hijack, claims grounded when evidence exists).

## Package diagram

```text
+----------+       +----------------+       +---------------+
|  llm_gateway/web |-->|  llm-gateway   |------>|  tutor-app    |
|  (UI)    |       |  gateway/auth  |       |  core/policy  |
+----------+       |  agentkit      |       |  adapters     |
                   +-------+--------+       +-------+-------+
                           |                        |
                           v                        v
                   +--------------------------------------+
                   |  rag-engine                          |
                   |  knowledge.api (retrieve)            |
                   |  verify.api (check_claim, reconcile) |
                   |  llm_client (non-stream Ollama)      |
                   +--------------------------------------+
```

## Public APIs (shared)

```python
from knowledge.api import retrieve, rebuild_indexes, index_stats
from verify.api import check_claim, reconcile_llm_claim
from llm_client import chat, chat_json
```

- **`retrieve(query, top_k=...)`** — evidence pack (`status`, `snippets`, ...).
- **`check_claim` / `reconcile_llm_claim`** — production claim path (NLI + optional evidence bag).
- Tutor session glue is **not** part of rag-engine: use `tutor_adapters.turn_evidence` and `tutor_adapters.focus`.

## Session flow (tutor)

1. Learner message (web or CLI) via gateway.
2. Optional classify / judge (support quote + NLI postcheck).
3. Policy suggests activity (probe type, scaffold, reframe, ...).
4. Evidence pack via `tutor_adapters` -> `knowledge.api.retrieve`.
5. Main model turn with system prompt + policy + evidence discipline tail.
6. Pre-send gates (repeat / leak / repair) where configured.
7. Persist assessment, open threads, optional `sources` footer.

## Gap card and learner signals

An open thread may carry a **gap card**: learning *plan*, not a certificate of truth.

- Status values include `model_only`, `source_backed`, `disputed`, `human_checked`.
- Only Python (or verifier), not the LLM, promotes status to source-backed.
- Learner signals (`correct`, `partial`, `stuck`, `challenges_tutor`, ...) steer the next policy turn.

Pedagogy can advance while a gap remains `model_only`.

## Evidence / retrieval

| Surface | Package | Who uses it |
|---------|---------|-------------|
| `knowledge.api.retrieve` | rag-engine | Any agent |
| `knowledge.api.retrieve_local` | rag-engine | Offline / local-only |
| `verify.api.check_claim` | rag-engine | Any agent |
| `tutor_adapters.turn_evidence` | tutor-app | Tutor only |
| `tutor_adapters.focus` | tutor-app | Tutor only |

- **Local:** docs under `TUTOR_KNOWLEDGE_DIR` (or package knowledge docs); sparse FTS5 + dense + RRF hybrid.
- **Wikipedia:** optional; failures do not break the turn.
- **No domain hardcoding** in rag-engine ranking (no tutor-phrase structural bonuses).

## Rules

1. **rag-engine** has no Socratic policy, no learner state, no gateway imports.
2. **verify** has no pedagogy — only claim vs evidence.
3. **llm-gateway** has no domain lessons; it routes users and registers agents.
4. **tutor-app** may call retrieve/verify; rag-engine must not import `core` / `policy` / `tutor`.
5. New agents: install `rag-engine` (+ optional `llm-gateway`); register via `agentkit`.

Boundary tests: `tests/test_package_split.py` (includes `test_rag_engine_has_no_tutor_imports`).

## Multi-user

- Gateway auth; state under `data/users/<id>/` (gitignored).
- Never expose Ollama publicly; only the gateway (HTTPS/VPN) should be reachable by learners.

## Install (monorepo)

```bash
pip install -e packages/rag_engine
pip install -e packages/llm_gateway
pip install -e packages/tutor_app
uvicorn gateway.app:app --host 127.0.0.1 --port 8790
```

See package READMEs under `packages/*/README.md` and root `README.md`.

## Future split

When stable:

1. Publish **rag-engine** as its own repo (first — highest reuse).
2. Publish **llm-gateway** depending on rag-engine.
3. Keep **tutor** as the pedagogy app depending on both.

Until then this monorepo remains the single source of truth.
