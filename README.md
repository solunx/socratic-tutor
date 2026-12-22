# Socratic Tutor (monorepo)

Local-first **learning coach** plus a **shared RAG + verify layer** and an **HTTP agent gateway**.

This repository is a **monorepo** while the stack stabilises. The long-term plan is **three separate GitHub repositories** so others can reuse retrieval/verify or the gateway without the tutor.

| Package (today) | Future repo | Role |
|-----------------|-------------|------|
| [[`packages/rag_engine`](packages/rag_engine/) | `rag-engine` | Document retrieval + claim verification (NLI, evidence bag) |
| [[`packages/llm_gateway`](packages/llm_gateway/) | `llm-gateway` | HTTP front door, auth, agent registry |
| [[`packages/tutor_app`](packages/tutor_app/) | `tutor` / `socratic-tutor` | Socratic pedagogy, learner state, sim |

**Dependency direction (never reverse):**

```text
tutor_app  ->  rag_engine
llm_gateway  ->  rag_engine
tutor_app  ->  llm_gateway   (HTTP / registration only)
rag_engine  ->  (nothing in this repo)
```

## Quick start (developers)

```bash
cd /path/to/socratic-tutor
python -m venv .venv
source .venv/bin/activate
pip install -e packages/rag_engine
pip install -e packages/llm_gateway
pip install -e packages/tutor_app
pip install -e "packages/rag_engine[nli,rerank]"
uvicorn gateway.app:app --host 127.0.0.1 --port 8790
```

Do **not** expose Ollama on the public internet.

### Standalone rag-engine only

```bash
pip install -e packages/rag_engine
python -c "from knowledge.api import retrieve; from verify.api import check_claim; print('ok')"
```

See [packages/rag_engine/README.md](packages/rag_engine/README.md).

## Layout

```text
packages/
  rag_engine/     # knowledge + verify + llm_client
  llm_gateway/    # gateway + agentkit + auth
  tutor_app/      # core, policy, sim, prompts
docs/             # system-wide docs
deploy/           # host/systemd for gateway
tests/            # shared pytest (boundaries enforced)
data/             # local user state (gitignored)
web/              # UI (gateway; may move under llm_gateway later)
```

## Documentation

| Doc | Contents |
|-----|----------|
| [packages/rag_engine/README.md](packages/rag_engine/README.md) | RAG + verify API |
| [packages/llm_gateway/README.md](packages/llm_gateway/README.md) | HTTP + agents |
| [packages/tutor_app/README.md](packages/tutor_app/README.md) | Pedagogy agent |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design |
| [docs/USAGE.md](docs/USAGE.md) | Usage |
| [docs/PUBLIC_ACCESS.md](docs/PUBLIC_ACCESS.md) | Remote access |

## Tests (smoke)

```bash
pytest tests/test_package_split.py tests/test_agent_registry.py \
       tests/test_sparse_store.py tests/test_evidence_bag.py \
       tests/test_confront_discipline.py -q
```

## Privacy

Learner state under `data/` stays on your machine.
