# Packages (monorepo)

| Package | Path | Role |
|---------|------|------|
| **rag-engine** | `packages/rag_engine/` | Shared retrieval + verify + `llm_client` |
| **llm-gateway** | `packages/llm_gateway/` | HTTP, auth, agent registry (phase 4) |
| **tutor-app** | `packages/tutor_app/` | Socratic agent only (phase 3) |

## Install (dev)

```bash
pip install -e packages/rag_engine
# later:
# pip install -e packages/llm_gateway
# pip install -e packages/tutor_app
```

Phase 2 moves `knowledge/`, `verify/`, and `llm_client.py` under `rag_engine/`.
Until phase 3–4, `core.py`, `gateway/`, etc. stay at the repo root.
