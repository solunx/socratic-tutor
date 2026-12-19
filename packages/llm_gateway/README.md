# llm-gateway

Central HTTP API, auth, and agent registry. Agents register here; apps talk to one door.

## Install

```bash
pip install -e packages/rag_engine
pip install -e packages/llm_gateway
```

## Surfaces

- `GET /api/agents`
- Knowledge retrieve + verify claim routes (shared)
- Tutor (and future agents) via `agentkit` registry

Does **not** own pedagogy or document ranking logic.
