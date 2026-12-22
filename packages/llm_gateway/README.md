# llm-gateway

HTTP **front door**, **auth**, and **agent registry**.

**Future:** own GitHub repo `llm-gateway`, depends on `rag-engine` only (not tutor internals).

## Install

```bash
pip install -e packages/rag_engine
pip install -e packages/llm_gateway
pip install -e packages/tutor_app
uvicorn gateway.app:app --host 127.0.0.1 --port 8790
```

## Surfaces

- `GET /api/agents`
- `POST /api/v1/knowledge/retrieve`
- `POST /api/v1/verify/claim`
- Tutor turns via `agentkit` registry

## Layout

`gateway/`, `agentkit/`, `agents/`, `auth.py`, `debug_events.py`

## Tests

```bash
pytest tests/test_agent_registry.py tests/test_package_split.py -q
```
