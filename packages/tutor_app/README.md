# tutor-app

**Socratic tutor agent**: learner state, policy, moves, sim.

**Future:** dedicated `tutor` repo; depends on `rag-engine` (+ optional gateway).

## Install

```bash
pip install -e packages/rag_engine
pip install -e packages/llm_gateway
pip install -e packages/tutor_app
```

Use **editable** installs so prompts/catalogs resolve next to `tutor.py`.

## Contents

`core.py`, `policy.py`, `tutor.py`, `llm.py`, `tutor_adapters/`, `sim/`, `system_prompt.md`, catalogs, `tools/sim_run.py`

Shared non-stream Ollama client: **rag-engine** `llm_client`.

## Runtime (repo root, not in package)

- `data/users/` — gitignored
- `metrics/` — gitignored

## Tests

```bash
pytest tests/test_confront_discipline.py tests/test_pedagogical_moves.py \
       tests/test_contracts_v6.py -q
```
