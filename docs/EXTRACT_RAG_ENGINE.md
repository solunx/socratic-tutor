# Checklist: extract `rag-engine` to its own GitHub repo

Goal: publish **only** shared retrieval + verify so other agents can depend on it.
This monorepo stays the consumer until the extract is proven.

**Do not run the extract until every box below is green.**

## What moves

| Include in new repo | Leave in monorepo / tutor |
|---------------------|---------------------------|
| `packages/rag_engine/**` (knowledge, verify, llm_client) | `packages/tutor_app/**` |
| `packages/rag_engine/tools/` (reindex, gold eval, diagnose) | `packages/llm_gateway/**` |
| `packages/rag_engine/evals/gold_claims_*.jsonl` | tutor `evals/run_evals.py` |
| Package README + this checklist (copy) | `data/`, `deploy/`, web UI |
| Tests that only touch rag (see below) | Pedagogy / contracts_v6 / sim |

## Hard rules (already enforced here)

- [x] No `import core|policy|tutor|gateway|agentkit` inside `packages/rag_engine` (except ImportError stubs).
- [x] Public API: `knowledge.api`, `verify.api`, `llm_client`.
- [x] `tests/test_package_split.py::test_rag_engine_has_no_tutor_imports` passes.
- [x] `scripts/smoke_rag_standalone.sh` prints `SMOKE_RAG_OK`.

## Pre-extract checklist

### 1. Version and metadata

- [ ] `packages/rag_engine/pyproject.toml` has clear `name = "rag-engine"`, `version` (e.g. `0.1.0`).
- [ ] README documents install, env vars, public API (done in monorepo).
- [ ] LICENSE chosen for the new repo (match monorepo or explicit).

### 2. Tests to run **only** against the package tree

From monorepo root (today):

```bash
bash scripts/smoke_rag_standalone.sh
pytest tests/test_package_split.py \
  tests/test_sparse_store.py tests/test_hybrid_retrieval.py \
  tests/test_evidence_bag.py tests/test_verify_nli.py -q
```

- [ ] All green before any `git filter-repo` / copy.

### 3. Consumer pin strategy (monorepo after extract)

Pick one:

- **A.** Path dep during transition: `pip install -e ../rag-engine`
- **B.** Git dep: `rag-engine @ git+https://github.com/solunx/rag-engine.git@v0.1.0`
- **C.** PyPI later (optional)

- [ ] Document chosen strategy in monorepo README.

### 4. Extract method (when you execute later)

Preferred **safe** path (no history surgery first time):

1. Create empty GitHub repo `rag-engine`.
2. Copy `packages/rag_engine/` contents into that repo root (or keep `src/` layout — decide once).
3. Tag `v0.1.0`.
4. In monorepo: depend on that tag; run full tutor+gateway tests.
5. Only then delete `packages/rag_engine` from monorepo (or keep as git submodule — usually worse).

Optional advanced: `git filter-repo --path packages/rag_engine` to preserve history.

### 5. Post-extract smoke (new repo clone)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install -e ".[nli,rerank]"   # if needed
python -c "from knowledge.api import retrieve; from verify.api import check_claim; print('ok')"
```

- [ ] Passes on a machine **without** tutor_app installed.

### 6. Monorepo still green

```bash
INSTALL_EXTRAS=0 bash install.sh   # or pip install -e packages/* after path change
pytest tests/test_package_split.py tests/test_agent_registry.py \
  tests/test_contracts_v6.py -q
```

- [ ] Passes with external rag-engine.

## Explicit non-goals for first extract

- Do not move `tutor_adapters`, sim, or gateway.
- Do not publish to PyPI until a second consumer exists.
- Do not change NLI/bag policy in the same PR as the extract.

## Status in this monorepo (2026-12)

| Item | Status |
|------|--------|
| Package boundary | Ready |
| Standalone smoke | Ready |
| Docs (ARCHITECTURE/MODULES/README) | Ready |
| Separate GitHub repo | **Not started** (this checklist only) |

When you are ready to execute: create the empty repo, then ask for a step-by-step **copy + pin** procedure (still no filter-repo unless you want history).
