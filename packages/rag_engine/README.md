# rag-engine

Shared **document retrieval** (`knowledge`) and **claim verification** (`verify`) for any agent.

**Future:** own GitHub repo `rag-engine` (no tutor/gateway required).

## Install

```bash
pip install -e packages/rag_engine
pip install -e "packages/rag_engine[nli,rerank]"
pip install -e "packages/rag_engine[pdf]"
```

```bash
python -c "
from knowledge.api import retrieve, rebuild_indexes, index_stats
from verify.api import check_claim, reconcile_llm_claim
from llm_client import chat
print('rag-engine ok')
"
```

## Public API

```python
from knowledge.api import retrieve, rebuild_indexes, index_stats, retrieve_local
from verify.api import check_claim, reconcile_llm_claim
from llm_client import chat, chat_json
```

`retrieve(..., top_k=N)` aliases `max_snippets`.

## Environment

| Variable | Role |
|----------|------|
| `TUTOR_KNOWLEDGE_DIR` | Docs root |
| `KNOWLEDGE_SPARSE_STORE` / `KNOWLEDGE_SPARSE_AUTO` | FTS hybrid |
| `TUTOR_NLI` / `VERIFY_NLI_DEVICE` | NLI |
| `VERIFY_NLI_EVIDENCE_BAG` | `llm` in production |
| `OLLAMA_HOST` / `TUTOR_MODEL` | bag / fallback |

## Rules

- No imports of `core`, `policy`, `tutor`, or `gateway`.
- Prefer `knowledge.api` / `verify.api` only.

## Tests

```bash
pytest tests/test_package_split.py tests/test_sparse_store.py \
       tests/test_hybrid_retrieval.py tests/test_evidence_bag.py \
       tests/test_verify_nli.py -q
```
