# rag-engine

Shared **retrieval** (`knowledge`) and **claim verification** (`verify`) for any agent.

## Install

```bash
# from monorepo root
pip install -e packages/rag_engine

# with NLI + rerank weights
pip install -e "packages/rag_engine[nli,rerank]"
```

## Public API

```python
from knowledge.api import retrieve, rebuild_indexes, index_stats
from verify.api import check_claim, reconcile_llm_claim
from llm_client import chat, chat_json  # non-streaming Ollama
```

## Env (common)

| Variable | Role |
|----------|------|
| `TUTOR_KNOWLEDGE_DIR` | Docs root (markdown/PDF) |
| `KNOWLEDGE_SPARSE_STORE` | `1` = FTS5 hybrid path |
| `KNOWLEDGE_SPARSE_AUTO` | `1` = ensure_index on search |
| `TUTOR_NLI` / `VERIFY_NLI_DEVICE` | NLI on/off and device |
| `VERIFY_NLI_EVIDENCE_BAG` | `llm` recommended for production |
| `OLLAMA_HOST` / `TUTOR_MODEL` | Used by bag / contextual / fallback |

## Rules

- **No** imports of tutor `core`, `policy`, or gateway.
- Tutor-only adapters (`knowledge.focus`, `knowledge.turn_evidence`) may stay here for now; treat as optional for non-tutor agents.
