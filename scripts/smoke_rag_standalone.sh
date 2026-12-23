#!/usr/bin/env bash
# Smoke: rag-engine only (no tutor / gateway imports required).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

echo "== editable rag-engine =="
pip install -e packages/rag_engine -q

echo "== public imports =="
python -c "from knowledge.api import retrieve, rebuild_indexes, index_stats; from verify.api import check_claim; from llm_client import chat; s = index_stats(); print('index_stats keys', sorted(s.keys())); r = retrieve('test query', top_k=2); print('retrieve status', r.get('status'), 'n', len(r.get('snippets') or [])); print('SMOKE_RAG_OK')"

echo "== boundary unit test =="
pytest tests/test_package_split.py::test_rag_engine_has_no_tutor_imports -q
echo "done"
