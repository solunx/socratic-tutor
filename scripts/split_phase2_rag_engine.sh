#!/usr/bin/env bash
# Phase 2 only: knowledge + verify + llm_client → packages/rag_engine
# Run from monorepo root on gpu01 with a clean working tree.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree not clean. Commit or stash first."
  exit 1
fi

mkdir -p packages/rag_engine packages/llm_gateway packages/tutor_app packages/rag_engine/tools

move() {
  local src="$1" dst="$2"
  if [[ -e "$src" && ! -e "$dst" ]]; then
    git mv "$src" "$dst"
    echo "moved $src -> $dst"
  else
    echo "skip $src (missing or already at $dst)"
  fi
}

move knowledge              packages/rag_engine/knowledge
move verify                 packages/rag_engine/verify
move llm_client.py          packages/rag_engine/llm_client.py
move evals                  packages/rag_engine/evals

for t in eval_gold_claims.py knowledge_reindex.py diagnose_verify.py \
         dump_contextual_sample.py dump_pdf_extract.py; do
  move "tools/$t" "packages/rag_engine/tools/$t"
done

# Keep requirements next to package for discoverability (copy, not move — root may still reference)
for r in requirements-knowledge.txt requirements-verify.txt requirements-pdf.txt; do
  if [[ -f "$r" && ! -f "packages/rag_engine/$r" ]]; then
    cp "$r" "packages/rag_engine/$r"
    git add "packages/rag_engine/$r"
  fi
done

echo
echo "=== Next steps ==="
echo "1. Confirm packages/rag_engine/pyproject.toml exists (add from repo if missing)."
echo "2. pip install -e packages/rag_engine"
echo "3. Smoke:"
echo "   python -c \"from knowledge.api import retrieve; from verify.api import check_claim; from llm_client import chat; print('rag-engine ok')\""
echo "4. pytest tests/test_sparse_store.py tests/test_evidence_bag.py tests/test_hybrid_retrieval.py tests/test_package_split.py -q"
echo "5. git add -A && git status"
echo "6. git commit -m 'refactor: move knowledge+verify+llm_client into packages/rag_engine'"
echo
echo "Note: drop bare PYTHONPATH=. for knowledge/verify; use editable install instead."
echo "Tutor/gateway still at repo root until phase 3–4."
