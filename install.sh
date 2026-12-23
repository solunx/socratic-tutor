#!/usr/bin/env bash
# Monorepo bootstrap: venv + editable packages.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"

if [[ ! -d "$VENV" ]]; then
  echo "Creating $VENV"
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

python -m pip install -U pip setuptools wheel

echo "Installing packages (editable)..."
pip install -e packages/rag_engine
pip install -e packages/llm_gateway
pip install -e packages/tutor_app

# Optional extras (comment out if not needed)
if [[ "${INSTALL_EXTRAS:-1}" == "1" ]]; then
  echo "Installing rag-engine extras (nli,rerank) — set INSTALL_EXTRAS=0 to skip"
  pip install -e "packages/rag_engine[nli,rerank]" || echo "extras optional — skipped/failed"
fi

echo ""
echo "Smoke:"
python -c "from knowledge.api import retrieve; from gateway.app import app; import core; print('OK', app.title)"
echo ""
echo "Run gateway:"
echo "  source $VENV/bin/activate"
echo "  uvicorn gateway.app:app --host 127.0.0.1 --port 8790"
