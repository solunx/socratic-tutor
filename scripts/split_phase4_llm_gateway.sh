#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree not clean. Commit or stash first."
  exit 1
fi

if [[ ! -d packages/rag_engine/knowledge ]]; then
  echo "Phase 2 not done."
  exit 1
fi

mkdir -p packages/llm_gateway

move() {
  local src="$1" dst="$2"
  if [[ -e "$src" && ! -e "$dst" ]]; then
    git mv "$src" "$dst"
    echo "moved $src -> $dst"
  else
    echo "skip $src"
  fi
}

move gateway         packages/llm_gateway/gateway
move agentkit        packages/llm_gateway/agentkit
move agents          packages/llm_gateway/agents
move auth.py         packages/llm_gateway/auth.py
move debug_events.py packages/llm_gateway/debug_events.py

# ROOT: repo/gateway/app.py was parents[1]; now packages/llm_gateway/gateway/app.py → parents[3]
python3 - <<'PY'
from pathlib import Path
p = Path("packages/llm_gateway/gateway/app.py")
text = p.read_text(encoding="utf-8")
old = "ROOT = Path(__file__).resolve().parent.parent"
new = "ROOT = Path(__file__).resolve().parents[3]  # packages/llm_gateway/gateway -> repo root"
if old in text:
    p.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched ROOT -> parents[3]")
elif "parents[3]" in text:
    print("ROOT already patched")
else:
    print("WARNING: ROOT line not found; fix gateway/app.py manually")
PY

git add packages/llm_gateway/gateway/app.py
echo "Phase 4 moves done."
