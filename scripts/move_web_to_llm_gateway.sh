#!/usr/bin/env bash
# Move repo-root web/ into packages/llm_gateway/web and patch WEB_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -d web ]]; then
  echo "No web/ at repo root — already moved?"
  exit 0
fi
if [[ -d packages/llm_gateway/web ]]; then
  echo "packages/llm_gateway/web already exists"
  exit 1
fi

git mv web packages/llm_gateway/web
echo "moved web/ -> packages/llm_gateway/web/"

python3 - <<'PY'
from pathlib import Path
p = Path("packages/llm_gateway/gateway/app.py")
t = p.read_text(encoding="utf-8")
old = 'WEB_DIR = ROOT / "web"'
new = 'WEB_DIR = Path(__file__).resolve().parents[1] / "web"  # packages/llm_gateway/web'
if old not in t:
    if "packages/llm_gateway/web" in t or "parents[1] / \"web\"" in t:
        print("WEB_DIR already patched")
    else:
        raise SystemExit("WEB_DIR line not found — abort")
else:
    p.write_text(t.replace(old, new, 1), encoding="utf-8")
    print("patched WEB_DIR")
PY

echo "smoke import"
python -c "from gateway.app import app, WEB_DIR; print('WEB_DIR', WEB_DIR); print('exists', WEB_DIR.is_dir()); print('index', (WEB_DIR / 'index.html').is_file())"

echo "done — git add / commit next"
