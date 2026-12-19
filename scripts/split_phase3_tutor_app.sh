#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree not clean. Commit or stash first."
  exit 1
fi

if [[ ! -d packages/llm_gateway/gateway ]]; then
  echo "Phase 4 not done."
  exit 1
fi

mkdir -p packages/tutor_app/tools

move() {
  local src="$1" dst="$2"
  if [[ -e "$src" && ! -e "$dst" ]]; then
    git mv "$src" "$dst"
    echo "moved $src -> $dst"
  else
    echo "skip $src"
  fi
}

move core.py              packages/tutor_app/core.py
move policy.py            packages/tutor_app/policy.py
move tutor.py             packages/tutor_app/tutor.py
move llm.py               packages/tutor_app/llm.py
move guards.py            packages/tutor_app/guards.py
move metrics_lib.py       packages/tutor_app/metrics_lib.py
move intent_phrases.py    packages/tutor_app/intent_phrases.py
move tutor_adapters       packages/tutor_app/tutor_adapters
move sim                  packages/tutor_app/sim
move system_prompt.md           packages/tutor_app/system_prompt.md
move misconception_catalog.json packages/tutor_app/misconception_catalog.json
move taxonomy_defaults.json     packages/tutor_app/taxonomy_defaults.json
move tools/sim_run.py     packages/tutor_app/tools/sim_run.py
if [[ -f tools/progress.py ]]; then
  move tools/progress.py  packages/tutor_app/tools/progress.py
fi

python3 - <<'PY'
from pathlib import Path

def replace_once(path, old, new):
    p = Path(path)
    if not p.is_file():
        print("missing", path)
        return
    t = p.read_text(encoding="utf-8")
    if old not in t:
        print("no match", path, old[:40])
        return
    p.write_text(t.replace(old, new, 1), encoding="utf-8")
    print("patched", path)

repo2 = "Path(__file__).resolve().parents[2]  # packages/tutor_app -> repo root"
repo3 = "Path(__file__).resolve().parents[3]  # packages/tutor_app/{sim,tools} -> repo root"

replace_once("packages/tutor_app/tutor.py",
    "BASE_DIR = Path(__file__).resolve().parent",
    f"BASE_DIR = {repo2}")
replace_once("packages/tutor_app/llm.py",
    "BASE_DIR = Path(__file__).resolve().parent",
    f"BASE_DIR = {repo2}")
replace_once("packages/tutor_app/sim/runner.py",
    "ROOT = Path(__file__).resolve().parent.parent",
    f"ROOT = {repo3}")
replace_once("packages/tutor_app/tools/sim_run.py",
    "ROOT = Path(__file__).resolve().parent.parent",
    f"ROOT = {repo3}")

# Prompts/catalogs live in package dir; data/ stays on repo root (BASE_DIR)
p = Path("packages/tutor_app/tutor.py")
t = p.read_text(encoding="utf-8")
if "PKG_DIR" not in t:
    t = t.replace(
        f"BASE_DIR = {repo2}",
        f"BASE_DIR = {repo2}\nPKG_DIR = Path(__file__).resolve().parent  # prompts/catalogs",
        1,
    )
    t = t.replace(
        'SYSTEM_PROMPT_FILE = BASE_DIR / "system_prompt.md"',
        'SYSTEM_PROMPT_FILE = PKG_DIR / "system_prompt.md"',
        1,
    )
    t = t.replace(
        'CATALOG_FILE = BASE_DIR / "misconception_catalog.json"',
        'CATALOG_FILE = PKG_DIR / "misconception_catalog.json"',
        1,
    )
    t = t.replace(
        'Path(__file__).resolve().parent / "taxonomy_defaults.json"',
        'PKG_DIR / "taxonomy_defaults.json"',
        1,
    )
    p.write_text(t, encoding="utf-8")
    print("patched tutor.py PKG_DIR")
print("path patches done")
PY

echo "Phase 3 moves done."
