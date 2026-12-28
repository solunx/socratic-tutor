#!/usr/bin/env python3
"""Point auth.DATA_DIR at monorepo root data/ (not packages/llm_gateway/data)."""
from pathlib import Path

p = Path("packages/llm_gateway/auth.py")
t = p.read_text(encoding="utf-8")

# Common patterns after split
replacements = [
    (
        'DATA_DIR = Path(__file__).resolve().parent / "data"',
        'DATA_DIR = Path(__file__).resolve().parents[2] / "data"  # monorepo root data/',
    ),
    (
        "DATA_DIR = Path(__file__).resolve().parent / 'data'",
        'DATA_DIR = Path(__file__).resolve().parents[2] / "data"  # monorepo root data/',
    ),
]

done = False
for old, new in replacements:
    if old in t:
        t = t.replace(old, new, 1)
        done = True
        print("replaced:", old[:50], "...")
        break

if not done:
    # show current DATA_DIR lines for manual fix
    for i, line in enumerate(t.splitlines(), 1):
        if "DATA_DIR" in line:
            print(f"{i}: {line}")
    raise SystemExit("DATA_DIR pattern not found — inspect lines above")

p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print("syntax ok")

# verify import
import importlib
import sys
# fresh check without full app
print("written; run verify command next")
