#!/usr/bin/env python3
"""Fix auth.ROOT so DATA_DIR is monorepo root data/."""
from pathlib import Path

p = Path("packages/llm_gateway/auth.py")
t = p.read_text(encoding="utf-8")

# Show current ROOT definition
print("=== current ROOT / DATA_DIR lines ===")
for i, line in enumerate(t.splitlines(), 1):
    if "ROOT" in line or "DATA_DIR" in line:
        if i < 50 or "ROOT" in line:
            print(f"{i}: {line}")

# auth.py lives at packages/llm_gateway/auth.py -> parents[2] = repo root
candidates = [
    'ROOT = Path(__file__).resolve().parent',
    'ROOT = Path(__file__).resolve().parents[0]',
    'ROOT = Path(__file__).resolve().parent.parent',
]
new_root = 'ROOT = Path(__file__).resolve().parents[2]  # packages/llm_gateway -> monorepo root'

done = False
for old in candidates:
    if old in t:
        t = t.replace(old, new_root, 1)
        print("replaced ROOT:", old)
        done = True
        break

if not done:
    # already parents[2]?
    if "parents[2]" in t and "ROOT =" in t:
        print("ROOT may already use parents[2] — check printed lines")
    else:
        # try regex-like manual: any ROOT = Path(__file__)
        lines = t.splitlines(True)
        out = []
        for line in lines:
            if line.strip().startswith("ROOT = Path(__file__)"):
                out.append(new_root + "\n")
                done = True
                print("replaced line:", line.strip())
            else:
                out.append(line)
        t = "".join(out)

if not done:
    raise SystemExit("could not patch ROOT")

p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print("syntax ok")
