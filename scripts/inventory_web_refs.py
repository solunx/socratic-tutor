#!/usr/bin/env python3
"""Inventory web/ tree and references. Run from repo root: python scripts/inventory_web_refs.py"""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1] if (Path(__file__).parent.name == "scripts") else Path.cwd()
if not (root / "web").exists() and (Path.cwd() / "web").exists():
    root = Path.cwd()

print("=== web tree ===")
web = root / "web"
if not web.is_dir():
    print("(no web/ directory)")
else:
    files = sorted(web.rglob("*"))
    n = 0
    for p in files:
        if p.is_file():
            print(p.relative_to(root))
            n += 1
            if n >= 60:
                print("...")
                break
    print(f"total files (capped list): shown up to 60")

print("\n=== references to web/ ===")
skip_parts = {".venv", "sim", "__pycache__", ".git", "node_modules"}
suffixes = {".py", ".md", ".sh", ".service", ".toml", ".json", ".js", ".html", ".css", ".yml", ".yaml"}
hits = []
for p in root.rglob("*"):
    if not p.is_file():
        continue
    if any(x in p.parts for x in skip_parts):
        continue
    if p.suffix.lower() not in suffixes and p.name not in {"Dockerfile", "Makefile"}:
        continue
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue
    for i, line in enumerate(text.splitlines(), 1):
        if "web/" in line or "/web" in line or "StaticFiles" in line or "mount(" in line and "web" in line:
            hits.append(f"{p.relative_to(root)}:{i}:{line.strip()[:120]}")

print("\n".join(hits[:80]) if hits else "none")
print(f"\n(total hits shown: {min(len(hits), 80)} of {len(hits)})")
