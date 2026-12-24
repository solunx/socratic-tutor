#!/usr/bin/env python3
"""List root-level files/dirs and classify keep / package / ignore / review.
Run from repo root: python scripts/inventory_root_clutter.py
"""
from pathlib import Path

ROOT = Path.cwd()
# Expected monorepo layout
KEEP_DIRS = {
    "packages", "docs", "deploy", "tests", "scripts", "data", "tools",
    ".git", ".venv", ".github", ".pytest_cache", ".cache",
}
KEEP_FILES = {
    "README.md", "LICENSE", "LICENSE.md", ".gitignore", "pytest.ini",
    "pyproject.toml", "requirements.txt",
    "requirements-knowledge.txt", "requirements-verify.txt",
    "requirements-pdf.txt", "requirements-web.txt",
}
# Often leftover after package split
REVIEW_HINTS = {
    "core.py": "should live in packages/tutor_app",
    "policy.py": "should live in packages/tutor_app",
    "tutor.py": "should live in packages/tutor_app",
    "llm.py": "should live in packages/tutor_app",
    "auth.py": "should live in packages/llm_gateway",
    "gateway": "should live in packages/llm_gateway",
    "knowledge": "should live in packages/rag_engine",
    "verify": "should live in packages/rag_engine",
    "agentkit": "should live in packages/llm_gateway",
    "agents": "should live in packages/llm_gateway",
    "sim": "should live in packages/tutor_app",
    "web": "should live in packages/llm_gateway/web",
    "system_prompt.md": "should live in packages/tutor_app",
    "metrics": "runtime — gitignore",
    "web_conversation.json": "runtime artifact",
    "learner_state.json": "runtime artifact",
    "OUT": "delete",
    "$OUT": "delete",
}

print("=== root entries ===")
rows = []
for p in sorted(ROOT.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
    name = p.name
    if name.startswith(".") and name not in {".gitignore", ".github"}:
        if name in {".venv", ".git", ".pytest_cache", ".cache", ".idea", ".vscode"}:
            print(f"  (tooling) {name}/" if p.is_dir() else f"  (tooling) {name}")
            continue
    kind = "dir" if p.is_dir() else "file"
    if name in KEEP_DIRS or name in KEEP_FILES:
        tag = "KEEP"
    elif name in REVIEW_HINTS:
        tag = "REVIEW"
    elif name.endswith((".log", ".lock", ".bak")) or name.startswith("learner_state"):
        tag = "IGNORE/DELETE"
    else:
        tag = "LOOK"
    hint = REVIEW_HINTS.get(name, "")
    line = f"{tag:14} {kind:4} {name}  {hint}"
    print(line)
    rows.append((tag, name, hint))

print("\n=== summary ===")
from collections import Counter
c = Counter(t for t, _, _ in rows)
for k, v in sorted(c.items()):
    print(f"  {k}: {v}")

print("\n=== REVIEW / LOOK detail ===")
for tag, name, hint in rows:
    if tag in {"REVIEW", "LOOK", "IGNORE/DELETE"}:
        print(f"  {tag}: {name} {hint}")
