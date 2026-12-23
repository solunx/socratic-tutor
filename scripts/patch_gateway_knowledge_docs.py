#!/usr/bin/env python3
"""Patch gateway knowledge/docs base path for packages layout.
Run from repo root: python scripts/patch_gateway_knowledge_docs.py
"""
from pathlib import Path

p = Path("packages/llm_gateway/gateway/app.py")
t = p.read_text(encoding="utf-8")

old = 'base = (ROOT / "knowledge" / "docs").resolve()'
new = (
    '# Docs: TUTOR_KNOWLEDGE_DIR or packages/rag_engine/knowledge/docs\n'
    '    _kdir = os.environ.get("TUTOR_KNOWLEDGE_DIR", "").strip()\n'
    '    if _kdir:\n'
    '        base = Path(_kdir).expanduser().resolve()\n'
    '    else:\n'
    '        base = (ROOT / "packages" / "rag_engine" / "knowledge" / "docs").resolve()\n'
    '        if not base.is_dir():\n'
    '            base = (ROOT / "knowledge" / "docs").resolve()  # legacy'
)

if old not in t:
    if "TUTOR_KNOWLEDGE_DIR" in t and "rag_engine" in t:
        print("already patched")
    else:
        raise SystemExit("target line not found")
else:
    head = t[:800]
    if "import os" not in head:
        if "from pathlib import Path" in t:
            t = t.replace("from pathlib import Path", "from pathlib import Path\nimport os", 1)
        else:
            t = "import os\n" + t
    t = t.replace(old, new, 1)
    p.write_text(t, encoding="utf-8")
    print("patched knowledge docs base")

compile(p.read_text(encoding="utf-8"), str(p), "exec")
print("syntax ok")
print("CONV_FILE stays ROOT/web_conversation.json (runtime — OK)")
