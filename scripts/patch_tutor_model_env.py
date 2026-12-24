#!/usr/bin/env python3
"""Make tutor_app.llm MODEL_NAME / OLLAMA_HOST read env (like llm_client)."""
from pathlib import Path

p = Path("packages/tutor_app/llm.py")
t = p.read_text(encoding="utf-8")

if "os.environ" not in t[:80] and "import os" not in t.split("Config")[0]:
    if "from __future__ import annotations" in t:
        t = t.replace(
            "from __future__ import annotations\n",
            "from __future__ import annotations\n\nimport os\n",
            1,
        )
    else:
        t = "import os\n" + t

old_block = '''OLLAMA_HOST = "http://localhost:11434"
MODEL_URL = f"{OLLAMA_HOST}/api/chat"
MODEL_NAME = "qwen3.8:27b"
'''

new_block = '''OLLAMA_HOST = (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
MODEL_URL = f"{OLLAMA_HOST}/api/chat"
MODEL_NAME = (
    os.environ.get("TUTOR_MODEL")
    or os.environ.get("OLLAMA_MODEL")
    or "qwen3.8:27b"
).strip()
'''

if old_block not in t:
    # already patched?
    if 'os.environ.get("TUTOR_MODEL")' in t:
        print("already env-aware")
    else:
        for i, line in enumerate(t.splitlines(), 1):
            if "OLLAMA_HOST" in line or "MODEL_NAME" in line:
                if i < 40:
                    print(f"{i}: {line}")
        raise SystemExit("block not found")
else:
    t = t.replace(old_block, new_block, 1)
    p.write_text(t, encoding="utf-8")
    print("patched MODEL_NAME + OLLAMA_HOST from env")

compile(p.read_text(encoding="utf-8"), str(p), "exec")
print("syntax ok")
print("default MODEL_NAME still qwen3.8:27b if env unset")
