#!/usr/bin/env python3
"""Tutor llm.py: never use message.thinking as user-facing content.

Policy:
  - thinking is logged in stats only
  - empty content → leave empty (caller / json retry handles); do NOT fill from thinking
  - applies whether think is on or off
"""
from __future__ import annotations

from pathlib import Path

p = Path("packages/tutor_app/llm.py")
if not p.is_file():
    raise SystemExit(f"missing {p}")

t = p.read_text(encoding="utf-8")
orig = t
n = 0

# --- non-stream: common pattern "if not content: content = thinking" ---
# Variants seen in similar codebases
replacements = [
    (
        "if not content and thinking_text:\n            content = thinking_text",
        "if not content and thinking_text:\n            # Tutor policy: never promote CoT to the learner-facing answer\n            pass",
    ),
    (
        "if not content and thinking_text:\n                content = thinking_text",
        "if not content and thinking_text:\n                # Tutor policy: never promote CoT to the learner-facing answer\n                pass",
    ),
    (
        "if not content:\n            content = thinking_text",
        "if not content and thinking_text:\n            # Tutor policy: never promote CoT to the learner-facing answer\n            pass",
    ),
    (
        "if not content:\n                content = thinking_text",
        "if not content and thinking_text:\n                # Tutor policy: never promote CoT to the learner-facing answer\n                pass",
    ),
    (
        "if not content and thinking_text:\n        content = thinking_text",
        "if not content and thinking_text:\n        # Tutor policy: never promote CoT to the learner-facing answer\n        pass",
    ),
]

for old, new in replacements:
    if old in t:
        t = t.replace(old, new)
        n += 1

# stream path: after join, same fallback
stream_olds = [
    (
        "thinking_text = \"\".join(thinking_parts)\n    if not content and thinking_text:\n        content = thinking_text",
        "thinking_text = \"\".join(thinking_parts)\n    if not content and thinking_text:\n        # Tutor policy: never promote CoT to the learner-facing answer\n        pass",
    ),
    (
        "thinking_text = ''.join(thinking_parts)\n    if not content and thinking_text:\n        content = thinking_text",
        "thinking_text = ''.join(thinking_parts)\n    if not content and thinking_text:\n        # Tutor policy: never promote CoT to the learner-facing answer\n        pass",
    ),
]
for old, new in stream_olds:
    if old in t:
        t = t.replace(old, new)
        n += 1

# Broader: any remaining assignment content = thinking_text (except comments)
lines = t.splitlines(keepends=True)
out = []
changed_assign = 0
for i, line in enumerate(lines):
    stripped = line.lstrip()
    if (
        "content = thinking_text" in stripped
        or "content = thinking_text.strip()" in stripped
        or 'content = "".join(thinking_parts)' in stripped
        or "content = ''.join(thinking_parts)" in stripped
    ):
        if stripped.startswith("#"):
            out.append(line)
            continue
        indent = line[: len(line) - len(line.lstrip())]
        out.append(f"{indent}# Tutor policy: do not assign thinking → content\n")
        out.append(f"{indent}pass  # was: {stripped.rstrip()}\n")
        changed_assign += 1
        n += 1
    else:
        out.append(line)

if changed_assign:
    t = "".join(out)

if t == orig:
    # Diagnostic: show nearby lines
    print("NO automatic match — dump lines with content/thinking:")
    for i, line in enumerate(orig.splitlines(), 1):
        if "thinking" in line.lower() and (
            "content" in line.lower() or "thinking_text" in line or "thinking_parts" in line
        ):
            if 280 <= i <= 430 or "content =" in line:
                print(f"{i}: {line}")
    raise SystemExit(1)

p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print(f"patched ok ({n} edits)")
print("policy: thinking never becomes learner-facing content")
