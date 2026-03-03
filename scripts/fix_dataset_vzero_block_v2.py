#!/usr/bin/env python3
from pathlib import Path
import re

p = Path("verl/utils/dataset.py")
lines = p.read_text().splitlines(True)

# Ensure json import exists
if not any(re.match(r"^\s*import\s+json\b", l) for l in lines):
    insert_at = 0
    for i, l in enumerate(lines[:250]):
        if l.startswith("import ") or l.startswith("from "):
            insert_at = i + 1
    lines.insert(insert_at, "import json\n")

# Find vzero block start
start = None
for i, l in enumerate(lines):
    if 'if "vzero_questioner_format" in self.format_prompt' in l:
        start = i
        break
if start is None:
    raise RuntimeError("Could not find vzero_questioner_format block start")

# Find block end = next sibling if ..._format...
end = None
pat_if = re.compile(r'^\s*if\s+".*?_format"\s+in\s+self\.format_prompt\s*:')
for i in range(start + 1, len(lines)):
    if pat_if.search(lines[i]):
        end = i
        break
if end is None:
    raise RuntimeError("Could not find vzero block end (next *_format if)")

# Detect target indent from nearby sibling *_format if-statements (excluding vzero line)
neighbor_inds = []
lo = max(0, start - 250)
hi = min(len(lines), start + 250)
for i in range(lo, hi):
    if i == start:
        continue
    if pat_if.search(lines[i]):
        ind = len(lines[i]) - len(lines[i].lstrip(" "))
        neighbor_inds.append(ind)

# Fallbacks
if neighbor_inds:
    target_indent = min(neighbor_inds)
else:
    # try indent of next sibling (end line)
    target_indent = len(lines[end]) - len(lines[end].lstrip(" "))
    if target_indent == 0:
        target_indent = 8  # safe default for this file structure

block = r'''
if "vzero_questioner_format" in self.format_prompt:
    # V-Zero: Visual trap YES/NO question setter
    meta = {}
    try:
        if self.answer_key in example and isinstance(example[self.answer_key], str):
            meta = json.loads(example[self.answer_key])
    except Exception:
        meta = {}

    vocab = meta.get(
        "vocab",
        [
            "cat","dog","car","bus","bicycle","motorcycle","person","laptop","phone",
            "chair","table","bottle","cup","book","tv","bird","horse"
        ],
    )
    vocab_str = ", ".join([str(x) for x in vocab])

    return [
        {
            "role": "system",
            "content": (
                "You are a Visual Expert Setter. "
                "Create ONE adversarial visual trap question about the image. "
                "Pick exactly ONE object from the given vocabulary. "
                "Output EXACTLY and ONLY:\n"
                "<think>...</think>\n"
                "<question>Is there a {object} in the image?</question>\n"
                "<entity>{object}</entity>\n"
                "No extra text."
            ),
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        "Vocabulary (choose ONE object exactly as written):\n"
                        f"{vocab_str}\n\n"
                        "Now generate the trap question in the required tag format."
                    ),
                },
            ],
        },
    ]
'''.lstrip("\n").splitlines(True)

# Apply target indent
fixed_block = []
for l in block:
    if l.strip() == "":
        fixed_block.append(l)
    else:
        fixed_block.append((" " * target_indent) + l)

new_lines = lines[:start] + fixed_block + lines[end:]
p.write_text("".join(new_lines))
print(f"[OK] Rewrote vzero block. target_indent={target_indent}, start_line={start+1}, end_line={end+1}")
