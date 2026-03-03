#!/usr/bin/env python3
from pathlib import Path
import re

p = Path("verl/utils/dataset.py")
lines = p.read_text().splitlines(True)

# Ensure json import exists
if not any(re.match(r"^\s*import\s+json\b", l) for l in lines):
    # insert after last import/from line in the first import block
    insert_at = 0
    for i, l in enumerate(lines[:200]):
        if l.startswith("import ") or l.startswith("from "):
            insert_at = i + 1
    lines.insert(insert_at, "import json\n")

# Find the vzero block start
start = None
for i, l in enumerate(lines):
    if 'if "vzero_questioner_format" in self.format_prompt' in l:
        start = i
        break
if start is None:
    raise RuntimeError("Could not find vzero_questioner_format block start")

# Find the end of the vzero block = next 'if "<something>_format" in self.format_prompt'
end = None
for i in range(start + 1, len(lines)):
    if re.search(r'^\s*if\s+".*?_format"\s+in\s+self\.format_prompt\s*:', lines[i]):
        end = i
        break
if end is None:
    raise RuntimeError("Could not find vzero block end (next *_format if)")

base_indent = len(lines[start]) - len(lines[start].lstrip(" "))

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

# Apply indentation
indented_block = []
for l in block:
    if l.strip() == "":
        indented_block.append(l)
    else:
        indented_block.append((" " * base_indent) + l)

new_lines = lines[:start] + indented_block + lines[end:]
p.write_text("".join(new_lines))
print(f"[OK] Rewrote vzero block with base indent={base_indent}.")
