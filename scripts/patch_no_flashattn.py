#!/usr/bin/env python3
from pathlib import Path
import re

p = Path("verl/workers/fsdp_workers.py")
s = p.read_text()

# 1) Create override_cfg and attn_impl before AutoConfig.from_pretrained
if "override_cfg = dict(model_config.override_config or {})" not in s:
    s = s.replace(
        "        self.processor = get_processor(\n"
        "            model_config.tokenizer_path,\n"
        "            trust_remote_code=model_config.trust_remote_code,\n"
        "            use_fast=True,\n"
        "        )\n"
        "        self.model_config = AutoConfig.from_pretrained(\n",
        "        self.processor = get_processor(\n"
        "            model_config.tokenizer_path,\n"
        "            trust_remote_code=model_config.trust_remote_code,\n"
        "            use_fast=True,\n"
        "        )\n"
        "        override_cfg = dict(model_config.override_config or {})\n"
        "        attn_impl = override_cfg.pop('attn_implementation', None)\n"
        "        if attn_impl is None:\n"
        "            try:\n"
        "                import flash_attn  # noqa: F401\n"
        "                attn_impl = 'flash_attention_2'\n"
        "            except Exception:\n"
        "                attn_impl = 'sdpa'\n"
        "        self.model_config = AutoConfig.from_pretrained(\n",
    )

# 2) Make AutoConfig use override_cfg (not model_config.override_config)
s = s.replace("            **model_config.override_config,\n", "            **override_cfg,\n")

# 3) Replace hardcoded flash attention in from_pretrained / from_config
s = re.sub(r'attn_implementation\s*=\s*"flash_attention_2"', "attn_implementation=attn_impl", s)
s = re.sub(r"attn_implementation\s*=\s*'flash_attention_2'", "attn_implementation=attn_impl", s)

p.write_text(s)
print("[OK] Patched verl/workers/fsdp_workers.py to auto-fallback attention backend.")
