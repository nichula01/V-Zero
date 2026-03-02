#!/usr/bin/env bash
set -euo pipefail
model_path="${1:?Usage: start_vlm_2gpu.sh <solver_model_path_or_hf_id>}"

# Start judge on GPU1, port 5000
CUDA_VISIBLE_DEVICES=1 python vllm_service_init/start_vlm_server.py \
  --port 5000 \
  --model_path "$model_path" \
  --n 10 \
  --max_new_tokens 64 \
  --temperature 1.0 \
  --top_p 0.9
