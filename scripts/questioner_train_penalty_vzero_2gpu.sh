#!/usr/bin/env bash
set -euo pipefail
solver_model="${1:?solver_model (hf id or path)}"
questioner_model="${2:?questioner_init (hf id or path)}"
seed_parquet="${3:?seed parquet}"
exp_name="${4:?exp name}"

export STORAGE_PATH="${STORAGE_PATH:-/tmp}"

CUDA_VISIBLE_DEVICES=1 python vllm_service_init/start_vlm_server.py --port 5000 --model_path "$solver_model" --n 10 &
JUDGE_PID=$!
trap "kill $JUDGE_PID >/dev/null 2>&1 || true" EXIT

CUDA_VISIBLE_DEVICES=0 python3 -m verl.trainer.main \
  config=examples/config.yaml \
  data.train_files="$seed_parquet" \
  data.val_files="$seed_parquet" \
  data.format_prompt=./examples/format_prompt/vzero_questioner.jinja \
  data.prompt_key=problem \
  data.answer_key=answer \
  data.image_key=images \
  worker.reward.reward_function=./examples/reward_function/vzero_caller_penalty.py:compute_score \
  worker.actor.model.model_path="$questioner_model" \
  worker.actor.model.trust_remote_code=true \
  worker.actor.model.enable_gradient_checkpointing=true \
  worker.actor.model.freeze_vision_tower=true \
  worker.rollout.n=2 \
  worker.actor.global_batch_size=8 \
  worker.actor.micro_batch_size_per_device_for_update=1 \
  worker.actor.micro_batch_size_per_device_for_experience=2 \
  trainer.project_name=vzero \
  trainer.experiment_name="$exp_name" \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.max_steps=10 \
  trainer.save_freq=5 \
  trainer.save_checkpoint_path="${STORAGE_PATH}/models/${exp_name}" \
  trainer.val_freq=-1 \
  trainer.logger='["console"]'
