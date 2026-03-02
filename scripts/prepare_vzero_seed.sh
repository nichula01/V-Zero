#!/usr/bin/env bash
set -euo pipefail

: "${STORAGE_PATH:?Please export STORAGE_PATH first}"
COCO="${1:-/data/datasets/coco2017}"
MAX_IMAGES="${2:-2000}"

mkdir -p "$STORAGE_PATH/seed_images"

python scripts/build_vzero_seed_dataset.py \
  --images_dir "$COCO/val2017" \
  --coco_instances_json "$COCO/annotations/instances_val2017.json" \
  --out_parquet "$STORAGE_PATH/seed_images/vzero_seed.parquet" \
  --max_images "$MAX_IMAGES"

echo "[OK] Seed parquet: $STORAGE_PATH/seed_images/vzero_seed.parquet"
