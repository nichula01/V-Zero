#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-/data/datasets/coco2017}"
mkdir -p "$OUT"
cd "$OUT"

echo "[1/3] Downloading COCO val2017..."
wget -c http://images.cocodataset.org/zips/val2017.zip
echo "[2/3] Downloading COCO annotations..."
wget -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip

echo "[3/3] Extracting..."
unzip -q val2017.zip
unzip -q annotations_trainval2017.zip

echo "[OK] COCO ready at: $OUT"
echo "Images: $OUT/val2017"
echo "Ann:    $OUT/annotations/instances_val2017.json"
