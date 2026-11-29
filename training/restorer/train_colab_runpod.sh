#!/usr/bin/env bash
# One-command Phase 2 cloud GPU training script (Colab / RunPod / Vast.ai)
# Estimated time: ~20-40 min on RTX 4090 / A10G (~$0.50-$2.00 total)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/training}"

echo "=== 1. Installing training dependencies ==="
pip install --upgrade pip
pip install -r "$SCRIPT_DIR/requirements-train.txt"

echo "=== 2. Downloading open-source SVG packs (Twemoji, OpenMoji, Lucide) ==="
python "$SCRIPT_DIR/download_open_svgs.py" --out-dir "$WORK_DIR/data/raw_svgs"

echo "=== 3. Generating synthetic (LR 1x JPEG -> HR 4x GT) training corpus ==="
python "$SCRIPT_DIR/dataset_gen.py" \
  --svg-dir "$WORK_DIR/data/raw_svgs" \
  --procedural 6000 \
  --out-dir "$WORK_DIR/data/dataset_v1" \
  --hr-size 256 \
  --val-ratio 0.05 \
  --preview "$WORK_DIR/runs/dataset_preview.png"

echo "=== 4. Training SPANVectorRestorer (base preset, 80 epochs, AMP) ==="
python "$SCRIPT_DIR/train.py" \
  --data-dir "$WORK_DIR/data/dataset_v1" \
  --out-dir "$WORK_DIR/runs/span_base_v1" \
  --preset base \
  --epochs 80 \
  --batch-size 32 \
  --patch-size 64 \
  --workers 4 \
  --amp \
  --auto-export "$REPO_ROOT/engine/models/vector_restorer_x4.onnx"

echo "=== Done! Drop-in weights saved to: $REPO_ROOT/engine/models/vector_restorer_x4.onnx ==="
