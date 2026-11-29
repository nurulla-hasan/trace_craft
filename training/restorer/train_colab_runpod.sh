#!/usr/bin/env bash
# One-command Phase 2 v2 cloud GPU training script (Kaggle Dual-T4 / Colab / RunPod / Vast.ai)
# Trains SPANVectorRestorer (large, 100 epochs, Stage-2 PatchGAN @ epoch 70) + exports DirectML-safe FP16 ONNX
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/training}"

echo "=== 1. Installing training dependencies ==="
pip install --upgrade pip
pip install -r "$SCRIPT_DIR/requirements-train.txt"

echo "=== 2. Downloading 8 open-source SVG packs (Twemoji, OpenMoji, Noto, Blobmoji, Lucide, IconPark, Simple Icons, Phosphor) ==="
python "$SCRIPT_DIR/download_open_svgs.py" --out-dir "$WORK_DIR/data/raw_svgs_v2"

echo "=== 3. Generating v2 streaming (LR 1x JPEG -> HR 4x GT) training corpus ==="
python "$SCRIPT_DIR/dataset_gen.py" \
  --svg-dir "$WORK_DIR/data/raw_svgs_v2" \
  --procedural 8000 \
  --out-dir "$WORK_DIR/data/dataset_v2" \
  --hr-size 256 \
  --val-ratio 0.04 \
  --workers 4 \
  --preview "$WORK_DIR/runs/dataset_v2_preview.png"

echo "=== 4. Training SPANVectorRestorer v2 (large, 100 epochs, Corner Loss + Stage-2 PatchGAN, Multi-GPU + AMP) ==="
python "$SCRIPT_DIR/train.py" \
  --data-dir "$WORK_DIR/data/dataset_v2" \
  --out-dir "$WORK_DIR/runs/span_large_v2" \
  --preset large \
  --epochs 100 \
  --batch-size 48 \
  --patch-size 64 \
  --workers 4 \
  --amp \
  --gan-start-epoch 70 \
  --w-gan 0.008 \
  --auto-export "$REPO_ROOT/engine/models/vector_restorer_x4_fp32.onnx" \
  --auto-export-fp16 "$REPO_ROOT/engine/models/vector_restorer_x4.onnx"

echo "=== Done! DirectML-safe FP16 weights saved to: $REPO_ROOT/engine/models/vector_restorer_x4.onnx ==="
