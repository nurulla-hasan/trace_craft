# TraceCraft Phase 2 — Custom Vector-Clean 4x Restorer ONNX

Replaces `realesrgan-x4plus-anime` with a compact `SPANVectorRestorer` model trained specifically on flat, cel-shaded, pastel, and outlined vector graphics so dark outlines are never hallucinated, pale pastels never bleach to white, and 1px filaments never vanish.

## Directory Layout
- `model.py`: `SPANVectorRestorer` (`tiny`, `base`, `large`), opset-17 ONNX native.
- `losses.py`: `VectorCleanLoss` (Charbonnier + pastel guard + Sobel edge + flat-TV + thin-filament weight).
- `download_open_svgs.py`: Downloads official Twemoji, OpenMoji, and Lucide SVG packs.
- `dataset_gen.py`: Renders clean SVGs / slices clean 2K–4K PNGs into 4x HR targets and realistic JPEG-degraded 1x LR inputs, plus generates procedural hard examples.
- `train.py`: Training & fine-tuning loop (`--init-from`, `--resume`, `--auto-export`).
- `export_onnx.py`: Exports `.pt` → `.onnx` and checks strict PyTorch ↔ ONNX Runtime numerical parity (`< 1e-4`).
- `train_colab_runpod.sh`: 1-command full cloud GPU training script.

## Deployment (Zero Code Change Needed)
Place trained weights at:
```
engine/models/vector_restorer_x4.onnx
```
(or set `TRACECRAFT_RESTORER_ONNX=/path/to/model.onnx`). `engine/segment.py` automatically selects the ONNX backend when present, and falls back to `realesrgan-ncnn-vulkan` otherwise.

## Future Fine-Tuning With New SVGs or Clean High-Res Images
1. Put new clean `.svg` files in `new_svgs/` (and/or crisp 2K–4K PNG/JPGs in `new_hr/`):
   ```bash
   python training/restorer/dataset_gen.py --svg-dir new_svgs --hr-dir new_hr --procedural 500 --out-dir training/data/ft_v2
   ```
2. Fine-tune from your existing checkpoint and overwrite `vector_restorer_x4.onnx`:
   ```bash
   python training/restorer/train.py --data-dir training/data/ft_v2 --out-dir training/runs/ft_v2 --init-from training/runs/span_base_v1/best.pt --lr 1e-4 --epochs 25 --amp --auto-export engine/models/vector_restorer_x4.onnx
   ```
