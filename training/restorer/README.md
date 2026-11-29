# TraceCraft Phase 2 v2 — Custom Super-Sharp Vector-Clean 4x Restorer ONNX

Custom `SPANVectorRestorer` model trained specifically on flat, cel-shaded, pastel, and razor-sharp geometric vector graphics so 90° corners never round off, dark outlines are never hallucinated, pale pastels never bleach to white, and 1px filaments never vanish.

## Free GPU 1-Click Training (Kaggle Dual-T4 Recommended / Google Colab)
- **Kaggle (Recommended — 30 hrs/week free `GPU T4 x2`, 12h session):**
  1. Upload `training/restorer/TraceCraft_Free_GPU_Training.ipynb` to a new Kaggle notebook.
  2. Enable `Settings` -> `Accelerator` -> **GPU T4 x2** and `Internet` -> **ON**.
  3. Click **Run All** (or **Save Version -> Save & Run All (Commit)** to train unattended in the background!).
  4. Download `vector_restorer_x4.onnx` (DirectML-safe FP16, ~1.9 MB) from the right-hand **Output** panel.
- **Google Colab (1-Click Open):** https://colab.research.google.com/github/nurulla-hasan/trace_craft/blob/main/training/restorer/TraceCraft_Free_GPU_Training.ipynb
  1. Select `Runtime` -> `Change runtime type` -> **T4 GPU** -> `Save`
  2. Click `Runtime` -> **Run all** (approve Google Drive mount to auto-save checkpoints & weights)

## v2 Highlights
- **`large` preset** (`64 channels × 8 SPAB blocks`, ~1.9 MB FP16 / ~3.8 MB FP32).
- **8 Open-Source Vector Packs + 8,000 Procedural Hard Cases (~35,000 images):** Twemoji, OpenMoji (color + black collision-free), Google Noto Emoji, Blobmoji, Lucide, ByteDance IconPark, Simple Icons (3,300+ colorized brand logos), Phosphor, plus 9 procedural categories including rotated 90° sharp corners, acute stars/spikes, and dense stripes/checks.
- **Corner/Laplacian Loss + Stage-2 Spectral-Norm PatchGAN:** Stage 1 (Epochs 1–69) optimizes PSNR + pastel + edge + Laplacian corner sharpness; Stage 2 (Epochs 70–100) adds gentle LSGAN sharpening while guarding PSNR within 0.8 dB of Stage-1 peak.
- **Multi-GPU (`nn.DataParallel`)** automatically utilizes both T4 GPUs on Kaggle `GPU T4 x2`.
- **Native DirectML-Safe FP16 Export (`--fp16`):** Keeps I/O and bilinear `Resize` skip in FP32 while running the conv backbone in native FP16 — zero extra converter dependencies, half file size, faster DirectML GPU inference.

## Directory Layout
- `TraceCraft_Free_GPU_Training.ipynb`: Ready-to-run Kaggle Dual-T4 & Google Colab v2 notebook.
- `model.py`: `SPANVectorRestorer` (`tiny`, `base`, `large`), opset-17 ONNX native.
- `losses.py`: `VectorCleanLoss` (Charbonnier + pastel + Sobel edge + flat-TV + thin-filament + Laplacian/diagonal sharp-corner) + `VectorPatchDiscriminator` (LSGAN).
- `download_open_svgs.py`: Downloads all 8 verified open-source SVG packs with URL zip caching.
- `dataset_gen.py`: Streaming multi-process dataset generator (`< 200 MB` RAM) with monochrome SVG colorization and 9 procedural hard-case categories.
- `train.py`: Multi-GPU training & fine-tuning loop (`--gan-start-epoch`, `--init-from`, `--resume`, `--auto-export`, `--auto-export-fp16`).
- `export_onnx.py`: Exports `.pt` -> FP32 or DirectML-safe FP16 `.onnx` and verifies strict PyTorch <-> ONNX Runtime parity.
- `train_colab_runpod.sh`: 1-command full cloud GPU training script.

## Deployment (Zero Code Change Needed)
Place trained weights at:
```
engine/models/vector_restorer_x4.onnx
```
(or set `TRACECRAFT_RESTORER_ONNX=/path/to/model.onnx`). `engine/segment.py` automatically loads it via `onnxruntime-directml` (Windows GPU) / `onnxruntime` (Linux/CPU).

## Future Fine-Tuning With Your Own SVGs or Clean 2K–4K Images
1. Put clean `.svg` files in `new_svgs/` (and/or crisp 2K–4K PNG/JPGs in `new_hr/`):
   ```bash
   python training/restorer/dataset_gen.py --svg-dir new_svgs --hr-dir new_hr --procedural 1000 --out-dir training/data/ft_v3
   ```
2. Fine-tune from your existing `best.pt` and export directly to DirectML-safe FP16 ONNX:
   ```bash
   python training/restorer/train.py --data-dir training/data/ft_v3 --out-dir training/runs/ft_v3 --preset large --init-from training/runs/span_large_v2/best.pt --lr 1e-4 --epochs 25 --gan-start-epoch 10 --w-gan 0.008 --amp --auto-export-fp16 engine/models/vector_restorer_x4.onnx
   ```
