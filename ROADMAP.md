# TraceCraft V5 — Engineering Roadmap

## Overview & Current Baseline

TraceCraft's **v4 Smart Path A** engine converts raster illustrations, icon sheets, logos, and monochrome line art into watertight, Illustrator-grade SVGs using:

- **Color pipeline:** Local Real-ESRGAN 4x restoration with raw-1x hallucination & pastel/filament guards → CIE94 perceptual adaptive palette discovery → local-neighbor sub-pixel AA unmixing (`0.5` alpha, zero 3rd-color halos) → compiled **Rust (`PyO3`)** `tracecraft_core` native core (fallback Numba `@njit(nogil=True)`) MDL Dynamic Programming (`L`/`A`/`C` primitives) + G2 curvature-energy fairing.
- **Monochrome pipeline:** Sub-pixel Marching Squares + Dual-Contouring corner sharpening (`L1 ∩ L2`) + Rust `tracecraft_core` MDL DP (`L`/`A`/`C`) + G2 fairing & coalescing.
- **Verified baseline metrics (Phase 4 Rust Native Core + Persistent Process Pool):**
  - Color 50-icon sheets: `match ≈ 0.982–0.988` (`sea_animals.svg`: **`13.35s`** warm / `17.27s` cold vs `49.65s`, `match=0.9876`, `775.3 KB`; `candy.svg`: **`14.45s`** warm / `17.64s` cold vs `43.84s`, `match=0.9846`, `715.5 KB`; `halloween_characters_v2.svg`: **`17.76s`** warm / `21.11s` cold vs `55.18s`, `match=0.9821`, `1116.8 KB`).
  - Monochrome complex sheet (`australia-icon.jpeg`): **`2.90s`** warm / `6.80s` cold (vs `19.94s`, **`6.88x`** faster), `match=0.9899`, `204.5 KB`, `-26.5%` segs.
  - Regression & API tests: `26/26` in `test_segment.py`, `11/11` in `engine.test_engine` (including 20/20 Rust-vs-Python parity checks, FFI panic rejection, 16-bit PNGs, and API/ONNX hardening).

---

## Roadmap Summary

| Phase | Goal | Effort | External Cost | Key Deliverable | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 0** | Lock quality fixes & regression suite | 30 min | \$0 | Beluga/Shark/Shrimp/Candy fixes, `ROADMAP.md`, 22 regression tests | **Complete** |
| **Phase 1** | Auto 20x worst-spot QA & fast self-critic | 1–2 days | \$0 | `tools/qa_20x_audit.py` + `< 200 ms` deterministic self-repair pass | **Complete** |
| **Phase 2** | Custom Vector-Clean 4x Restorer (ONNX) | 3–5 days | ~\$10–\$20 GPU | Synthetic SVG→JPEG dataset + SPAN ONNX model + drop-in runtime (`engine/restorer_onnx.py`) | **Pipeline Ready (GPU Train Next)** |
| **Phase 3** | Vectorizer.AI-grade smoothness & priors | 3–5 days | \$0 | 1x inflection-midpoint coverage + parallel/circle/axis/symmetry priors + drift-free coalescing (`-18%..-26.5%` segs) | **Complete** |
| **Phase 4** | Rust (`PyO3`) native core | 5–7 days | \$0 | `tracecraft_core` native extension: `13.35–17.76s` color sheets / `2.90s` monochrome (`3.1x–6.88x` faster, `±0.0001` parity, 5-axis hardened) | **Complete** |

---

## Phase 0 — Quality Hardening & Regression Lock (Complete)

- [x] **Pale-pastel fidelity (`#05 Beluga`):** Normalized vector-coverage `alpha_raw_p` bleach rescue (`med < 65`), `d_jump` color guard, pastel-aware CIE94 clustering (`eff_merge_de=5.2`), and large-shading protection in `simplify_regions` (keeps chest shadow separate from rear flipper and eliminates V-cleft sawtooth fangs).
- [x] **Thin-appendage unification (`#24 Prawn` & `#25 Shrimp`):** Foreground-safe `clean_labels`, thin-stroke palette preservation in `region_colors`, narrow bright-bay opening (`bay_narrow`), bright-bubble overshoot repair (`bhall_core`), and two-pass `unify_thin_appendages`.
- [x] **Two-tone pastel belly & high-contrast AA slivers (`#06 Shark`):** Two-tone pastel-fill bleach rescue (`raw_diff_c >= 38`, `alpha_raw_p >= 0.62`), `raw_diff_c < 36` `glow` guard, and `32.0` high-contrast AA tolerance in `absorb_halos`.
- [x] **Warm dark-chocolate outline vs dark-brown fill (`Candy #43` & `#50`):** Area-weighted dark-ink cluster merging under AI mode (`p35` eroded interior), eliminating black-outline label flips and jagged spikes; interior dark-chroma hallucination guard removing phantom maroon nose spots.
- [x] **Mouth cleft & curve smoothness (`#45 Parrotfish` + all chains):** Luminance-consistent `cleft_bleed` clamp and unified `fit_chain`/`fit_loop` curve fairing (`de_notch` + G2 energy weight) on both interior and exterior boundaries.
- [x] **Studio UI polish:** Crisp native-resolution zoomed `<svg>` rendering, z-index layering (`CanvasLoupe` `z-10` under HUD `z-20`), `clientLeft`/`clientTop` border offset fix, and post-zoom loupe sync.
- [x] **Regression lock:** Added automated unit tests in `test_segment.py` and synced production + standalone repositories.

---

## Phase 1 — Automated 20x Worst-Spot QA & Fast Algorithmic Self-Critic (Complete)

**Effort:** 1–2 days | **Cost:** \$0

- [x] **Automated 20x Worst-Spot Audit ([`tools/qa_20x_audit.py`](file:///C:/Users/golap/Desktop/vectorizer/tools/qa_20x_audit.py)):**
  - Renders every vectorized test sheet via `resvg_py`, computes per-pixel `|Rendered SVG - Original|` error maps, automatically detects spatially distinct top-K high-error windows via NMS, and stitches a **20x side-by-side `Raw 1x | Rendered SVG 20x | Error Heatmap` comparison grid** (`1.2–4.9s` per sheet) plus JSON metrics.
- [x] **In-Engine Deterministic Self-Critic (`self_critic_repair` in `engine/planar.py`, wired via `engine/build_planar.py`):**
  - Fast (`< 5 ms` per icon, zero LLM) post-segmentation check repairing solid-foreground dropouts (`raw_core` missing from `L`) and extreme flat-interior color drift (`>= 34 RGB` on low-IQR interiors) before final SVG assembly. Verified `939` 4x-px dropout repairs on `sea_animals` and `58`/`64` on `halloween_candy`/`halloween_characters` with zero regression.
- [x] **Golden Benchmark Corpus & Unit Tests (`tools/benchmark_suite.json`):**
  - Covers `sea_animals`, `halloween_candy`, `halloween_characters`, and `australia_mono` with automated suite scoring (`MAE`, `fg_MAE`, `p99`, path count, KB, elapsed ms) and regression tests (`23/23` `pytest`, `6/6` `engine.test_engine`).

---

## Phase 2 — Purpose-Built Vector-Clean 4x Restorer ONNX (Pipeline & Runtime Complete; Cloud GPU Run Next)

**Effort:** 3–5 days | **Cost:** ~\$1–\$5 (rented RTX 4090 / A10G training GPU)

Replacing `realesrgan-x4plus-anime` eliminates the root cause of ~80–90% of vectorization artifacts (hallucinated outlines, pastel bleaching, dark-chroma spots, swallowed 1px filaments):

- [x] **Synthetic Vector Training Pipeline ([`training/restorer/`](file:///C:/Users/golap/Desktop/vectorizer/training/restorer/README.md)):**
  - Open-SVG downloader (`download_open_svgs.py`: Twemoji, OpenMoji, Lucide) + synthetic generator (`dataset_gen.py`) rendering `.svg`, 2K–4K PNG/JPGs, and 6 procedural hard-example categories (`pastel_cleft`, `two_tone_pastel`, `thin_filaments`, `outlined_sticker`, `geometric_logo`, `sharp_typography`) into crisp 4x targets paired with realistic `Q=55..96` 4:2:0 JPEG inputs.
- [x] **Compact Restorer Architecture, Vector-Clean Loss & Parity-Verified ONNX Export:**
  - Implemented `SPANVectorRestorer` (`tiny`/`base`/`large`) + `VectorCleanLoss` (Charbonnier + pastel guard + Sobel edge + flat-interior TV + thin-filament weight) in `model.py`/`losses.py`/`train.py` (with `--init-from` future fine-tuning support) and `export_onnx.py` (verified opset-17 parity `max_abs_diff = 1.79e-07`, CPU `1376×768` sheet latency `3.64s` `tiny` / `8.02s` `base`).
- [x] **Drop-In ONNX Runtime Integration (`engine/restorer_onnx.py`, `engine/segment.py`, `engine/api.py`):**
  - Tiled overlap-blended inference with pure-white tile skipping and automatic fallback to `realesrgan-ncnn-vulkan` when `engine/models/vector_restorer_x4.onnx` is absent (`7/7` `engine.test_engine`).
- [ ] **Full Cloud GPU Training Run (`training/restorer/train_colab_runpod.sh`):**
  - Run `train_colab_runpod.sh` on GPU to produce trained `engine/models/vector_restorer_x4.onnx` and validate quality via `qa_20x_audit.py`.

---

## Phase 3 — Vectorizer.AI-Grade Curve Smoothness & Geometric Priors (Complete)

**Effort:** 3–5 days | **Cost:** \$0

Move beyond purely discrete mask-contour fitting in `planar.py`, `curve_solver.py`, and `_jit_kernels.py`:

- [x] **Direct 1x Analytical Sub-Pixel Coverage Refinement (`refine_chains_1x_coverage` in `engine/planar.py`):**
  - Pulls continuous boundary chains onto the true local symmetric inflection midpoint (`0.5 * (ap + am)`) of the raw 1x image without eroding blurred dark outlines, keeping open T-junctions watertight and 100% reversal-symmetric (`TopSpot MAE`: `halloween_characters` `21.3 → 17.6`, `candy` `19.1 → 18.6`).
- [x] **Geometric Priors & Shape Snapping (`engine/planar.py` + `engine/curve_solver.py`):**
  - **Parallel-ribbon uniformity (`smooth_parallel_ribbon_chains`):** `cKDTree` ball queries + `gaussian_filter1d` thickness smoothing on thin ribbon strokes/handles (`-18%..-20%` cleaner ribbons).
  - **Axis/circle primitive snapping (`fit_primitive` & `snap_hv_open_segs`):** Snaps near-circular ellipses (`aspect < 1.045`) to exact `<circle>`, snaps tilted ellipses/rounded-rects (`<= 2.2°`) to exact `0° / ±45° / ±90°`, and snaps interior open straight walls to H/V while locking T-junction endpoints.
  - **Bilateral symmetry prior (`snap_bilateral_symmetry`):** Softly symmetrizes clean symmetric closed loops (`p95 <= 0.35*S`, `max <= 0.70*S`).
- [x] **Global Node Reduction & Drift-Free Coalescing (`engine/_jit_kernels.py` + `engine/curve_solver.py`):**
  - Tuned MDL BIC weights + reference-tracked `coalesce_smooth_segs`, cutting fill segments across all 4 benchmarks (`sea_animals`: `19304 → 15823` **`-18.0%`**, `759.7 KB`; `candy`: `18025 → 14375` **`-20.2%`**, `707.6 KB`; `characters`: `29069 → 23255` **`-20.0%`**, `1124.1 KB`; `australia`: `11632 → 8546` **`-26.5%`**, `204.5 KB`) with `26/26` `pytest` and `7/7` `engine.test_engine` green.

---

## Phase 4 — Rust (`PyO3`) Native Core (Complete)

**Effort:** 5–7 days | **Cost:** \$0

- [x] **Native Rust Crate ([`native/tracecraft_core/`](file:///C:/Users/golap/Desktop/vectorizer/native/tracecraft_core/Cargo.toml)) — 20 PyO3 Functions + 100% Python Fallback:**
  - `edt.rs`: Exact O(H×W) Felzenszwalb-Huttenlocher row-major 2D Euclidean Distance Transform (`edt_2d`, `edt_2d_with_indices`), `< 1e-12` parity vs SciPy.
  - `ridges.rs` & `unmix.rs`: Directional AA-edge & 1D ridge crest detector (`detect_aa_and_ridges_rs`) and sequential per-label AA unmixer (`unmix_edges_rs`, zero Rayon thread oversubscription).
  - `labels.rs`: Single-pass 8/4-connected flood-fill label & speck cleanup (`clean_labels_rs`, `clean_seed_specks_rs`).
  - `palette.rs`: Deterministic SoA k-means++ clustering (`kmeans_lab_rs`) and exact CIE94 min-distance (`min_delta_e94_rs`).
  - `mask_ops.rs`: Fused zero-intermediate luma & sub-pixel soft/pastel alpha coverage kernels (`bgr_luma_u8_rs`, `raw_diff_and_luma_rs`, `compute_pastel_alpha_rs`, `compute_soft_alpha_rs`).
  - `chains.rs` & `curve.rs`: Topological crack-chain extractor (`extract_chains_rs`), O(N) spatial-hash ribbon uniformity smoother (`smooth_parallel_ribbon_rs`), straight-run TLS scanner (`scan_straight_runs_rs`), Global MDL DP solver (`fit_mdl_dp_rs`), G2 residuals (`g2_residuals_rs`), arc turning angles (`arc_turning_angles_rs`), Taubin filter (`taubin_rs`), and drift-free segment coalescing (`coalesce_smooth_segs_rs`).
- [x] **Persistent Worker Pool, Production API & 5-Axis Security/Stability Hardening (`engine/`, `docker-compose.yml`, `.dockerignore`):**
  - Added lazy fork-safe persistent `get_process_pool()` (`spawn`/`forkserver`, `BrokenProcessPool` recovery) + LPT load-balanced task scheduling (`build_planar.py`, `monochrome.py`), plumbed segment tolerances without global mutation, normalized 16-bit/float PNGs & bounded 4x color memory (`pipeline.py`), hardened `api.py` (25 MB upload limit, suffix allowlist, worker timeout, generic 500s) and `restorer_onnx.py`/`segment.py` fallbacks, fixed `docker-compose.yml` build context with non-root Stage-2 container (`Dockerfile` + `.dockerignore`), and verified 20/20 Rust FFI shape/bounds validation with zero `PanicException`s.
- [x] **Verified Benchmark Speedup & Quality Parity (`±0.0001` vs Phase 3):**
  - `sea_animals`: `49.65s → 13.35s` warm (`3.72x` faster) / `17.27s` cold, `match=0.9876` (`MAE=3.162`, `TopSpot=16.1`).
  - `halloween_candy`: `43.84s → 14.45s` warm (`3.03x` faster) / `17.64s` cold, `match=0.9846` (`MAE=3.924`, `TopSpot=18.1`).
  - `halloween_characters`: `55.18s → 17.76s` warm (`3.11x` faster) / `21.11s` cold, `match=0.9821` (`MAE=4.574`, `TopSpot=16.8`).
  - `australia_mono`: `19.94s → 2.90s` warm (`6.88x` faster) / `6.80s` cold, `match=0.9899` (`MAE=2.567`).
  - Tests: `26/26` `pytest` (`c:\Users\golap\Downloads\files\test_segment.py`), `11/11` `engine.test_engine` (20/20 Rust parity + FFI panic rejection + 16-bit PNG + security/fallback tests).
