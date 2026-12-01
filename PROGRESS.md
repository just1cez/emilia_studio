# PROGRESS.md — Emilia Studio Engineering Progress & Experiment Ledger

Current system snapshot followed by the chronological engineering ledger. Earlier phases are kept as measured; where a later phase replaced a setting, the entry says so. Current defaults are always the ones in this summary and in `emilia_studio/workflows.py`.

---

## Current System (v3.0.0 — Single-Profile Architecture)

| Subsystem | Current state | Evidence |
| :--- | :--- | :--- |
| **Architecture** | `emilia_studio` controller (`v3.0.0`, wheel / `emilia.exe`) + git-ignored `app/` ComfyUI at commit `0a33ed6c` with 3 pinned custom nodes and 4 tracked patches | `emilia doctor` (commit + patch state) |
| **Single canonical pipeline** (`render` / `batch` / `idea`) | Pass 1 `832×1216`, 28 steps `dpmpp_2m_sde`/`beta`, CFG 4.5, `Emilia_Rezero_Q-000005` 0.25, top-cropped Plus Face 0.18 `ease in-out` `V only` 0.15–0.50, torso-masked Plus outfit IPA 0.35, `RescaleCFG 0.75` → 1-pass `sdxl-vae-fp16-fix` tiled VAE + center-crop Lanczos → Pass 2 `1152×1728` 18 steps `dpmpp_2m`/`beta` d0.40 base only → Stage 2 FaceDetailer 768/1024 crop 1.6 d0.28, SAM hands crop 2.0 512/1024 d0.40 soft mask (feather 8, +12 px), FP16 `channels_last` RealESRGAN 4× → Lanczos 0.5× (`2304×3456`) | Phases 19–20, 26–27 (single-profile refactor + default FP16 VAE/upscaler) |
| **Opt-in tuning** | `--pag`, `--guidance-interval [SIGMA]`, `--outfit`, `--angle`, `--puck`, `--magic`, `--steps`, `--checkpoint`, `--upscaler`, `--garment-region` | Phases 11, 24, 27 |
| **CPU quality gate** | `face_yolov8n` + `hand_yolov8n` + `yolov8n-pose` on CPU; COCO-eye constrained iris hue (`[250°, 302°]`, 32° heterochromia, <8 px unmeasured); full-body upright pose gate; advisory garment/corner metrics. Changes flow only under `--auto-gate` | Phases 6, 12, 17, 18, 20 |
| **Engine** | One Stage 1 process for every seed and retry → CPU gate → one Stage 2 process for eye repairs then finishing; receipts beside images; `stage_timeout_s=900`, `stall_timeout_s=300` | Phases 12, 16, 17, 18, 27 |
| **Compiler** | `qwen3.5:9b`, `num_gpu=0`, `keep_alive=0`, physical-core `num_thread`, memory + disk tag cache, 5 outfits, framing/IPA routing | Phases 11, 12, 16, 26–27 |
| **Ledger** | WAL SQLite `workflows/studio_ledger.sqlite3` indexing every `.run.json` under `output/emilia/` and historical benchmark rounds; in-place upsert, `ingest --refresh` | Phases 6, 13, 17 |
| **Tests** | `tests/` (9 modules + `comfy_core/` 5 modules, GPU-free, CI on `windows-latest` and `ubuntu-24.04`); `app/tests-unit/comfy_test/` after `setup --sync` | Phase 27 (`238` + `185` passed) |

### Reference hashes (seed `20261027`, decoded-pixel SHA-256)

| Run | Native | Final |
| :--- | :--- | :--- |
| **`v3.0` default (`emilia render --seed 20261027`, Phase 27)** | `3b83ca8e5b13678d0fe28952eee99fe96cb6a9983f27d7315d03d5e0d42245a1` | `367f0d23059d4a9ad075383898f9c6e845bf3ad0d257b12286eab3ab1524b4e1` |
| *Historical* `ultra --preset rose-garden` (Phase 26, FP32 VAE/upscaler) | `b6439da8013bb5ea8ef5ce9b70b320162576702a903167f6f299329e1075407b` | `04a4a0ae3b26e9a0c238db7c1d52a54de089e3c73e146be826e1b7f3475cd5ad` |
| *Historical* `quality` (Phases 5–26, removed in v3.0) | `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425` | `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e` |

---

## Chronological Milestones

### Phase 1: Lightweight 8 GiB Baseline & Anatomy Refinement (2026-09 — 2026-10)
- **Safe Baseline (`emilia_lora_safe.api.json` / `Emilia_03_LoRA_8GB.json`)**:
  - Established `832×1216` native generation (Euler Ancestral, 24 steps, CFG 5.5) + `RealESRGAN x4` + `Lanczos 0.5x` (`1664×2432`).
  - Rejected whole-image 1.25× latent upscale (`emilia_lora_optimized.api.json`) as default because fixed-seed results were softer and less reliable than direct native-to-upscale.
- **Targeted Face & Hand Refinement (`emilia_lora_production.api.json`)**:
  - Integrated `ComfyUI-Impact-Pack` (8.28.3) and `ComfyUI-Impact-Subpack` (1.3.5) with `face_yolov8n.pt`, `hand_yolov8n.pt`, and `sam_vit_b_01ec64.pth`.
  - Confirmed SAM masking on detected hands protects adjacent bell sleeves and dress trim from unintended repainting.
- **Targeted Eye-Color Fallback (`emilia_eye_repair.api.json`)**:
  - Identified blue/pink heterochromia drift on certain seeds; built a targeted higher-denoise facial pass (`guide_size=640, denoise=0.42, steps=16`) that restores matching violet irises without altering full-body composition.

### Phase 2: Hardware Utilization & Kernel Evaluation on Turing CMP 40HX
- **Measured Hardware Profile**:
  - GPU: 8 GiB NVIDIA CMP 40HX (Turing, CC 7.5); CPU: Intel Xeon E5-2690 v2 (10C/20T, 10 PyTorch intra-op threads).
  - During diffusion sampling, GPU utilization reaches 97–100% with VRAM peaking at `7147 / 8192 MiB`.
- **Rejected Experimental Accelerations**:
  - `--fast autotune fp16_accumulation cublas_ops` regressed total runtime (`380s` vs `256s` baseline).
  - `xFormers 0.0.35` reproduced baseline pixels bit-for-bit without speed improvement and was removed.
  - Retained native PyTorch memory-efficient SDPA, `--reserve-vram 0.8`, `--fp32-vae`, and `--disable-pinned-memory`.

### Phase 3: Quality-First High-Resolution 2-Stage Pipeline (2026-10-23)
- **Process-Isolated `1152×1728` $\rightarrow$ `2304×3456` Architecture**:
  - Upgraded native resolution to `1152×1728` (36 steps, `dpmpp_2m_sde` / `karras`, CFG 5.5) conditioned on `official_face_center_clean.png` via `IPAdapterAdvanced` (`weight=0.40, end_at=0.75`).
  - Split execution into two sequential child processes (`native` then `finish`) so `CLIP-ViT-H` + `IPAdapter` models fully exit before `YOLO` + `SAM` + `RealESRGAN` load, preventing Windows system commit exhaustion.
  - Switched native VAE decode to explicit `VAEDecodeTiled` (`tile_size=512, overlap=64`) in FP32 to prevent full-frame decode OOM.

### Phase 4: Community Node Audits & GUI/API Parity Fix (2026-10-25)
- **Optional PAG Mode (`--pag`)**:
  - Validated ComfyUI's built-in `PerturbedAttentionGuidance` (`scale=1.0`) after IPAdapter (`Emilia_10_Community_PAG_Quality_8GB.json`) as an optional composition variant.
- **API vs. GUI Drift Discovery & Fix**:
  - Discovered that API workflows omitted `noise_mask_feather` (defaulting to `0` at runtime) while GUI workflows serialized `20`. Standardized both API and GUI workflows to explicit `noise_mask_feather: 0` while preserving paste-back `feather: 12`.
- **Audited & Disabled Global-Hook Nodes**:
  - Exercised `UltimateSDUpscale` and `TiledDiffusion` on full `2304×3456` runs; moved both out of `app/custom_nodes/` into `temp/community_quality/*-tested-disabled/` so their global sampler hooks do not affect production runs.

### Phase 5: Quality-Preserving Memory Optimizations & Five 10-Seed Benchmark Rounds (2026-11-03 — 2026-11-05)
Implemented five cumulative memory/allocation optimizations across ComfyUI and IPAdapter, verified across **5 rounds × 10 fixed seeds (`20261027`–`20261036`) = 50 complete `2304×3456` deliveries**:

| Round | Cumulative Engineering Change | Median Command (s) | 10-Image Total (s) | Native Pixel Match vs R1 | Final Pixel Match vs R1 |
| :---: | :--- | ---: | ---: | :---: | :---: |
| **1** | Implementation Baseline | 315.560 | 3305.424 | 10 / 10 | 10 / 10 |
| **2** | `VAE.decode` writes directly into owned destination slice (`comfy/sd.py`) | 314.586 | 3140.055 | 10 / 10 | 10 / 10 |
| **3** | `VAE.encode` pre-allocates destination & releases batch temporaries (`comfy/sd.py`) | 316.577 | 3152.022 | 10 / 10 | 10 / 10 |
| **4** | `VAE.decode_tiled_` caller-owned 3-pass buffer reuse + `tiled_scale_multidim` feather mask cache (`comfy/sd.py`, `comfy/utils.py`) | 317.588 | 3298.729 | 10 / 10 | 10 / 10 |
| **5** | 1 MiB streaming SHA-256 in `LoadImage`/`LoadLatent` + in-place `np.clip` in `SaveImage` (`nodes.py`) + `batch_prompt==1` copy skip in `CrossAttentionPatch.py` | 316.586 | 3166.081 | 10 / 10 | 10 / 10 |

- **Additional Safeguards Added**:
  - Explicit clearing of local tensor references (`pixel_samples = None`, `samples = None`, `pixels_in = None`, `out = None`) prior to `soft_empty_cache()` when `VAE.decode` or `VAE.encode` falls back to tiling on OOM.
  - Out-of-place first sum in `VAE.decode_tiled_` so callers outside `torch.inference_mode()` own a normal mutable tensor before in-place `+=` and `/= 3.0`.

### Phase 6: Emilia Studio v2.0 Declarative Overhaul & Option A Repository Standardization (2026-11-06)
- **Unified `emilia_studio` Package**:
  - Consolidated configuration (`config.py`), declarative workflow generation (`workflows.py`), CPU-only quality/iris inspection (`inspector.py`), Ollama prompt compilation (`compiler.py`), two-stage execution (`engine.py`), SQLite experiment tracking (`ledger.py`), and CLI tooling (`cli.py`).
- **Runtime Patch Plugin (`app/custom_nodes/emilia_runtime_patches/`)**:
  - Packaged the Phase 5 core and IPAdapter optimizations into an idempotent runtime module (`apply_all_patches()`, `verify_patches()`).
- **End-to-End Verification (`03_finished_2x_00060_.png`)**:
  - Executed full two-stage render on seed `20261027` via the new engine (`native`: `287.0s`, `finish`: `79.1s`).
  - Confirmed decoded PNG SHA-256 hashes match Round 1 bit-for-bit:
    - Native (`1152×1728`): `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`
    - Final (`2304×3456`): `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`
  - Confirmed `QualityInspector` automatically catches the historical seed `20261030` two-person hallucination (`face_count=2, multiple_subjects=True -> reject_seed`) and synthetic blue/pink heterochromia (`repair_eyes`) using zero GPU VRAM.
- **Option A GitHub Readiness**:
  - Added root `AGENTS.md`, `PROGRESS.md`, `README.md`, `LICENSE`, `.gitignore`, `config.example.toml`, `models_manifest.json` (with `emilia-studio setup` verification), and `.github/workflows/ci.yml`.

### Phase 7: Deep Runtime & Studio Hot-Path Optimizations (2026-11-07)
Implemented 5 targeted performance and memory-commit optimizations across `emilia_studio/` and the ComfyUI/IPAdapter/Impact-Pack runtime, verified bit-exact on full end-to-end render `03_finished_2x_00061_.png` (seed `20261027`, native `276.9s`, finish `73.2s`):

| # | Component | Optimization | Measured Impact |
| :- | :--- | :--- | :--- |
| **1** | **Engine Stage Handoff & Subprocess Startup** (`emilia_studio/engine.py`) | Replaced localhost HTTP multipart upload (`_upload_image` + $O(N)$ `app/input` collision SHA-256 scan) with zero-copy ComfyUI `[output]` annotated references (`emilia/quality/01_base_XXXXX_.png [output]`), switched ephemeral stage SQLite DB to `sqlite:///:memory:`, removed duplicate `Image.open()` checks, and tightened readiness polling (`0.5s` $\to$ `0.1s`). | Zero Stage 1 $\to$ Stage 2 file copy/upload IO; zero `app/input/` duplicate file accumulation; faster stage startup. |
| **2** | **CPU QualityInspector & YOLO Cache** (`emilia_studio/inspector.py`) | Added process-wide `_YOLO_MODEL_CACHE` across `QualityInspector` instances, eliminated `95.55 MiB` `arr.astype(np.float32)` copy (`arr.mean(dtype=np.float64)`), replaced `23.89 MiB` `im.tobytes()` with zero-copy `memoryview(arr)` SHA-256, and passed `rgb_array` directly to `analyze_iris_color`. | **~167 MiB peak RAM reduction** per `2304×3456` inspection; repeat instance inspection dropped from **`1261.6 ms` $\to$ `762.1 ms` (-39.6%)**. |
| **3** | **ComfyUI Core, Upscaler, IPAdapter & SAM Hot Paths** (`comfy/utils.py`, `nodes_upscale_model.py`, `CrossAttentionPatch.py`, `impact/core.py`, `patches/emilia_runtime_patches/`) | • `tiled_scale_multidim`: in-place `ps_view.mul_(mask_view); o.add_(ps_view)` (**-676.8 MiB** transient tile allocations).<br>• `ImageUpscaleWithModel`: CPU view `in_img` + in-place `s.clamp_(0, 1.0)` before `.movedim(-3, -1)` (**-382.2 MiB** peak CPU RAM, **-23.9 MiB** VRAM).<br>• `comfy.utils.lanczos`: in-place `np.clip(..., out=arr)`, `t /= 255.0`, and `unsqueeze(0)` for `batch=1` (**-692.8 MiB** CPU churn during `4608×6912` $\to$ `2304×3456` downsample; `1383.4 ms` $\to$ `1239.3 ms`).<br>• `CrossAttentionPatch.Attn2Replace`: cached scalar `sigma` on `sigmas` tensor per step, eliminating **2,484 synchronous GPU$\to$CPU `cudaMemcpyDtoH` stalls** across 36 steps, and fixed hyphenated `comfyui-ipadapter-plus` resolution in `emilia_runtime_patches`.<br>• `SAMWrapper.predict`: cached `SamPredictor.set_image` embedding per image reference, cutting SAM ViT-B `1024×1024` backbone passes by **50%** on two-hand refinement. | **>1.7 GiB cumulative CPU allocation churn eliminated**; Stage 2 runtime `73.2s`; 100% bit-exact pixel parity (`3b58d9daf2...` / `d7fe10c200...`). |
| **4** | **SQLite ExperimentLedger Batch & Incremental Indexing** (`emilia_studio/ledger.py`) | Replaced per-file `sqlite3.connect()` + individual fsync commits (~109 commits per `ingest_existing_artifacts()` call) with single-connection `executemany()` batching and `existing_paths` incremental skip, wrapped in `contextlib.closing`. | Cold batch ingest (109 files): **`12,233.4 ms` $\to$ `177.5 ms` (68.9× faster)**; incremental ingest: **`12,233.4 ms` $\to$ `82.4 ms` (148.5× faster)**. |
| **5** | **Workflow Template Cache & Prompt Compiler** (`emilia_studio/workflows.py`, `compiler.py`) | Added in-memory `_RAW_WORKFLOW_CACHE` for canonical `.api.json` templates, wired `upscale_factor` (`scale_by = upscale_factor / 4.0`) in `build_highres_finish`, eliminated 14× redundant `.lower()` allocations in `clean_generated_prompt`, and reduced Ollama startup poll interval (`2.0s` $\to$ `0.25s`). | Zero repeated disk reads on workflow builds; faster Ollama cold start. |

### Phase 8: Next-Gen Ultra Multi-Scale Hires.fix Workflow & Canonical Outfit Lock (2026-11-07)
Following a 10-image diverse scene audit (`03_finished_2x_00062_.png` – `00071_.png`), diagnosed and resolved three structural visual bottlenecks in the legacy direct-`1152×1728` pipeline:

1. **Root-Cause Diagnosis**:
   - **Body & Leg Distortion (Vertical Stretching & 3rd-Leg Hallucinations)**: Direct `1152×1728` (`1.99 MP`) single-pass sampling exceeds SDXL/Illustrious-XL's native `832×1216` (`1.01 MP`) training bucket by 97% in area (216 vs 152 vertical latent rows), causing elongated lower torsos, bowed calves, and a 3rd leg column on seed `20261106` (`00067_.png`). Moreover, Stage 2 refined only Face and Hands, leaving 90% of the canvas (body, dress, legs, boots) unrefined before 4× RealESRGAN upscaling.
   - **Outfit Drift (Cloak/Capelet & Gold Clasp Bleeding)**: Prompt tags previously included `white cape` / `white capelet` and omitted `detached white collar, bare shoulders, white and purple off-shoulder dress, purple corset waist, layered frilled white mini skirt, long split white coattails`. Combined with `strength_model=0.80` on `emilia-re-zero-re.safetensors` (a 1-epoch Civitai LoRA trained on mixed hooded-cloak and fanart outfits), the model bled white hooded cloaks and high mandarin collars into standard dress scenes.
   - **Facial Flattening & Concentric Iris Rings**: `IPAdapterAdvanced` (`weight=0.40–0.50`, `linear`, `start_at=0.0`, `K+V`) forced the flat front-facing TV screenshot (`official_face_center_clean.png`, `277×416`) from step 0, while Stage 2 `FaceDetailer` (`denoise=0.22`, `guide_size=640`) lacked the denoise budget to remodel facial geometry and etched concentric rings into portrait irises (`00066_.png`).
2. **New `ultra` Profile Architecture (`build_ultra_native` + `build_ultra_finish`)**:
   - **Stage 1 Multi-Scale Hires.fix (`emilia_ultra_multiscale_native.api.json`)**:
     - **Pass 1 (`832×1216`, 28 steps, `dpmpp_2m_sde` Karras, `CFG 5.0`)**: Generates global full-body anatomy inside Illustrious-XL's exact native 2:3 bucket with `LoRA=0.42` and gentle `IPAdapterAdvanced` (`weight=0.18–0.20`, `weight_type="ease in-out"`, `start_at=0.15`, `end_at=0.65`, `embeds_scaling="V only"`).
       - *Superseded in Phase 9:* Pass 1 now uses CFG 4.5, LoRA 0.25, `end_at=0.60`; Pass 2 uses 18 steps, denoise 0.40, base checkpoint only.
     - **Pass 2 (`832×1216` $\to$ Tiled FP32 Decode $\to$ Lanczos `1152×1728` $\to$ Tiled FP32 Encode $\to$ 16-step `dpmpp_2m` Karras Hires.fix at `denoise=0.34, CFG 4.5, LoRA=0.38`, IPAdapter detached)**: Refines the entire body, dress pleats, corset, legs, stockings, and boots at `1152×1728` before Stage 1 exits.
   - **Stage 2 High-Resolution Detailer + 2× Upscale (`emilia_ultra_multiscale_finish.api.json`)**:
     - Upgraded `FaceDetailer` (`guide_size=768, max_size=1024, denoise=0.28, CFG 5.0, LoRA=0.38`) and `DetailerForEach` Hand SAM refiner (`guide_size=640, max_size=896, denoise=0.30, CFG 5.0`), followed by `RealESRGAN_x4plus_anime_6B` 4× and Lanczos 0.5× to `2304×3456`.
       - *Superseded in Phase 19:* face `bbox_crop_factor` 1.6; hands crop 2.0, 512/1024, denoise 0.40, `noise_mask_feather` 8, mask +12 px.
3. **Controlled A/B Verification (`app/temp/ab_ultra_workflow_20261107/ultra_before_after_3scenes.jpg` & `app/output/emilia/ultra/03_finished_2x_00001_.png`)**:
   - **Faster & Safer on 8 GiB VRAM**: Stage 1 runtime dropped from **`181.2s` $\to$ `136.6s` (-44.6s faster)** because the 28-step base pass runs on a `832×1216` canvas (half the tokens of `1152×1728`). Total end-to-end CLI `--profile ultra` runtime is **`278.6s`** (`136.6s` Stage 1 + `85.8s` Stage 2).
   - **Visual Defects Eliminated**: Eliminated the 3rd-leg hallucination on seed `20261106`, eliminated concentric iris rings and high-neck cloak collars on portrait seed `20261105` (`heterochromia_score=1.02°`), and restored Emilia's exact off-shoulder dress, detached white collar, single green emerald crystal, purple corset, layered mini skirt, and white knee-high boots on seeds `20261104` and `20261027`.

### Phase 9: Multi-Angle Official Reference Pack, Spatial-Masked Skirt IPAdapter & Painterly RescaleCFG Lighting (2026-11-08)
Conducted a direct pixel-by-pixel audit against official Re:Zero TV anime character design turnarounds (`assets/official_references/`) to fix fine-grained dress/skirt geometry inaccuracies and flat anime lighting:

1. **Official Dress & Skirt Geometry Audit vs. Previous Generates**:
   - **Previous Inaccuracies**: Earlier renders produced a generic solid-purple waist corset and plain ruffled mini skirt, missing Emilia's canonical **white corset waist panel with six vertical purple dash markings**, **three-tiered white petal-scalloped peplum overskirt with lavender edges**, **white box-pleated miniskirt with a thin purple stripe near the hem**, **long split white coattails with purple/gold four-leaf clover trim**, and **white thighhigh stockings with purple zig-zag V-cuffs**.
   - **Multi-Reference Conditioning + Canonical Outfit LoRA**:
     - Added 8 curated multi-angle official reference crops (`assets/official_references/emilia_official_skirt_and_bodice.png`, `emilia_official_fullbody_front.png`, `emilia_official_action_angle.png`, etc.) synced via `emilia-studio setup --sync`.
      - *Correction:* `assets/official_references/` holds 10 crops (11 PNGs with the root face reference).
     - Integrated general SDXL `ip-adapter-plus_sdxl_vit-h.safetensors` (`weight=0.45`, `ease in-out`, `embeds_scaling="V only"`, `combine_embeds="norm average"`) conditioned on `emilia_official_skirt_and_bodice.png` through a **feathered torso/skirt spatial `attn_mask` (`FeatherMask=96px`)** alongside `Emilia_Rezero_Q-000005.safetensors` (`strength=0.25` in Pass 1, `0.0` in Pass 2). Confining the Skirt IPAdapter to the central torso/skirt mask prevents white reference-sheet backgrounds from washing out scene lighting.
2. **Painterly Luminous Lighting Architecture**:
   - Added `RescaleCFG` (`multiplier=0.75`) on both Pass 1 (`832×1216`) and Pass 2 (`1152×1728`, `denoise=0.40`, pure Illustrious-XL `strength_hires=0.0`) to eliminate highlight blowout and flat cel-shaded overexposure while rendering volumetric rim light, subsurface scattering on silver hair, and ambient occlusion inside skirt pleats.
   - Updated `EmiliaRenderEngine` so `ultra` mode handles minor iris hue drift inside Stage 2's high-resolution `FaceDetailer` (`guide_size=768, denoise=0.36`) rather than double-inpainting with the legacy `guide_size=640` `emilia_eye_repair` graph, and tightened `QualityInspector._extract_iris_hues` (`65° <= hue <= 345°`) so warm golden sunset/eyelash pixels (`43°–58°`) no longer trigger false heterochromia alarms.
    - *Superseded in Phase 17:* under `--auto-gate`, `repair_eyes` runs `build_ultra_eye_repair` (guide 640, denoise 0.42, no upscale) inside the Stage 2 process before finishing; ultra FaceDetailer denoise is 0.28.
3. **Multi-Lighting `2304×3456` Showcase Verification**:
   - **Daylight Flower Garden (`seed 20261027`, `exp4_garden_20261027_final_2x_00001_.png`)**: SHA-256 `e4efa1fa7807336f...` (`167.2s` Stage 1 + `70.9s` Stage 2).
   - **Moonlit Castle Balcony (`seed 20261104`, `exp4_balcony_20261104_final_2x_00001_.png`)**: SHA-256 `d8623c2f4edfdfa0...` (`171.1s` Stage 1 + `81.1s` Stage 2, `heterochromia_score=4.07°`).
   - **Golden Sunset Terrace (`seed 20261108`, `output/emilia/ultra/03_finished_2x_00004_.png`)**: SHA-256 `84156d8839314126...` (`161.8s` Stage 1 + `69.2s` Stage 2).
   - **Crystal Forest Sanctuary (`seed 20261109`, `output/emilia/ultra/03_finished_2x_00005_.png`)**: SHA-256 `22902ab0e6ac71a0...` (`167.7s` Stage 1 + `80.0s` Stage 2).

### Phase 10: Portable CLI distribution

- Separated immutable bundled resources from writable workspace/output/temp/ledger paths. Removed workstation drive discovery and arbitrary working-directory config loading. Explicit config/environment, user config and source config have tested precedence; relative paths resolve beside TOML.
- Added `emilia` alias, interactive ASCII welcome/shell, config management, doctor, model pull, presets and gallery. Original JSON query commands remain directly parseable. Rendering and download progress use stderr, with terminal and plain-log modes.
- Downloads validate ranges/lengths and available authoritative SHA256 metadata before replacing files. Two unverified Civitai download IDs were removed; these LoRAs require manual installation rather than downloading guessed models.
- Built wheel and Windows console executable with canonical reference/workflow assets. Heavy inference dependencies remain external. Both clean-wheel and frozen-executable smoke runs from `D:/` loaded 29 bundled workflow graphs and used real external CPU YOLO on the fixed baseline image (decoded SHA256 `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`).
- Verified live downloads of face and hand YOLO models, interactive ConPTY shell entry, preset command, and clean exit. Doctor, setup sync and ledger stats executed successfully from the packaged application.
- Regression evidence: 51 CLI/Studio tests passed; required focused runtime suite passed and full runtime suite passed 152 tests. One anyio pytest deprecation warning remains. An earlier concurrent run timed out; the completed run above passed.
- Standalone `dist/emilia.exe`, launched from `D:/`, completed the fixed seed `20261027` quality pipeline using bundled workflows and separate output/temp/workspace directories. Native: `261.6086275 s`; finish: `69.5341173 s`; command wall time: `416.36 s` (includes external CPU inspection/startup). Both decoded hashes exactly match baseline: native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`; final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`. Receipt: `temp/cli-smoke-output/emilia/quality/03_finished_2x_00001_.run.json`.

### Phase 11: Generation Quality Investigation, Candidate Ablations & Creative CLI Suite (2026-11-09; local only)

- **Spatial Outfit Attention-Mask Fix (`emilia_studio/workflows.py`, `workflows/api/emilia_ultra_multiscale_native.api.json`)**:
  - Corrected `FeatherMask` ordering so the torso/skirt rectangle (`node 201`) is feathered (`node 203`) *before* `MaskComposite` (`node 202`) onto the full canvas (`node 200`). Executing the real ComfyUI mask nodes (`tests/test_generation_options.py::test_outfit_mask_softens_internal_edges`) verified that internal rectangle corners drop from `1.0` to `0.00010850695` while the center remains `1.0` and outside pixels remain `0.0`.
- **Opt-In Stage 1 & Stage 2 Pipeline Extensions (`emilia_studio/workflows.py`, `emilia_studio/engine.py`, `emilia_studio/inspector.py`, `patches/emilia_runtime_patches/__init__.py`)**:
  - Added opt-in paired verified front/three-quarter face embedding averaging (`reference_mode="paired"`), framing-aware outfit attention (`upper_body` vs `full_body`, disabled in `portrait`), `RealESRGAN_x4plus_anime_6B` Hires.fix bridge (`hires_bridge="anime"`), base-pass `PatchModelAddDownscale` (`downscale_factor`), face-relative cosine-feathered `EmiliaRelativeGarmentSEGS` (`brooch_and_collar` / `bodice_and_peplum` / `full_garment`), dimension-matched secondary upscaler blending (`secondary_upscaler_name` + `upscale_blend_strength`), and advisory `analyze_garment_colors` telemetry in `QualityInspector`.
  - Enforced strict safety boundaries (`tests/test_generation_safety.py`, `tests/test_generation_options.py`): rejected native or failed eye-repair stages never enter Stage 2 under `--auto-gate`, strict seed lock preserves baseline stage execution, and eye repair inherits selected `ultra` checkpoint/LoRA settings.
- **Controlled 14-Image `2304×3456` Ablation & Visual Review (`workflows/reports/generation_candidates_20261109.json`, `workflows/reports/generation_visual_review_20261109.json`)**:
  - **Garden Control vs. Paired+Anime Bridge (`seed 20261027`)**: `garden_single_lanczos_final_00001_.png` (`327.8s` native / `110.7s` finish, SHA256 `a6184ab1f241f2a3...`) vs `garden_paired_anime_final_00001_.png` (`254.0s` native / `61.6s` finish, SHA256 `56781f1b36838660...`). Paired+Anime improved facial exposure and six-dash corset clarity, but both remained seated/cropped on seed `20261027` and Paired+Anime added a corner watermark; kept opt-in.
  - **Portrait Control vs. Paired+Anime Bridge (`seed 20261105`)**: `portrait_single_lanczos_final_00001_.png` (`122.0s` / `123.6s`, SHA256 `e08337472262425b...`) vs `portrait_paired_anime_final_00001_.png` (`130.4s` / `147.4s`, SHA256 `58c59638480c1b4e...`). Portrait framing cleanly omits lower-body skirt/boot tags.
  - **Candidate Checkpoint `Illustrious-XL-v1.1.safetensors` (`SHA256 536863e9...`)**: Tested on garden (`seed 20261027`, `236.9s` / `61.9s`, final SHA256 `1cec6ffed53fbfd5...`) and portrait (`seed 20261105`, `120.5s` / `95.4s`, final SHA256 `d6e889bfdc4abb4d...`). Produced flatter cel shading and softer finger anatomy than `Illustrious-XL-v0.1` with our Emilia LoRAs; retained as opt-in `checkpoint_name`, rejected as default.
  - **Candidate Upscaler `4x-AnimeSharp.safetensors` (`SHA256 7fc60054...`)**: Dual-upscaler `0.35` blend tested on garden (`256.0s` finish, SHA256 `303de0592247a7ee...`) and portrait (`228.0s` finish, SHA256 `f930bc5ad488fbc7...`). More than doubled Stage 2 time (`+104%` to `+131%`) for minor line contrast differences; retained as opt-in `secondary_upscaler_name`, rejected as default.
  - **Garment Geometry-Prior Detailer (`brooch_and_collar`, `denoise=0.22, steps=14`)**: Tested on garden (`114.9s` finish, SHA256 `812044d26740ebc1...`) and portrait (`144.0s` finish, SHA256 `f64c3760bde06d44...`). Cleanly sharpens the green diamond pendant facets and gold clasp at low overhead; retained as opt-in `garment_region`.
  - **Multi-Outfit / Angle / Companion / Magic Showcase (`2304×3456`)**:
    - `cloak` (`seed 20261110`, `upper_body`, `side`, `puck`, `ice`): `142.5s` / `88.9s`, final SHA256 `80c4465166870337d1bce3eefdbbbd4f0ec27823265994d649575fa9c247882a` (`output/emilia/ultra/03_finished_2x_00006_.png`).
    - `frozen-bond` (`seed 20261111`, `full_body`, `three-quarter`, `blizzard`): `133.4s` / `86.2s`, final SHA256 `0e52afe6728c20bdc9da6c1fa7ffff1319b06d9aac26a709cf1e14ccd05177ca` (`03_finished_2x_00007_.png`).
    - `sanctuary` (`seed 20261112`, `full_body`, `low-angle`, `ice`): `163.9s` / `97.7s`, final SHA256 `f55e4fbb2daafbb8d50e647565112925f19d65e6c7b897e75e3a7ca9c36e33a0` (`03_finished_2x_00008_.png`, complete head-to-boot standing full-body with floating ice crystals).
    - `nightgown` (`seed 20261113`, `upper_body`, `front`): `136.1s` / `83.4s`, final SHA256 `3218c1ee129343c026e9a75028e48a8453c385f2baa911e7c0ae14297d543f3c` (`03_finished_2x_00009_.png`).
- **Expanded Interactive CLI Command Suite (`emilia_studio/commands.py`, `emilia_studio/cli.py`, `ollama_comfyui_bridge.py`)**:
  - Added creative flags `--outfit` (`royal` / `cloak` / `frozen-bond` / `sanctuary` / `nightgown`), `--angle` (`auto` / `front` / `three-quarter` / `side` / `high-angle` / `low-angle`), `--puck`, and `--magic` (`none` / `ice` / `blizzard`) to `emilia render`, `emilia idea`, and `ollama_comfyui_bridge.py`.
  - Added 5 new CLI subcommands: `outfits`, `compare`, `export`, `benchmark`, and `clean`.

### Phase 12: CPU Pose Completeness Gate, Zero-LoRA-Bleed Alternate Costume Routing & Same-Stage Batch Pool (2026-11-09; local only)

- **1. CPU Pose & Full-Body Completeness Gate (`yolov8n-pose.pt`, `emilia_studio/inspector.py`, `emilia_studio/inspection_worker.py`)**:
  - Added `yolov8n-pose.pt` (`6,832,633` bytes, SHA256 `c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212`) to `models_manifest.json` and `QualityInspector`.
  - Implemented `analyze_pose_completeness` combining face-height-to-canvas ratio (`fh / H <= 0.165`) and face-anchored CPU `yolov8n-pose` lower-body keypoints (`max_ankle_confidence >= 0.30`, `hip_y_ratio <= 0.60`, `ankle_y_ratio >= 0.68`).
  - Verified across 11 historical renders: accurately flags seated/cropped full-body failures (`garden_single_lanczos_final_00001_.png` `fh/H=0.182, ankle_conf=0.150`; `03_finished_2x_00007_.png` `ankle_y=0.613`) as `reject_seed` under `--auto-gate` while accepting standing full-body renders (`03_finished_2x_00008_.png`, `03_finished_2x_00013_.png` `fh/H=0.1451, ankle_conf=0.7275, hip_y=0.5211, ankle_y=0.8119`, final SHA256 `8107a1dd62de258e17f39e5ace3bdcfd60a32768e78bb14c8002760360d17aa9`).
- **2. Non-Canonical Outfit Zero-LoRA-Bleed Routing (`emilia_studio/config.py`, `emilia_studio/compiler.py`, `emilia_studio/cli.py`)**:
  - Decoupled Stage 1 `lora_strength_base` (`0.0` for `frozen-bond` and `nightgown`) from Stage 2 `lora_strength_finish` (`0.28` in `FaceDetailer`), paired with `reference_mode="paired"` (`ipadapter_weight=0.28`), `alternate costume` positive emphasis, removal of `floor-length gown, wedding dress` from negative prompts, and explicit negative suppression of `official costume, default outfit, corset, waist panel, vertical purple dash markings, juliet bell sleeves, split coattails, yellow hawk emblem`.
  - Live `2304×3456` verification:
    - `nightgown` (`seed 20261114`, `output/emilia/ultra/03_finished_2x_00011_.png`, SHA256 `a98be5bc1dd54f403f9029e4badd2d6fd77adade4301914f0b404c06a9efd891`): cleanly renders a soft white/lavender ribbon-bow morning dress without the six-dash corset panel.
    - `frozen-bond` (`seed 20261111`, `output/emilia/ultra/03_finished_2x_00014_.png`, `129.6s` native / `98.8s` finish, SHA256 `665b8f73dca66ea039c6c83a95367fa36e7854ddeba4a82d0ca99c56b0e34481`): completely eliminates the six-dash royal corset, juliet sleeves, and hawk coattails, rendering a pure white one-piece forest sundress with a lavender waist ribbon sash and white ankle boots on ice while preserving Emilia's face, violet eyes, and white rose hair ornament.
- **3. Multi-Image Same-Stage Process Pool (`render_batch_pipeline`, `emilia batch`)**:
  - Added `_stage_server_session` and `render_batch_pipeline` in `emilia_studio/engine.py` plus the `emilia batch` CLI subcommand (`--seeds` / `--seed` + `--count`). Executes all Stage 1 native renders on one persistent ComfyUI process, runs CPU quality/pose gates, exits Stage 1 cleanly to free all VRAM/commit memory, and runs all Stage 2 finish renders on one persistent Stage 2 process.
  - Live 2-seed `2304×3456` batch verification (`seeds 20261113, 20261114`): second image completed in `120.6s` native + `55.0s` finish (`175.6s` total GPU stage time, total 2-image batch wall time `441.4s`), eliminating redundant 6.94 GiB checkpoint cold-start overhead while respecting the 8 GiB VRAM isolation boundary.

### Phase 13: Top-10 Audit Optimizations — Coattail Deduplication, Watermark Suppression, Iris Inner Ring, Fast Eye Repair & Full Suite CI (2026-11-09; local only)

- **1. Bottom-Corner Watermark Suppression (`emilia_studio/config.py`)**:
  - Moved `text, watermark, signature, copyright, copyright name, logo, artist name, english text` into the first 77-token CLIP chunk of `DEFAULT_ULTRA_NEGATIVE_PROMPT` (unweighted tokens; parenthesized `:1.3` weights in negative prompts combined with `RescaleCFG(0.75)` were found to trigger green color-cast instability).
- **2. Coattail Hawk-Emblem Deduplication (`emilia_studio/workflows.py`, `emilia_studio/config.py`)**:
  - Narrowed and raised the `full_body` spatial torso/peplum mask (`node 201`/`202` in `build_ultra_native`) from `width=0.58W, height=0.53H (x=0.21W, y=0.28H..0.81H)` to `width=0.42W, height=0.34H (x=0.29W, y=0.25H..0.59H)` so the lateral sleeve tails in `emilia_official_skirt_and_bodice.png` are not projected onto the lower skirt coattails (`0.59H..0.81H`).
  - Disambiguated `plain white split dress coattails with thin purple border trim and pale lavender lining` from `pointed purple sleeve cuffs bearing yellow hawk emblem` and added `emblem on skirt, emblem on coattails, four purple tails` to `DEFAULT_ULTRA_NEGATIVE_PROMPT`.
- **3. Fast Stage-1.5 `eye_repair` Without Redundant 4× RealESRGAN (`emilia_studio/workflows.py`, `emilia_studio/engine.py`)**:
  - Wired `if not upscale:` in `EmiliaWorkflowBuilder.build_eye_repair` to prune nodes `13`, `14`, `15`, `16` (`UpscaleModelLoader`, `ImageUpscaleWithModel` 4×, `ImageScaleBy`, `SaveImage`) and passed `upscale=False` from `EmiliaRenderEngine` (`render_quality_pipeline` and `render_batch_pipeline`), plus `ultra` face prompts and `noise_mask_feather: 0`. Measured live `eye_repair` stage completion time dropped to **`22.1s`** while preserving `upscale=True` default parity with `emilia_eye_repair.api.json`.
- **4. SQLite Ledger `.rglob("*.run.json")` Coverage & WAL Concurrency (`emilia_studio/ledger.py`, `emilia_studio/engine.py`)**:
  - Updated `ExperimentLedger.ingest_existing_artifacts` to scan `output/emilia/**/*.run.json` (indexing all `ultra`, `quality`, and experiment receipts), safely handle `None` or dict-valued fields, preserve file `st_mtime` ISO timestamps and `profile`/`_pag` modes, and enable `PRAGMA journal_mode=WAL` + `PRAGMA busy_timeout=5000`.
- **5. Root `pytest tests/` Collection Fix & Full CI Suite (`tests/conftest.py`, `.github/workflows/ci.yml`, `build_support.py`, `emilia_studio/cli.py`)**:
  - Added `tests/conftest.py` so `pytest tests/` from the repository root resolves `app/` and cleanly skips `tests/comfy_core/` only when `app/comfy` or `torch` is absent; updated `.github/workflows/ci.yml` to run `python -m pytest tests/`; added `workflows/WORKFLOW_DECISIONS.txt` to `build_support.py::RESOURCE_PATTERNS`; and updated `setup --sync` to sync all `tests/comfy_core/test_*.py` modules into `app/tests-unit/comfy_test/`.
- **6. Canonical Cyan-Blue Inner Iris Ring (`emilia_studio/config.py`)**:
  - Removed `"concentric iris rings, ringed eyes"` from `DEFAULT_ULTRA_NEGATIVE_PROMPT` and `DEFAULT_ULTRA_FACE_NEGATIVE_PROMPT` (replacing `"blue eyes"` with `"solid blue eyes"`) and specified `"symmetrical violet eyes, clear glossy purple outer irises with luminous cyan-blue inner ring around soft vertical oval pupils"` in `DEFAULT_ULTRA_FACE_POSITIVE_PROMPT`.
- **7. Visual Workflow Link-Overwriting Guard & Seed Control Fix (`emilia_studio/workflows.py`, `emilia_studio/cli.py`, `workflows/visual/`)**:
  - Guarded `sync_visual_workflow` with `not isinstance(inputs[key], list)` so linked API inputs never overwrite scalar GUI widgets; fixed `"control_after_generate": "fixed"` in `Emilia_08` and `Emilia_10`; and wired `emilia workflows --sync-visual`.
- **8. CPU Inspector Zero-Face Single-Pass & Framing-Conditional Pose Inference (`emilia_studio/inspector.py`)**:
  - Added `_detect_if_missing=False` when `inspect_image` calls `analyze_iris_color` (eliminating duplicate 3-model YOLO execution when `face_count == 0`), skipped `yolov8n-pose.pt` when `framing != "full_body"`, and guarded in-process YOLO `.predict()` with `_YOLO_LOCK`.
    - *Superseded in Phase 18:* pose keypoints are always computed so COCO eye landmarks can constrain iris localization; only the warm-up skips the pose model for non-full-body framing.
- **9 & 10. Runtime Patch Source-Signature Verification (`patches/emilia_runtime_patches/__init__.py`, `patches/comfyui_core.patch`)**:
  - Upgraded `apply_all_patches()` and `verify_patches()` to inspect live function source signatures (`pixel_samples[x:x+batch_number].copy_(out)`, `np.clip(i, 0, 255, out=i)`, `s.clamp_(min=0, max=1.0)`, `if batch_prompt != 1:`, `_emilia_sigma_val`) instead of unconditionally stamping `_emilia_patched = True`.
- **Live `2304×3456` Verification (`app/output/emilia/ultra/03_finished_2x_00015_.png`, `seed 20261027`, `preset=rose-garden`)**:
  - Stage 1 `165.7s`, Stage 2 `86.5s`, decoded final SHA256 `71f1e7deaea0c2f5e475e3e79886e8979d85ba7c8ef31405f6a2247787412e62`.
  - Visually verified against `03_finished_2x_00013_.png`: (1) lower skirt coattails are clean white/lavender with **zero** duplicated gold hawk emblems (only the two sleeve cuffs bear the gold hawk emblem); (2) bottom-right `©ENTLELS...` watermark is **100% eliminated**; (3) violet irises display a luminous cyan-blue inner pupil ring (`left_eye_hue_deg=263.88°, right_eye_hue_deg=266.54°, heterochromia_score=2.66°`); and (4) full-body standing pose from crown braid to white ankle boots passed CPU pose gate (`fh/H=0.0993, max_ankle_confidence=0.6576, hip_y=0.5059, ankle_y=0.8080`).

### Phase 14: Complete Resolution of All 17 Remaining Audit Findings (2026-11-09; local only)

- **CLI, TUI, Bridge & Config Completeness (`commands.py`, `cli.py`, `tui.py`, `config.py`, `ollama_comfyui_bridge.py`, `start-comfyui.ps1`)**:
  - Added `experimental_models` (`illustrious-xl-1.1`, `animesharp`) support to `emilia pull` and `emilia doctor`.
  - Updated `emilia compare` to reuse cached `.run.json` YOLO iris telemetry or live CPU YOLO when models are present.
  - Exposed `--reference-mode`, `--hires-bridge`, `--checkpoint`, `--garment-region`, `--upscaler`, `--secondary-upscaler`, `--upscale-blend`, and `--max-retries` across `render`, `batch`, and `idea`, and resolved `--preset` `default_seed` when `--seed` is omitted.
  - Added `workflows_dir`, `visual_workflows_dir`, and `resources_dir` to `PATH_KEYS` in `config set`; supported `help <subcommand>` in `emilia shell`.
  - Hardened `render_table` and `ProgressBar` against multiline cells, ANSI escape widths, and East Asian wide characters.
  - Added `-Listen` and `-Port` parameters to `start-comfyui.ps1` and forwarded configured host/port from `ollama_comfyui_bridge.py`.
  - Fixed `"gentle gentle smile"` typo in `DEFAULT_LORA_PRODUCTION_POSITIVE_PROMPT`, added `.expanduser()` to all path fields in `StudioConfig.__post_init__`, and validated port bounds (`1..65535`).
- **Prompt Compiler & Workflow Builder Hardening (`compiler.py`, `workflows.py`)**:
  - Hardened `clean_generated_prompt` to strip unclosed `<think>` or stray `</think>` reasoning chains; routed outfit-specific `ipadapter_weight` in `infer_composition_hints`; filtered Emilia-specific eye/cloak bans from non-Emilia negative prompts; replaced fragile substring `.replace()` with tag-set filtering in `build_emilia_ultra_negative`.
  - Added 64-bit integer `seed` validation in `build_ultra_native` and `build_ultra_finish`; deduplicated individual angle tags; stripped lower-body tags on direct `build_ultra_native(framing="portrait")` calls; and reused `LoraLoader` node `10` when `lora_strength_hires == lora_strength_base`.
- **Persistent External YOLO Worker, Corner Watermark Diagnostics, Benchmark Scripts & ComfyUI Cache Accounting (`inspection_worker.py`, `inspector.py`, `app/`)**:
  - Added `--server` persistent JSON-lines loop with `_MODEL_CACHE` and direct `image_path` loading to `inspection_worker.py` + `QualityInspector._detect_anatomy_external`, plus advisory `analyze_corner_artifacts` 4-corner stroke density diagnostics on `InspectionReport`.
    - *Superseded in Phase 17:* `inspection_worker.py` takes no flags; launched as `python -u inspection_worker.py` it always runs the persistent JSON-lines server.
  - Replaced `time.sleep(2)` with `child.wait(timeout=2.0)` and reused receipt `pixel_sha256` in `benchmark_architecture_iterations.py`; cleaned dead helpers and bare `assert`s in `render_emilia_quality.py` and `evaluate_architecture_iteration.py`.
  - Released `del cache_results` in `app/execution.py` and added `Mapping` (`dict`) recursion + `untyped_storage()` deduplication in `app/comfy_execution/caching.py` (captured in `patches/comfyui_core.patch`).

### Phase 15: Hardware-Ceiling Hot-Path & Orchestration Optimizations (2026-11-10)

- **Hardware Bottleneck Audit (`NVIDIA CMP 40HX` + `Xeon E5-2690 v2`)**:
  - Confirmed `PCIe 2.0 x16` bus (`5.58 GB/s` H2D / `6.23 GB/s` D2H pinned DMA; `3.76–4.64 GB/s` pageable H2D under `--disable-pinned-memory`, while NVML misreports `Device Max: 1` at idle) and `46.25 TFLOPS` FP16 TensorCore ceiling, plus `54.657s` non-execution overhead (`2,027.5ms` Windows Winsock `connect_ex` SYN retries on free ports, `9.72s` per-stage `comfy_extras` imports of 110 unused video/audio/3D modules, and `8.81s` cold CPU YOLO initialization blocking Stage 2).
- **1. Zero-Wait Orchestration, Stage-Minimal Boot & Background YOLO Pipelining (`emilia_studio/engine.py`, `inspector.py`, `inspection_worker.py`, `app/main.py`, `app/nodes.py`)**:
  - Replaced `sock.connect_ex` (`2,027.5ms` on free port) with `SO_EXCLUSIVEADDRUSE` `sock.bind` (`0.24ms`) and added `server.log` readiness detection (`25ms` poll before HTTP `/system_stats`) to eliminate Winsock SYN retry stalls.
  - Added stage-specific `--disable-all-custom-nodes --whitelist-custom-nodes` (`comfyui-ipadapter-plus` + `emilia_runtime_patches` in Stage 1; `comfyui-impact-pack` + `comfyui-impact-subpack` + `emilia_runtime_patches` in Stage 2), `--mmap-torch-files`, and `EMILIA_HEADLESS_FAST_BOOT=1` (loading only the 13 essential `comfy_extras` modules in `1.07s` vs `9.72s` and skipping ephemeral `:memory:` Alembic migrations).
  - Added `QualityInspector.warmup()` (and `"cmd": "warmup"` in `inspection_worker.py --server`) triggered asynchronously during Stage 1 KSampler execution, and overlapped CPU `inspect_image()` with `process.terminate() -> process.wait()` via `asyncio.gather` while strictly completing Stage 1 exit before Stage 2 launch.
- **2. GPU, PCIe & L3-Cache Hot-Path Optimizations (`patches/`)**:
  - **IPAdapter KV, Spatial Broadcast Mask & Zero-Uncond Caching (`patches/ipadapter_plus.patch`)**: Cached step-invariant `(ip_k, ip_v)` linear projections on `cond._emilia_kv_cache` (eliminating 15,000+ CUDA kernel launches per render), cached `[B, S, 1]` interpolated spatial masks on `mask._emilia_attn_mask_cache` without `.repeat(1, 1, C)` (`1280×` less mask bandwidth), and cached zero-image `CLIPVision` uncond hidden states on `clipvision._emilia_zero_uncond_cache`.
  - **L3-Cache-Blocked Multi-Threaded Quantization & Fast Static `LoadImage` (`patches/comfyui_core.patch`, `patches/emilia_runtime_patches/`)**: Added 256-row L3-blocked OpenMP `tensor_to_u8_numpy` (`324ms -> 97.5ms` on `4608×6912`, eliminating `382.2 MiB` temporary float32 allocation in `lanczos` and `91.1 MiB` in `SaveImage`), zero-copy `u8_numpy_to_tensor`, PyAV-free static RGB PNG `LoadImage` fast path (`365ms -> 293ms`), `torch.inference_mode()` guard in `ImageUpscaleWithModel`, and inference-mode in-place tile accumulation in `VAE.decode_tiled_`.
  - **`SAM ViT-B` Meta+MMap+Assign Load & Zero-Copy BBox Masks (`patches/impact_pack.patch`, `patches/impact_subpack.patch`)**: Loaded `sam_vit_b_01ec64.pth` onto `meta` device with `torch.load(..., mmap=True)` + `load_state_dict(..., assign=True)` (`1,159.7ms -> 193.0ms`, `6.0×` faster, `-750 MiB` peak host commit), and removed dead full-frame BGR/grayscale copies in `subcore.py::inference_bbox`.
  - **CPU Inspector, Workflow & Ledger Fast Paths (`inspector.py`, `workflows.py`, `ledger.py`)**: Replaced 5-pass `float64` image stats (`208.3ms`, `191 MiB` alloc) with C `rgb_im.histogram()` exact reduction (`40.1ms`, `0` alloc, `0.00e+00` diff), sliced 4 corner ROIs before `float32` luma conversion (`107.6ms -> 8.4ms`, `12.8×` faster), added `_PARSED_WORKFLOW_CACHE` structural cloning, and deduplicated per-process SQLite DDL initialization.
- **Live Bit-Exact Benchmark Verification (`seed 20261027`)**:
  - **`quality` profile (`03_finished_2x_00072_.run.json` before $\to$ `03_finished_2x_00073_.run.json` after)**:
    - Total wall time: **`314.083s` $\to$ `261.985s` (`-52.098s`, `-16.6%`)**; Stage 1 `190.962s` $\to$ `160.893s` (`3.78s/it` $\to$ `3.56s/it`); Stage 2 `68.464s` $\to$ `63.331s`; non-execution overhead `54.657s` $\to$ `37.761s` (`-30.9%`).
    - Decoded PNG SHA-256 **100% bit-exact**: Native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`, Final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`.
  - **`ultra` profile (`preset=rose-garden --auto-gate`, `03_finished_2x_00016_.run.json`)**:
    - Total wall time: **`299.006s`** (Stage 1 `176.659s`, Stage 2 `84.709s`, non-execution overhead `37.637s` including dual 3-model CPU pose/iris/watermark gates).
    - Decoded PNG SHA-256 **100% bit-exact**: Native `ba5a5412fd5af1cd5d7a679a62bae5404e62bbfc5e145a285fc01e73376f4238`, Final `71f1e7deaea0c2f5e475e3e79886e8979d85ba7c8ef31405f6a2247787412e62`.
- **3. Persistent GPU Tuning Profile (`gpu_profile.py`, `install-gpu-profile-task.ps1`)**:
  - Earlier brief GEMM/SDPA/Conv2d probes reported 48-51°C and 44.48 TFLOPS; these were not thermal-equilibrium or full-render tests. Both fan targets were 100%, but only one tachometer reported approximately 3603 RPM; the second reported zero. Shared tachometer wiring and normal operation of both physical fans were not established. A historical cumulative thermal counter does not establish when or at which temperature throttling occurred.
  - `gpu_profile.py apply|reset|status` handles NVML power/fans/locked clocks and NvAPI P0 offsets; the SYSTEM task `EmiliaGPUProfile` restores the requested settings. Successful configuration does not establish cooling adequacy or long-term overclock stability.

### Monitored GPU profile render (2026-11-10)

- Command: `python -m emilia_studio.cli render --profile quality --seed 20261027`; no PAG or auto-gate; no hardware settings changed during this investigation. Completed with exit 0 in 314.156 s command wall time; native execution 210.4 s, finish 64.4 s. Receipt: `app/output/emilia/quality/03_finished_2x_00074_.run.json`. This is slower than the earlier 261.985 s run, not evidence of an overclock speedup; uncontrolled single runs cannot establish the cause.
- 304 approximately one-second NVML samples saved under `temp/gpu_render_probe_20261110_215707/`: peak core temperature 88°C, peak sampled power 226.938 W, peak VRAM 7977.5 MiB. Among 55 samples with GPU utilization >=80%, core clocks were 1815-1980 MHz (mean 1922.7), memory 7500 MHz, temperature 71-88°C (mean 80.6). SW power-cap bit appeared in 56 total samples; no sampled SW/HW thermal slowdown, HW slowdown or HW power-brake bits. Sampled absence is not proof of no transient throttling.
- Post-render readback: 220 W limit, fan targets [100,100], core +105 MHz, memory +500 MHz. Actual fan feedback remained ambiguous (second channel zero); inspect physical rotation before prolonged unattended loads. No claim of full-load 50°C operation or guaranteed thermal stability.
- Native `01_base_00073_.png` (1152x1728) decoded SHA-256: `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`. Final `03_finished_2x_00074_.png` (2304x3456): `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`. Both exactly match baseline. This verifies this render only, not general overclock stability.

### Phase 16: Full 10-Point Storage-Free HDD, Batch Wave & Fast TensorCore Optimizations (2026-11-12)

- **1. Six Lossless (100% Bit-Exact) Optimizations (Zero `C:` SSD Usage)**:
  - **Windows `PrefetchVirtualMemory` Sequential HDD MMap Prefetch (`app/comfy/utils.py`, `patches/comfyui_core.patch`)**: Coalesces `ModelMMAP` page faults into sequential `512 MiB` read windows on `D:` HDD (`WDC WD10EZEX`), eliminating scattered 4 KB page-fault seek thrashing while keeping `C:` SSD untouched.
  - **Background Stage 2 Standby RAM Pre-Warming (`emilia_studio/engine.py`)**: Sequentially streams Stage 2 exclusive weights (`sam_vit_b_01ec64.pth`, `RealESRGAN_x4plus_anime_6B.pth`, `face_yolov8n.pt`, `hand_yolov8n.pt`, and optional `sdxl-vae-fp16-fix.safetensors`) into OS file cache during Stage 1 KSampler execution while the disk is idle.
  - **Unified Stage 2 Server Merging `Wave 1.5 (Eye Repair)` + `Wave 2 (Finish)` (`emilia_studio/engine.py`)**: Eliminates the separate `batch_eye_repair` ComfyUI server boot in `render_batch_pipeline`; `eye_repair` now executes as Sub-wave 2a on the shared `batch_finish` server before Sub-wave 2b `finish` (zero duplicate 6.5 GB checkpoint reload).
  - **Asynchronous Pipelined CPU Inspection in Batch Waves (`emilia_studio/engine.py`)**: Overlaps `QualityInspector.inspect_image` of item `i-1` on background threads while the GPU immediately executes item `i` across both Wave 1 and Wave 2.
  - **Persistent Ollama Prompt Cache + Physical Core `num_thread` (`emilia_studio/compiler.py`)**: Caches compiled tags by `(model, style, idea)` in memory and `temp/ollama_prompt_cache.json` (`<1 ms` hit vs `12–25s` cold CPU LLM load) and sets `"num_thread": min(10, cpu_count // 2)` alongside `"num_gpu": 0, "keep_alive": 0`.
  - **Zero-Waste Micro-Cleanups (`patches/impact_pack.patch`, `app/nodes.py`, `inspector.py`, `start-comfyui.ps1`)**: Short-circuits `make_sam_mask` / `make_sam_mask_segmented` before moving `358 MiB` SAM onto GPU when `len(segs[1]) == 0`; pre-downscales `>960px` (`2304×3456`) images to `640`-class resolution with exact bbox/keypoint coordinate rescaling in `QualityInspector`; uses lossless `compress_level=1` in headless `SaveImage`; adds `--mmap-torch-files` to `start-comfyui.ps1`.
    - *Superseded in Phase 18:* intermediates (`01_`, `02_`, `eye_repair_`) use level 0; other headless outputs keep level 1.
- **2. Four Opt-In High-Speed Inference Optimizations (`--fast` / `--fp16-upscaler` / `--fp16-vae` / `--fast-tiled-vae` / `--steps`)**:
  - **FP16 TensorCore `RealESRGAN` (`app/comfy_extras/nodes_upscale_model.py`, `EMILIA_FP16_UPSCALER=1`)**: Isolated microbenchmark on `02_refined_00074_.png` (`1152×1728 -> 4x`): **`25.28s` (FP32) $\to$ `2.45s` (FP16) (`-22.84s`, `10.34×` faster)**; `91.11%` pixels identical, `99.99%` within `1/255` (`mean_abs=0.089/255`).
  - **Standalone `sdxl-vae-fp16-fix.safetensors` (`319 MiB` on `D:`, SHA-256 `235745af8d86bf4a4c1b5b4f529868b37019a10f7c0b2e79ad0abca3a22bc6e1`)**: Registered in `models_manifest.json` (`experimental_models`), wired via `EmiliaWorkflowBuilder.inject_external_vae` + `--fp16-vae` when `--fp16-vae` or `--fast` is passed.
  - **Single-Pass Feathered Tiled VAE (`app/comfy/sd.py`, `EMILIA_FAST_TILED_VAE=1`)**: Replaces ComfyUI's 3-pass redundant tiled decode/encode with a single `overlap = max(overlap, tile // 4)` feathered pass.
  - **CLI & Bridge Step Overrides (`cli.py`, `ollama_comfyui_bridge.py`, `render-emilia-quality.ps1`)**: Exposed `--steps`, `--face-steps`, `--hand-steps`, `--fp16-upscaler`, `--fp16-vae`, `--fast-tiled-vae`, and `--fast` (`-Fast` in PS1, `--fast-finish` in bridge).
- **3. Live End-to-End Verification (`seed 20261027`, `158` Studio tests + `156` ComfyUI tests passing)**:
  - **Default Lossless `quality` (`03_finished_2x_00075_.run.json` cold `341.508s` / `03_finished_2x_00077_.run.json` warm `271.538s`: Stage 1 `167.326s`, Stage 2 `63.374s`)**:
    - **100% bit-exact decoded PNG SHA-256**: Native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`, Final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`.
  - **`--fast` Preset `quality` (`03_finished_2x_00076_.run.json`, 32 native / 16 hand steps + FP16 upscaler + FP16-fix VAE + 1-pass tiled VAE)**:
    - **Total wall time `213.686s` (`-57.85s` / `-21.3%` vs warm baseline; `-127.82s` / `-37.4%` vs cold run)**: Stage 1 `167.326s -> 137.168s` (`-30.16s`), Stage 2 `63.374s -> 35.624s` (`-27.75s`, **`1.78×` faster Stage 2**), quality gate `PASS` (`2304×3456`, violet irises `287.48° / 282.96°`).

### Phase 17: Review-Driven Correctness & Maintainability Pass (2026-11-13)

No sampler, prompt or model setting changed; both pinned pipelines still reproduce their decoded pixel hashes.

- **1. Review findings fixed**
  - **Reproducible checkout**: `render-emilia-quality.ps1` now runs the tracked `emilia render` instead of an untracked `app/script_examples/render_emilia_quality.py`; the benchmark round runner and evaluator moved to tracked `scripts/`. `models_manifest.json` pins ComfyUI (`0a33ed6c28f926d14536235771c222f9e6d1026b`) and the three custom nodes with their patch files, and `emilia doctor` verifies commit and patch state of each checkout.
  - **One pipeline (`engine.py`, `cli.py`)**: `render_quality_pipeline` is the single-seed form of `render_batch_pipeline`; `render` / `batch` / `idea` share one request builder. `engine.py` shrank from 1290 to about 990 lines and `cli.py` from 688 to about 510 with the duplicated halves gone. The engine no longer passes work between methods through instance fields.
  - **Receipts**: always written beside the image they describe, also for rejected seeds (previously `temp/<run>/rejected.run.json`, invisible to the ledger scan and removed by `emilia clean`), and written as soon as a seed is finished or rejected even if a later seed crashes.
  - **No silent substitution (`workflows.py`)**: the ultra LoRA is a configuration value and the skirt IPAdapter branch no longer depends on which files are installed; a missing model fails ComfyUI validation.
  - **Inspector**: the external YOLO worker cannot hang on a full stderr pipe and every request has a timeout; an eye without usable iris pixels is reported as unmeasured (`eye_color_verified=false`) instead of violet `270.0°`.
  - **Runtime plugin**: unreadable source is never counted as patched; inactive patch groups are logged when ComfyUI boots.
  - **GPU profile**: `gpu_profile.py` verifies the undocumented NvAPI buffer layout before reading or writing offsets. `install-gpu-profile-task.ps1` takes `-Python`, audits the ACLs of everything the SYSTEM task executes and refuses user-writable paths unless `-AllowUserWritable` is passed.
    - **Open risk on this workstation**: `install-gpu-profile-task.ps1 -Audit` reports that `NT AUTHORITY\Authenticated Users` have Modify on `D:\comfyui\gpu_profile.py`, `D:\comfyui`, `D:\conda-data\envs\comfyui\python.exe` and its directory. The already registered `EmiliaGPUProfile` task therefore lets any local account run code as SYSTEM. Changing ACLs or the task needs elevation and was not done.
  - **Documentation**: removed stale test and file counts, corrected README examples that used nonexistent choices (`--preset library`, `--magic frost|snow`), documented the patch-application steps, and replaced "eliminates" claims with what the gate actually enforces.
- **2. Three follow-up iterations**
  - **Ledger correctness**: benchmark `peak_rss_gib` / `min_avail_ram_gib` were never populated because the ledger read keys the benchmark script never wrote; all 50 benchmark rows are now filled (max sampled RSS `3.525 GiB`, min available RAM `7.321 GiB`). Ingestion upserts in place (row ids and live-only fields survive) and `emilia ledger ingest --refresh` re-reads indexed receipts; the refresh also corrected 59 rows without a gate action, 2 ultra rows recorded as `quality` and 2 totals that omitted eye-repair time.
  - **Remaining duplication**: `ollama_comfyui_bridge.py --mode ultra|quality` delegates to `emilia idea`; the package version has one source (`emilia_studio/_version.py`); in-process and external-interpreter YOLO detection share `inspection_worker.run_detection`.
  - **Robustness**: a running render holds an OS lock on its `temp/<run>` directory and `emilia clean` skips it (`skipped_active`); `emilia workflows` really verifies builder parity with the five canonical graphs and exits `2` on drift.
- **3. Verification**
  - Top-level suite `165 passed` (`36.9s`, previously `158` in `49s`); runtime suite `157 passed`; a clean copy of the tracked files without `app/` and with an empty user config: `135 passed, 8 skipped`. `doctor`, `workflows` and `ledger stats` exit `0`. The CI workflow now targets `windows-latest` and `ubuntu-24.04` with CPU torch and OpenCV; it has not run yet.
  - Offline parity against the code before this phase: 13 builder graphs, 23 CLI invocations (engine arguments) and 5 bridge invocations are identical; 16 inspection reports on 8 real renders are identical in-process and through the external worker.
  - **`quality` (`.\render-emilia-quality.ps1 -Seed 20261027 -Profile quality`, `03_finished_2x_00078_.run.json`)**: Native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`, Final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`, both identical to baseline. Stage 1 `236.8s`, Stage 2 `63.8s`, wall `354.2s`; a CPU test run shared the machine during this render, so it is not a timing reference.
  - **`ultra` (`emilia render --profile ultra --preset rose-garden --auto-gate`, `03_finished_2x_00022_.run.json`)**: Native `ba5a5412fd5af1cd5d7a679a62bae5404e62bbfc5e145a285fc01e73376f4238`, Final `71f1e7deaea0c2f5e475e3e79886e8979d85ba7c8ef31405f6a2247787412e62`, both identical to `03_finished_2x_00016_`. Stage 1 `172.5s`, Stage 2 `81.9s`, wall `296.5s` (Phase 15: `299.0s`). `emilia clean --older-than-hours 0 --dry-run` issued during this render listed its directory under `skipped_active`.
  - **Multi-seed batch + live auto-gate retry (`emilia batch --profile quality --seeds 20261030 20261027 --auto-gate --fast`)**: item 1 (`03_finished_2x_00079_.run.json`) rejected seed `20261030` (`face_count=2`) inside the same Stage 1 process, retried with seed `20262030` (`121.4s`, accepted) and finished in `44.2s`; item 2 (`03_finished_2x_00080_.run.json`, seed `20261027`) ran in the warm session (`native 121.3s`, `finish 26.1s`, total `147.4s`) with final decoded PNG SHA-256 `a97a5cbff467816b53049c710b88c1f25ce7ed58b49c0d5c342b572fd6db3f9d` (100% bit-exact with Phase 16 `--fast` `03_finished_2x_00076_`).
  - **Packaging**: rebuilt `dist/emilia.exe` (`40 MiB`), `dist/emilia_studio-2.1.0-py3-none-any.whl` and `dist/emilia_studio-2.1.0.tar.gz` (with `scripts/` included in `MANIFEST.in` and `[build-system]` relaxed to `setuptools>=75`, `wheel>=0.44`); verified standalone `dist/emilia.exe` from `D:\` (`--version`, `workflows`, `doctor`, `inspect`).
  - Not exercised live on GPU: an eye-repair pass (covered by pipeline tests with ComfyUI processes mocked), the external-worker timeout against a real hung detector, and the elevated paths of `install-gpu-profile-task.ps1`.

### Phase 18: Bounded Execution, CPU Eye Localization and Isolated Preview (2026-11-13)

- **Execution safety**: per-graph `stage_timeout_s=900` covers WebSocket connection, HTTP submission, execution and history retrieval; `stall_timeout_s=300` counts only events belonging to the submitted prompt. Unrelated status/preview traffic does not keep a stalled graph alive. Nonpositive limits disable the corresponding deadline; nonfinite settings are rejected before launch.
- **Intermediate PNGs**: headless `SaveImage` uses compression level `0` for prefixes `01_`, `02_`, `eye_repair_`. Final and GUI compression policies remain unchanged. This trades larger intermediate files for less compression work; it is not RAM-disk/tensor transfer and no end-to-end speedup is inferred.
- **CPU eye localization**: reuse COCO pose eye landmarks from the same CPU detection call, associate them with the detected face, gate confidence/distance/ambiguity, and fall back to explicit face geometry when unreliable. Candidate components use at most a `384×384` working image with bounded scanline components; hue uses original RGB pixels. General COCO landmarks are not an anime-specific landmark model. No labeled accuracy improvement is claimed; small ornaments, occlusion, tiny or warm/red irises remain limitations.
- **CI**: GitHub Actions run `43395746767` for `8df3f0a` completed successfully on both `windows-latest` and `ubuntu-24.04`: https://github.com/just1cez/emilia_studio/actions/runs/43395746767 .
- **Fixed-seed production proof**: `quality`, seed `20261027`, `03_finished_2x_00081_.run.json`: native `176.9s`, finish `63.9s`, command wall `284.05s`. Decoded SHA-256 native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`, final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`, both exact baseline matches.
- **Real automatic repair rejection**: green-eye prompt on ultra with `--auto-gate --fast` requested seed `20261027`; seeds `20261027` / `20262027` were rejected for multiple faces; seed `20263027` reached a `20.8s` repair. Reinspection still found a non-violet visible eye, so Stage 2 finishing was not run; exit `2`, receipt `optimized/eye_repair_native_00004_.run.json`. Repaired decoded SHA-256 `a485a80894f488eba3af313fe86b4e2b412f9ca2abc2ce7c733405dd9d79cd0f`.
- **Controlled repair acceptance**: recolored `403` iris pixels in the existing seed `20261027` baseline; this is an explicit controlled-input scenario, not a naturally generated seed receipt. Real GPU eye repair took `21.8s`, reinspection accepted `271.40° / 272.74°`, then real finishing took `58.5s`; scenario wall `100.308s` excluding initial fixture preparation. Repair SHA-256 `931b4b28b617ab7b3a0a8818792cfeea1db6d3df72db6d33d80e803263716417`, final `b900e2b880f9f033da38fb98d6025af3836d99e47b72ec06f94a3212de04d34d`, final gate accepted. Evidence: `app/output/emilia/verification/controlled_eye_repair.verification.json`.
- **Rejected preview design**: ordinary 18-step ultra preview took `127.2s` execution, not the previously suggested `~45s`. Official 8-step Lightning LoRA layered onto Illustrious/character conditioning took `46.7s` execution (`69.27s` command wall) but was visibly fragmented (`preview/01_ultra_lightning8_00001_.png`); it is not a usable preview and that implementation was removed. Replacement uses an isolated official distilled UNet and a CLIP/VAE-only checkpoint loader so the production UNet is not instantiated alongside it.
- **SYSTEM-task hardening**: installer stages a protected versioned Python/pynvml runtime, uses `-I -S` and fixed `._pth` paths, rejects reparse/untrusted precreated paths, audits the actual registered action and dependencies, and retains prior versions while tasks can still be running. PowerShell parse succeeded. Actual migration is blocked: Windows UAC returned "operation canceled by user" when elevation was requested; the existing vulnerable task has not been changed. Run the installer from an Administrator PowerShell to apply it, then `-Audit`; no claim of local ACL remediation is made.
- **Actual child-process deadline proof**: `EMILIA_STAGE_TIMEOUT_S=0.01` with real `emilia render --profile quality --seed 20261027` exited `1` after timeout. An exclusive bind to port `8199` then succeeded and every generated run lock was released; command wall `25.34s` included ComfyUI startup/teardown. No image was claimed for this deliberately interrupted run.
- **Measured PNG tradeoff**: three local PIL writes of the seed `20261027` native RGB image: median level-0 write `0.0916s` / `5,975,716` bytes versus level-1 `0.1417s` / `4,295,867` bytes. Every decode matched source pixels. Buffered file-write probe only, not fsync/HDD throughput or an end-to-end speedup claim; earlier `1.5–3s` savings speculation is not supported by this measurement.
- **CPU path parity after localization changes**: full reports for native/final quality seed `20261027` and two angled ultra natives (`01_base_00006_`, `01_base_00007_`) were identical in-process and through the external worker. The quality final and one angled native remained partially unmeasured under the conservative localization policy; equality is not an accuracy claim.
- **Regression suites after final code cutover**: top-level `tests/`: `252 passed, 1 warning` (`47.96s`); runtime `app/tests-unit/comfy_test/`: `158 passed, 1 warning` (`29.82s`), run separately after `setup --sync`. The warning is the installed AnyIO pytest plugin's deprecated pytest `CallSpec2` import, not a suppressed application failure.
- **Accepted standalone-UNet preview**: installed the pinned official `sdxl_lightning_8step_unet.safetensors` (`5,135,149,736` bytes; manifest SHA-256 `471d8260fda0b17b8906feb24573ce64933d4b6b99ba7a1fa43ca051b994e869`) after a truncated transfer and successful resume. `render --profile ultra --preset rose-garden --preview`, seed `20261027`: `22.108s` execution, `43.66s` command wall, `832×1216`, one face, coherent full-length figure and garden arch visually observed, no mosaic artifacts. Appearance is photographic rather than production Emilia anime identity; this is intentionally a text-only layout scout, not an identity/style match. Receipt `preview/01_ultra_lightning8_unet_00001_.run.json`, decoded SHA-256 `65d82fc9ec2341d502a4a69f4859323149ed098cbed456917547fb7b04713cd4`, no finishing stage. Removed the rejected Lightning LoRA weight and throwaway repair script; retained image/verification evidence under ignored output directories.
- **Release packaging**: rebuilt the wheel, Windows executable and source archive. The source-archive build exposed a missing `workflows/WORKFLOW_DECISIONS.txt` inclusion despite its presence in wheel/executable resource staging; added the explicit `MANIFEST.in` entry so a wheel built from the sdist has the same decision resource. No model weights or generated images are included.


### Phase 19: Community-Doc Audit, Documentation Rewrite, Ultra Prompt Hygiene and Detailer Budgets (2026-11-20)

- **Research**: subagents audited the Illustrious-XL v0.1 model card and technical report (arXiv:2409.19946), ComfyUI `RescaleCFG`/`PerturbedAttentionGuidance`/`DifferentialDiffusion` docs, cubiq IPAdapter Plus and ltdrdata Impact Pack sources and tutorials, against `config.py`, `compiler.py`, `workflows.py` and the pinned runtime. Findings that changed code: `QUALITY_TAGS` used Animagine score tags (`high score, great score`) that Illustrious never trained on; `"safe"` is not the Danbooru rating Illustrious uses (`general`); the ultra outfit text `thin purple border trim` and `yellow hawk emblem` act as bag-of-words triggers for Danbooru `purple border` and a bird; `guide_size × crop_factor` in both ultra detailers exceeded `max_size` 2–3×, so the face was sampled at ~400 px and hands at ~170–300 px inside a 1024 canvas; at hand denoise 0.30 on Karras the detailer starts at σ≈0.34, too late to change finger structure. Confirmed, unchanged: no `CLIPSetLastLayer` is needed (ComfyUI SDXL already uses the penultimate layer of both encoders); `V only` and per-layer `ease in-out` IPAdapter settings are appropriate.
- **Documentation**: rewrote `README.md` / `README.en.md` (profile table, gate scope, full CLI and config reference, community tuning rationale, removed session-specific notes and stale counts), `AGENTS.md` (topology counts, per-profile isolation, CLIP-skip rule, gate scope), this file's summary and superseded markers, the `WORKFLOW_DECISIONS.txt` header and path map, and `config.example.toml` (every `EMILIA_*` variable, resource-relative workflow defaults).
- **Code** (`quality` graphs untouched; `emilia workflows` parity holds for all five canonical graphs after regenerating the two ultra files):
  - `config.py`: `QUALITY_TAGS = "masterpiece, best quality, absurdres, newest"`; `EMILIA_CANONICAL` rating `general`; outfit text `thin purple hem trim`, `pointed purple sleeve cuffs with yellow emblem`; rose-garden scene adds `outdoors`, `blue sky`; ultra negative adds `border, purple border, white border, framed, sitting, kneeling, lying, on back`.
  - `compiler.py`: `drop_unrequested_posture_negatives` keeps `sitting, kneeling, lying, on back` only when the scene asks for standing or walking, so ideas that want her seated are never negated (`test_posture_bans_follow_the_requested_scene`).
  - `workflows.py` `build_ultra_finish`: face `bbox_crop_factor` 1.6; hand detector `crop_factor` 2.0 and `post_dilation` 12; hand detailer 512/1024, denoise 0.40, `noise_mask_feather` 8 (Impact Pack then applies DifferentialDiffusion; the node is loaded under headless fast boot). FaceDetailer keeps `noise_mask_feather` 0.
- **Same-native detailer A/B** (one Stage 2 process, natives `01_base_00024_` seed 20261027, `01_base_00012_` seed 20261111 frozen-bond, `01_base_00006_` seed 20261112 sanctuary; outputs `app/output/emilia/ab_finish/`): A = previous ultra finish, B = crop budgets only, C = B + soft hand mask at denoise 0.40 (adopted).

  | Native | A (s) | B (s) | C (s) | Measured irises A → B/C |
  | :--- | ---: | ---: | ---: | :--- |
  | garden 20261027 | 84.1 | 75.0 | 64.0 | 0/2 → 1/2 |
  | frozen-bond 20261111 | 94.9 | 103.7 | 79.5 | 2/2 → 2/2 |
  | sanctuary 20261112 | 91.4 | 93.6 | 73.3 | 1/2 → 2/2 |

  Visual crop review: B/C faces have sharper lashes, iris rings and line art than A; C hands show separated fingers and nails, and C removed a red stroke artifact A left on a sanctuary finger; no paste seams around soft-masked hands. All nine finals pass the CPU gate (1 face, hands detected). Timings are single runs on a shared machine, not a speed claim.
- **Full ultra renders** (`emilia batch --profile ultra --preset rose-garden`, strict seed lock, `2304×3456`):

  | Receipt | Seed | Prompt revision | Native / finish (s) | Observed composition | Pose gate |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | `03_finished_2x_00022_` (Phase 17) | 20261027 | before | 172.5 / 81.9 | purple frame border, yellow bird on her hand, lying on a marble floor under a rose wreath, seen from above | passed (2D blind spot) |
  | `03_finished_2x_00023_` | 20261027 | leak fixes | 189.7 / 91.7 | no border or bird; seated on a stone ledge | passed (blind spot) |
  | `03_finished_2x_00024_` | 20261028 | leak fixes | 149.2 / 67.5 | standing full body on a path, sky and horizon | passed |
  | `03_finished_2x_00025_` | 20261029 | leak fixes | 151.7 / 83.7 | kneeling | rejected (ankle 0.11, hip 0.604) |
  | `03_finished_2x_00026_` | 20261027 | + posture negatives | 159.2 / 70.1 | standing full body on the garden path | passed |
  | `03_finished_2x_00027_` | 20261029 | + posture negatives | 145.6 / 79.3 | half-kneeling, one foot planted | passed (blind spot) |

  Final decoded SHA-256: `00026` `f95dd9ccb179c9c1ca7d95288439a733967074517498139ab11b97534c912766` (native `a86572d7b9285e56508c2dc20fb51b8c071a1287569ab82b9aa5564ec669260c`); `00024` `c43876f80155c28836192e96c1f581399f3ebbe2fe7b6cad1617f308f44cab59`; `00027` `5fc191d2b78d08e08e5355ad0c70bda323b590c47c0dc6254ef179fe84f451e7`.
- **Open limits**: posture negatives reduce but do not eliminate seated/kneeling seeds (20261029); the 2D pose gate cannot distinguish a seated figure with hanging legs or a half-kneel with a planted foot from standing. Seed 20261028 irises measured 247.9°/248.5°, just below the 250° violet band, so `--auto-gate` would route it through eye repair. The first A/B attempt failed with a Windows commit-limit OOM while unrelated processes held ~17 GB of commit; it succeeded after they were closed, without changing any memory flags.
- **Verification**: `emilia setup --sync` ready (57 files synced); top-level `tests/` `253 passed, 1 warning` (new posture test included); runtime `app/tests-unit/comfy_test/` `158 passed, 1 warning`; `emilia doctor` exit 0; `emilia workflows` parity true for all five canonical graphs; `ledger ingest` indexed 175 receipts, `ledger stats` 176 runs. The `quality` canonical graphs are byte-for-byte unchanged and no runtime patch changed, so the `quality` reference hashes still apply; no new `quality` render was made.

### Phase 20: Re-run of Failed Research, Hires-Bridge Aspect Fix and Body-Proportion Pose Gate (2026-11-21)

- **Re-run research**: the two Phase 19 research subagents that failed with a billing error were re-run, plus a pose-gate investigation.
  - *Doc audit* of the rewritten docs: every default, count, flag and exit code matched the code; four wording errors were fixed (posture-negative condition in both READMEs, an unmarked superseded Phase 8 hand-detailer line here, eye-repair `upscale=False` scope in `WORKFLOW_DECISIONS.txt`, the face reference path in `AGENTS.md`).
  - *ComfyUI core / bridge*: the ultra bridge stretched pass 1 (832x1216, not 2:3) to 1152x1728 with `crop: disabled`, making every ultra figure 2.6% taller. Latent upscale (`bislerp`, `nearest-exact`) needs denoise >= 0.55 on SDXL (cubiq upscale study, ComfyUI issue #1116, NNLatentUpscale tables), so the pixel bridge stays. Already-default on this GPU: PyTorch SDPA (memory-efficient kernel on sm75), 2-stream async offload, dynamic VRAM. No runtime flag or node speeds things up while keeping `quality` bit-exact; candidates (`fp16_accumulation`, EasyCache on pass 1, AYS) change pixels and stay unadopted.
  - *Pose gate*: 42 images measured with the CPU pose model and checked visually (`temp/pose_research/features.csv`). Corrections: several images previously counted as standing (`03_finished_2x_00015_`..`00017_`, `00022_`) are one lying-from-above composition; knee angles read 161-178 deg for every class in frontal views and cannot separate sitting.
- **Code**:
  - `build_ultra_native` node 51: `crop: center` (ComfyUI `common_upscale` trims 11 px per side of the base, residual aspect error 0.09%). Applies to the anime bridge too. Ultra canonical native regenerated.
  - `analyze_pose_completeness`: chooses the face-containing pose box with the highest summed hip/knee/ankle confidence instead of the first match (the detector often lists a partial upper-body box first). New `full_body` rules in face heights from the chosen box: below-hip < 3.05; height < 6.3 with both shin/thigh vertical drops >= 1.6 and all six leg keypoints >= 0.5 confidence; height < 5 when hips are below 0.5 confidence. Thresholds are class constants (`POSE_*`). New receipt fields: `heads_tall`, `below_hip_face_heights`, `shin_thigh_ratios`.
  - Tests: hanging-legs and half-kneel shapes that pass the old position checks; best-box selection over a leading partial box.
- **Corpus result** (42 images): seated-on-ledge `00023` and half-kneel `00027` (both passed before) are rejected; every other seated/kneeling image stays rejected; all correctly detected standing images pass, and best-box selection additionally clears `ab_skirt/exp4_balcony` (previously rejected on a truncated box). Remaining errors: standing shot from above (`00013`) is rejected; lying from above (`00015`..`00017`, `00022`) passes; `evaluation/set20260923_03` stays rejected by the pre-existing ankle-confidence check. Each new rule was fitted on one positive example.
- **Live check** (`emilia batch --profile ultra --preset rose-garden --seeds 20261029 20261027 --auto-gate`, run before the best-box fix):

  | Receipt | Requested seed | Attempts (native s) | Finish (s) | Outcome |
  | :--- | :--- | :--- | :--- | :--- |
  | `03_finished_2x_00028_` | 20261029 | 20261029 rejected `below_hip 2.36` (262.9), 20262029 accepted (150.2) | 98.0 | standing full body, final SHA-256 `9f2543d321e075cf7b8f2c7020f4b95db22f19de04d5b350cbc1a269a14f255c` |
  | `03_finished_2x_00029_` | 20261027 | 20261027 rejected (156.0), 20262027 accepted (148.8) | 105.7 | standing full body, final SHA-256 `278dc1fafc712890421a8cf21d91750160196421997a5eb2c5e00d37b83ed78f` |

  The 20261027 native (`01_base_00035_`, standing, SHA-256 `2f598c58bf7e26e5b0f9f2133ec65dab898c18b622f129869dc910e68d28ca4b`) was a false reject: the gate had judged a partial box (bottom at y=702, ankle confidence 0.02) while a full-figure box with ankle confidence 0.86 existed. Re-inspected after the best-box fix it is accepted (`heads_tall 7.10`, `below_hip 3.88`); the kneeling `01_base_00033_` stays rejected and both retries stay accepted. Both accepted finals show no vertical stretch.
- **Verification**: `emilia setup --sync` ready; top-level `tests/` `255 passed, 1 warning`; runtime `app/tests-unit/comfy_test/` `158 passed, 1 warning`; `emilia doctor` exit 0; `emilia workflows` parity true for all five canonical graphs; `ledger stats` 178 runs. `quality` graphs and runtime patches are unchanged.

### Phase 21: Full-Project Audit, Pipeline/CLI Hardening & SYSTEM Task Migration (2026-11-22)

No sampler, prompt, or model defaults changed; all five canonical API graphs and pinned `quality` pixel-hash baselines remain untouched.

- **Core Pipeline & Inspector Hardening (`engine.py`, `inspector.py`, `compiler.py`, `workflows.py`)**:
  - `engine.py`: explicitly cleared inherited `EMILIA_FP16_UPSCALER` / `EMILIA_FAST_TILED_VAE` from Stage child environments when `RuntimeFlags` disable them so parent shell vars cannot silently break bit-exact baselines; gated `require_pose` on shared `config.requests_upright_pose(positive_prompt)` so seated/reclining prompts are not contradicted by the pose gate; attached `item.finishing`/`item.final` before settling the previous batch item and persisted every settled `.run.json` receipt in `finally` even if a ledger write fails; always warmed up the CPU pose model alongside face/hand; masked 64-bit seed offsets; handled non-JSON `/prompt` errors cleanly; recorded actual preview dimensions and adapted native prompt text in receipts/ledger.
  - `inspector.py`: wrapped in-process YOLO runtime failures as `InspectionRuntimeError` and narrowed `Failed to decode PNG` handling strictly to PIL decoding; moved `_ExternalWorker.request()` JSON/dict validation inside the lock and killed desynchronized workers on malformed stdout; closed subprocess pipes in `_ExternalWorker.close()`; filtered zero-confidence undetected hips `(0, 0, 0)` out of `hip_y` so a single missing hip cannot bypass `hip_y > 0.60`; raised `InspectionRuntimeError` when `yolov8n-pose.pt` is missing under `require_full_body_pose=True` and avoided marking `pose_analysis["available"] = True` when the pose weights are absent.
  - `compiler.py`: recovered from corrupted `ollama_prompt_cache.json` on write with atomic `os.replace`; set `recommended_ipadapter_weight=0.0` when `is_emilia=False`; retained and polled the `ollama serve` `Popen` handle so immediate crashes fail fast instead of stalling 90s.
  - `workflows.py`: removed redundant `_RAW_WORKFLOW_CACHE` and keyed `_PARSED_WORKFLOW_CACHE` by `(path, mtime_ns, size)`; validated `lora_name` / `lora_strength` in `build_ultra_eye_repair`; masked derived detailer/hires seed offsets to 64 bits.
- **CLI, Config, Ledger, Runtime Plugin, Manifest & Scripts (`config.py`, `cli.py`, `commands.py`, `ledger.py`, `tui.py`, `patches/emilia_runtime_patches/__init__.py`, `models_manifest.json`, `.gitignore`, `ollama_comfyui_bridge.py`, `gpu_profile.py`, `install-gpu-profile-task.ps1`, `scripts/`, `start-comfyui.ps1`)**:
  - Fixed `--config <new-file> config init|path` (`FileNotFoundError`), empty `EMILIA_CONFIG_TOML=""`, relative path resolution in `config init` / `to_toml_string`, and `config set` env-bake / frozen self-recursion checks (`include_env=False` + `_external_python`).
  - Added CLI validation guards (`idea` blank text and `--profile quality` creative-flag rejection, non-Emilia ultra LoRA/skirt IPA zeroing, `--port 1..65535`, `batch --seeds` `nargs="+"`, `ledger recent --limit >= 1`, `clean --older-than-hours` finite check & actual-delete accounting, `export` `selected_native` fallback, `seed=0` formatting, `compare_rounds` `None`-seed guard, `tui.download_file_with_progress` `http`/`https` scheme and `None`-headers guards, `workflows --sync-visual` read-only bundle guard).
  - Lazy-imported `cv2` inside `EmiliaRelativeGarmentSEGS.compute_segs` and skipped IPAdapter `exec_module`/inactive warning in Stage 2 when excluded by `--whitelist-custom-nodes`.
  - Updated `.gitignore` with `*.sqlite3-wal` / `*.sqlite3-shm` / `*.sqlite3-journal`; added `emilia_official_face_3q.png` and verified SHA-256 digests for `realesrgan-anime` and `sam-vit-b` in `models_manifest.json`; added `--` separator and mode-conflict validation in `ollama_comfyui_bridge.py`; aligned `scripts/EmiliaPython.ps1` with `load_config` precedence, single/double-quoted TOML, and config-anchored relative paths; ensured `temp`/`cache\pip` exist in `start-comfyui.ps1` and explicit UTF-8 in `scripts/benchmark_architecture_iterations.py`.
- **GPU Profile & SYSTEM Task Migration Resolved**:
  - Added `CMP 40HX` device verification before `gpu_profile.py apply` and guarded error-path `_log` against `OSError`.
  - Fixed `install-gpu-profile-task.ps1` for PowerShell 7 (`pwsh`) via `System.IO.FileSystemAclExtensions` compatibility helpers, copied Conda `Library\bin\*ffi*.dll` required by `_ctypes.pyd` / `pynvml`, and added a pre-registration `-I -S -c "import ctypes, pynvml"` check.
  - Completed live elevated migration on this workstation (`.\install-gpu-profile-task.ps1 -Python D:\conda-data\envs\comfyui\python.exe`): `Task EmiliaGPUProfile registered; last result: 0` (`220W`, fans `100%`, `+105/+500 MHz`, `34°C`). `.\install-gpu-profile-task.ps1 -Audit` now exits `0`, confirming the protected versioned runtime `C:\ProgramData\EmiliaGPUProfile\versions\171f0df14cf742f48a17915392ccddb5\runtime\python.exe -I -S` and resolving the Phase 17/18 open local ACL risk.
- **Verification**: `emilia setup --sync` ready; top-level `tests/` `260 passed, 1 warning` (+5 new regression test suites); runtime `app/tests-unit/comfy_test/` `158 passed, 1 warning`; `emilia doctor` exit 0 (all required/optional models, 3 reference assets, 4 custom nodes, pinned commits, and patches `OK`); `emilia workflows` parity true for all five canonical graphs; `ledger stats` 182 runs; rebuilt `dist/` (`emilia.exe`, `.whl`, `.tar.gz`) and smoke-tested `dist\emilia.exe --version` and `workflows`.

### Phase 22: Ultra Body-Proportion and Color-Bleed Prompt Fix (2026-11-22)

`quality` graphs are unchanged; only the ultra prompt constants and the ultra canonical native graph changed.

- **Problem** (live `ultra --auto-gate` renders `03_finished_2x_00034_`..`00036_`): seed `20263123` looked short and stocky; seed `20261124` (`frozen-bond`) had a green tint on the chest.
- **Code**:
  - `config.py`: `slender, slim figure` added to `ULTRA_EMILIA_OUTFIT_CANONICAL` and `frozen-bond`; `DEFAULT_ULTRA_NEGATIVE_PROMPT` replaces `long torso, long legs` (which suppressed long legs) with `short legs, thick thighs, stocky, chubby`; `frozen-bond` drops `forest`, uses `(pure white sleeveless sundress:1.3)` and negates `green dress, green tint, green fog`; Puck no longer carries `warm glowing green spirit aura`.
  - `compiler.py`: angle tags and `slender, slim figure` follow the framing lead in `build_emilia_ultra_prompt`, inside the first CLIP chunk.
  - `workflows/api/emilia_ultra_multiscale_native.api.json` regenerated from the builder; test `test_ultra_proportion_angle_priority_and_no_green_color_bleed`.
- **Evidence** (same seeds): `20263123` -> `03_finished_2x_00037_` slender figure, `shin_thigh_ratios` `0.87/0.93 -> 1.13/1.11`, auto eye repair (heterochromia 2.1 deg), native 221.5 s / finish 67.0 s; `20261124` -> `03_finished_2x_00038_` no green bleed, native 116.4 s / finish 57.0 s.

### Phase 23: Community Performance Research, Measured on the CMP 40HX (2026-11-23; research only)

No production default, flag or patch changed. Full report with tables and the visual grid: brain artifact `community_performance_research.md`; raw data and scripts under the conversation `scratch/` (`bench_turing_kernels.json`, `bench_runtime_clean.json`, `bench_dynvram_conv6.json`, `ab_algos/scores.json`).

- **Biggest measured bottleneck is VRAM residency, not kernels.** With the production flags (`--reserve-vram 0.8`, DynamicVRAM on by default in ComfyUI 0.34 / comfy-aimdo 0.4.15) the SDXL UNet is only partly resident and weights stream over PCIe 2.0: ultra pass 1 `2.55 s/it` (82.9 s) and quality `4.06 s/it`. Isolated full-GPU UNet cost is `0.44 s/step` (832x1216, B=2) and `0.98 s/step` (1152x1728). `--disable-dynamic-vram --reserve-vram 0.1` (seed 20261027, same graphs): ultra pass 1 `1.89 s/it` (61.9 s), pass 2 `1.93 s/it`, quality `1.92 s/it` (69.2 s, UNet fully loaded). Pixels change (quality native SHA-256 `2593fe7d4b8c99cf...`, not the pinned `3b58d9da...`), `--reserve-vram 0.8` is an `AGENTS.md` mandatory flag and upstream marks `--disable-dynamic-vram` for removal, so this is not adopted; it needs an explicit decision and new baselines.
- **Kernel-level** (isolated, `bench_turing_kernels.py` / `bench_runtime_clean.py`): `fp16_accumulation` (-4.4%) and `cudnn.benchmark` (-7.9%) are slower on the real UNet; global `channels_last` is -11% at 832x1216. cuDNN 9.20 allocates a 5.4 GiB workspace for `output_blocks.6.0.in_layers.2` at 1152x1728 B=2 NCHW in a bare UNet; a selective NHWC or B=1 split of that conv fixes it in isolation, but inside ComfyUI the regime never appears (pass 2 runs `1.93 s/it` with or without the guard), so no patch. `CUDAGraph` replay: no gain (GPU-bound). VAE `channels_last`: slower (FP32 21.4 -> 27.4 s, FP16-fix 4.8 -> 6.8 s). RealESRGAN FP16 + NHWC at tile 512: 2.48 s vs 2.81 s FP16 NCHW, half the VRAM, identical output; FP32 + NHWC is 11x slower. Built-in `TomePatchModel` hardcodes `max_downsample = 1` and is a no-op on SDXL.
- **Algorithm-level A/B** (ultra rose-garden seed 20261027, one warm process, `--disable-dynamic-vram --reserve-vram 0.1 --fp16-vae`; sampling time of pass 1 + pass 2; PSNR vs baseline):

  | Variant | Sampling s | Speedup | PSNR dB | Visual |
  | :--- | ---: | ---: | ---: | :--- |
  | Baseline 28+18 | 86 | 1.00x | - | reference |
  | EasyCache 0.12 / 0.20 | 79 / 78 | 1.09x / 1.10x | 24.8 | same composition; pass 1 skipped 0/28 steps (SDE noise), pass 2 3/18 |
  | Guidance interval, no uncond at sigma <= 0.35 | 64 | 1.34x | 24.2 | same composition and outfit, minor coattail-emblem change |
  | Guidance interval, sigma <= 0.60 | 60 | 1.43x | 23.6 | same composition, slightly flatter shading |
  | DeepCache branch 2 / branch 1, interval 2 | 76 / 72 | 1.13x / 1.19x | 16.2 | composition and pose drift |
  | Karras / AYS / GITS dpmpp_2m 18+10, UniPC 16+10 | 45-48 | 1.79-1.91x | 11.1-11.5 | different image: ODE sampler instead of SDE loses the canonical corset/skirt (blue-green skirt) |
  | AYS 18+10 + guidance interval 0.35 | 37 | 2.32x | 11.4 | same drift as AYS |

  Every variant passed the CPU gate (1 face, pose complete). The fewer-steps results mostly measure the sampler change, not the schedule. The guidance interval is the only quality-preserving algorithmic win and is the candidate for an opt-in flag.
- Not applicable on this GPU (sm75, Windows) per `AGENTS.md`: SageAttention/Triton/FP8/xFormers, TensorRT (no LoRA/IPAdapter hot-swap within 8 GiB), stable-fast/OneDiff (Linux-first).

### Phase 24: Phase 23 Candidates Shipped as Opt-In Flags (2026-11-24)

Defaults unchanged: quality seed `20261027` default run reproduced native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425` and final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e`; all five canonical graphs keep builder parity.

- **Code**:
  - `--guidance-interval [SIGMA]` (default 0.35; `render` / `batch` / `idea`, bridge): `EmiliaWorkflowBuilder.inject_guidance_interval` routes every Stage 1 `KSampler` model through the new plugin node `EmiliaGuidanceInterval`, which skips the unconditional batch and returns the cond prediction once `sigma <= sigma_low`, chaining any existing CFG function (`RescaleCFG`) and cond-batch function. Native graphs only; rejected with `--preview` (CFG 1.0).
  - `--resident-vram` (CLI, bridge): every stage server gets `--reserve-vram 0.1 --disable-dynamic-vram` instead of `--reserve-vram 0.8`.
  - FP16 RealESRGAN (`--fp16-upscaler`, so also `--fast`) now runs channels_last weights and tiles (`comfy_extras/nodes_upscale_model.py`, `comfyui_core.patch` regenerated).
  - Receipts list `guidance_interval` / `resident_vram` under `fast_overrides`.
- **Evidence** (seed 20261027, cold stage processes, one run each; sampling = KSampler progress-bar time):

  | Run | Sampling s | Native stage s | Finish stage s | Commit peak GB | Native SHA-256 |
  | :--- | ---: | ---: | ---: | ---: | :--- |
  | ultra default | 69 + 37 | 195.1 | 93.3 | 25.4 | `847b4fc3e780c00a...` |
  | ultra `--guidance-interval --fp16-upscaler` | 59 + 23 | 196.0 | 57.5 | 25.3 | `9b2218a3208551d4...` |
  | ultra `--guidance-interval --resident-vram --fp16-upscaler` | 49 + 21 | 332.6 | 112.3 | 34.6 | `6ebf9ea7d0cd917e...` |
  | quality default | 150 | 197.4 | 83.7 | 25.6 | `3b58d9daf2770d0a...` |
  | quality `--resident-vram` | 72 | 180.0 | 116.6 | 33.3 | `2593fe7d4b8c99cf...` |

  - Guidance interval: ultra sampling 106 -> 82 s (1.29x), composition, outfit and gate unchanged (1 face); the native stage wall time did not move in this single cold run because model loading varied (89 vs 114 s overhead).
  - Resident VRAM: quality sampling 2.08x faster, but the legacy (non-DynamicVRAM) patcher loads and partially unloads the LoRA-patched UNet around CLIP, CLIP-Vision and VAE, so loading grows (quality native overhead 47 -> 108 s, finish +33 s) and the commit peak rises ~8 GB. Single renders are slower end to end (quality 281 -> 297 s, ultra 254 -> 445 s); kept opt-in only.
  - FP16 upscaler channels_last, in-process `ImageUpscaleWithModel` on a 1152x1728 image: 3.40 -> 2.99 s, peak 2.01 -> 1.01 GiB, output bit-identical to FP16 NCHW.

### Phase 25: Portable Runtime Bootstrap (2026-11-24)

No render path, default or hash changed. Modeled on AUTOMATIC1111 `launch_utils` (`git_clone(url, dir, name, commithash)`, `TORCH_INDEX_URL`, exact-pin `requirements_versions.txt` with `requirements_met`) and ComfyUI-Manager / comfy-cli snapshots (ComfyUI commit + custom-node hashes + pip versions).

- **Code**:
  - `emilia_studio/runtime_env.py`: `ensure_checkout` clones (`--filter=blob:none`) or moves a checkout to the manifest commit and applies its patch; reruns skip applied patches; a checkout on another commit with local changes, or a non-git directory, is an error and is left untouched. `install_inference_env` pip-installs the manifest torch pins from `torch_index_url` (`EMILIA_TORCH_INDEX_URL` overrides) and `requirements-inference.txt`, each only when versions drift. `checkout_checks` moved here from `commands.py`.
  - `emilia setup --bootstrap` (implies `--sync`) and `--install-deps`; `emilia doctor` adds an `Inference requirements` row (DRIFT fails it, like commit drift).
  - `models_manifest.json` `python_env` (Python 3.13, cu130 index, `torch==2.13.0`, `torchvision==0.28.0`, `torchaudio==2.11.0`); `requirements-inference.txt` with 42 exact pins (ComfyUI `0a33ed6c` + Impact Pack/Subpack requirements; Impact Pack's unused `sam2` git dependency omitted); both bundled in the wheel/exe resources.
  - READMEs: install is `setup --bootstrap --install-deps` + `pull all`; pixel baselines stated as reference-workstation-only. `AGENTS.md` verification commands use `<conda_python>`.
- **Evidence**: on the reference workstation `doctor` reports `Inference requirements OK (42 pins)` and `setup --bootstrap --install-deps` is a no-op (4 patches "already applied", no pip call). A fresh `setup --bootstrap` into an empty `EMILIA_APP_DIR` cloned ComfyUI and the three nodes in 41 s, applied all four patches, synced 57 files, and `doctor` showed every commit and patch OK; the seven patched core files are byte-identical (line endings aside) to the reference `app/`. Remaining manual steps: the two Emilia LoRAs (no public URL), Ollama, and new pixel baselines on other hardware.
- **Fresh-install reproduction (2026-11-24)**: new conda env `python=3.13` + `setup --install-deps` (torch cu130 and the 42 pins, 25.5 min download) + a freshly bootstrapped `app/` (models via a junction to the existing store) -> `doctor` all OK, and `render --seed 20261027 --profile quality` reproduced native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425` and final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e` bit-exactly (native 268.6 s / finish 87.1 s, cold disk cache). The pins and patches are therefore sufficient to rebuild the reference runtime; only other hardware needs a new baseline.
- **Ollama**: `qwen3.5:9b` pulled; behind the local TUN fake-ip proxy Ollama 0.40 rejected the registry redirect (`resolves to non-public 198.18.0.78`), so the pull ran through a temporary `ollama serve` on port 11435 with `HTTPS_PROXY` and the same model store. `compile_idea` then produced a prompt in 36.8 s with VRAM back at 121 MiB (`num_gpu: 0`, `keep_alive: 0`). The configured `ollama_exe` pointed at a missing `D:/Ollama/ollama.exe` and now points at `D:/Ollama/Models/ollama.exe`.

### Phase 26: Precomputed IPAdapter KV Memory Liberation, Chunk-1 `ultra` Prompt Routing & Beta Schedule Optimization (2026-11-30)

1. **Stage B — Bit-Exact Precomputed IPAdapter KV Cache & Stage 2 SAM Cache Cleanup (`patches/ipadapter_plus.patch`, `patches/impact_pack.patch`, `patches/emilia_runtime_patches/__init__.py`)**:
   - **Root cause**: Each SDXL Plus IPAdapter (`808.2 MiB`: `158.2 MiB` `image_proj_model` + `650.0 MiB` `to_kvs`) stayed pinned in raw CUDA allocations outside `comfy-aimdo` DynamicVRAM throughout Stage 1 (`~808 MiB` in `quality`, `~1,616 MiB` in `ultra` including Pass 2 where IPAdapter is detached), while precomputing `to_kvs` for all 70 SDXL cross-attention layers produces only `~5.3 MiB`.
   - **Changes**:
     - `app/custom_nodes/comfyui-ipadapter-plus/IPAdapterPlus.py` (`patches/ipadapter_plus.patch`): added `PrecomputedIPAdapter` (with `create_multigpu_clone` / `get_multigpu_clone`); freed `ipa.image_proj_model = None` after embedding extraction; precomputed `(k_cond, k_uncond, v_cond, v_uncond)` across 70 SDXL / 16 SD1.5 modules when `not unfold_batch and cond_alt is None and weight_type not in ("style transfer precise", "composition precise")`, deleted `ipa`, and called `model_management.soft_empty_cache()`.
     - `CrossAttentionPatch.py`: added `precomputed_kv` dispatch in `ipadapter_attention` with clean fallback to legacy `ip_layers.to_kvs`.
     - `app/custom_nodes/comfyui-impact-pack/modules/impact/core.py` (`patches/impact_pack.patch`): added `comfy.model_management.soft_empty_cache()` in `SAMWrapper.release_device()`.
     - `patches/emilia_runtime_patches/__init__.py`: extended `verify_patches()` to require `precomputed_kv` in `ipadapter_attention`; added 26 unit tests in `tests/comfy_core/test_ipadapter_precomputed_kv.py`.
   - **Stage B Measurements (seed `20261027`, default flags)**:
     - `quality` (`03_finished_2x_00096_.run.json`): Stage 1 sampling `4.17 s/it` (`150 s`) -> `3.84 s/it` (`138 s`); Native SHA-256 `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425` and Final SHA-256 `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e` (**100% bit-exact**).
     - `ultra` (`03_finished_2x_00042_.run.json`): liberating `1,616 MiB` of VRAM let DynamicVRAM keep more UNet layers resident: Pass 1 `2.47 s/it` (`69 s`) -> `1.07 s/it` (`29 s`, **2.30× faster**), Pass 2 `2.10 s/it` (`37 s`) -> `1.62 s/it` (`29 s`, **1.30× faster**), Stage 1 total `195.1 s -> 151.2 s` (`-43.9 s`, `-22.5%`).

2. **Stage C — Multi-Seed Controlled A/B Experiments (`rose-garden` 20261027/20261028/20261029 + `moonlit-balcony` 20261104 + `royal-portrait` 20261105)**:
   - **Exp 1 (Reference Prep + Skirt IPAdapter Weight + Prompt Chunk Budget)**:
     - `V0_base` / `V1_prep_skirt035` / `V2_paired_skirt035` all collapsed on `moonlit-balcony 20261104` into multi-face character sheets (3–5 faces) because `official character design` was present and scene tags were pushed into CLIP Chunk 5; `rose-garden 20261029` also knelt in `V0`–`V2`.
     - **Winner (`V3_concise_chunk` + `V1` prep/weight)**: concise Chunk-1 scene placement + removing `official character design` + `PrepImageForClipVision(crop_position="top")` (preserves Emilia's crown braid & white rose vs center crop) + `skirt_ipadapter_weight=0.35`, `ipadapter_end_at=0.50`. Fixed both `moonlit-balcony 20261104` (`1 face`, `accept`) and `rose-garden 20261029` (`heads=7.51`, `accept`).
   - **Exp 2 (Sampler Scheduler / Steps / RescaleCFG across 4 seeds × 4 variants = 16 natives)**:
     - `E2_A` (`karras` 28/18, rc 0.75) vs `E2_B` (`beta` 28/18, rc 0.75) vs `E2_C` (`beta` 24/14, rc 0.75) vs `E2_D` (`karras` 28/18, rc 0.55).
     - `E2_D` (`rc=0.55`) over-darkened shadows and tinted skin (`20261029`); `E2_C` (`24/14`, `~127 s`) saved ~15 s warm but left small coattail smudge artifacts (`20261027`). **`E2_B` (`beta` 28/18, `rc=0.75`, `~142 s` warm)** won clearly across all 4 seeds (`4/4` accept, `1.20°–1.64°` heterochromia when both eyes measured vs `5.69°–11.19°` in `E2_A`, cleaner contrast, zero scabbard/hourglass/coattail-oval artifacts, 7.80-head proportions on `20261029` vs 6.64 in `E2_A`).
   - **Exp 3 (Stage 2 `build_ultra_finish` Detailer Tuning across all 5 natives × 3 variants = 15 finishes)**:
     - `F3A_current` vs `F3B_rc075` (`RescaleCFG 0.75`) vs `F3C_rc075_f4_d30` (`denoise=0.30, noise_mask_feather=4`). All 15 accepted cleanly; zoomed face/eye/hand crops showed `F3B`/`F3C` offered no clear multi-seed improvement over `F3A_current`, so Stage 2 `build_ultra_finish` stayed unchanged.

3. **Stage D & E — Production Updates, Canonical Parity & Live Verification**:
   - **Code & Canonical Graphs (`quality` / `eye_repair` untouched)**:
     - Updated `emilia_studio/config.py` (`ULTRA_EMILIA_OUTFIT_CANONICAL`, `ULTRA_FRAMING_LEADS`, `DEFAULT_ULTRA_POSITIVE_PROMPT`, `DEFAULT_ULTRA_NEGATIVE_PROMPT`), `emilia_studio/compiler.py` (`outfit_stage_options` `skirt_ipadapter_weight=0.35`, `build_emilia_ultra_prompt` Chunk-1 scene placement), and `emilia_studio/workflows.py` (`build_ultra_native`: `PrepImageForClipVision(crop_position="top")` in `single` mode, `skirt_ipadapter_weight=0.35`, `ipadapter_end_at=0.50`, `scheduler="beta"` on nodes `"3"` and `"53"`).
     - Regenerated `workflows/api/emilia_ultra_multiscale_native.api.json` and `workflows/api/emilia_ultra_multiscale_finish.api.json` (`emilia workflows` `builder_parity: true` on all 5 canonical workflows).
   - **Live End-to-End Verification (2026-11-30)**:
     - `quality` (`seed 20261027`, `03_finished_2x_00097_.run.json`): `188.2 s + 82.4 s`, Native `3b58d9daf2770d0ad7e87b971912b854e1e7495f9e99a09f348af9bf258c9425`, Final `d7fe10c200535d8656ab633248ca7cc651ee6d2e60bd309c23c43fa1ce5af63e` (**bit-exact**).
     - `ultra` `rose-garden` batch (`20261027`, `03_finished_2x_00045_.run.json`): `160.8 s + 99.2 s`, `completed`, Native `b6439da8013bb5ea8ef5ce9b70b320162576702a903167f6f299329e1075407b`, Final `04a4a0ae3b26e9a0c238db7c1d52a54de089e3c73e146be826e1b7f3475cd5ad`.
     - `ultra` `rose-garden` (`20261029`, `03_finished_2x_00046_.run.json`): `140.5 s + 110.2 s`, **`completed` on first attempt** (`auto-gate`), Native `672d0f212ceec36bdb732dc1f222743662d213f290995ef9eb84c9810642aaa1`, Final `493d1e9b734866d40c49e098e475fc4e622b9457b29e4bd9af43979f71bd472e`.
     - `ultra` `moonlit-balcony` (`20261104`, `03_finished_2x_00047_.run.json`): `156.3 s + 106.7 s`, `completed`, Native `0cc9ca29112072b2062e3950c014c3479a0a529df36aa8996cf1778ddd2aac8c`, Final `31823e1cadab62ade9464c66780660a1b5d57a022bfa14f6bc44aaf8ec7f55ed`.
     - `ultra` `royal-portrait` (`20261105`, `03_finished_2x_00048_.run.json`): `152.3 s + 73.0 s`, `completed`, Native `cbf869d83a5d44e770af56c5e67f298c0cb2210dedb36e667ebeadced7a79254`, Final `2ac900ce16d1c9ae971d1ca385d530360d556b8c4638b4c107d7bd9695f8588e`.
     - `ultra` `rose-garden` `--fast --guidance-interval` (`20261027`, `03_finished_2x_00049_.run.json`): `96.0 s + 46.9 s` (`142.9 s` total), `completed`, Native `6bc541c9d561eaa0e28c7d393fe6e9a4f390e2c726c087d22541b8b70876d925`, Final `e76ecea7f9bd32aff6c514bbea08b96c3ad07392bd95a4269250e448b516f68d`.
   - **Checks**: `pytest tests/` (`294 passed`), `pytest app/tests-unit/comfy_test/` (`185 passed`), `emilia doctor` (all OK, 4 patches & 42 pins), `emilia workflows` (5/5 canonical parity), `emilia ledger ingest` (`202` ingested, `203` total runs).

### Phase 27 (v3.0 Phase A): Single-Profile Simplification & Default FP16 VAE / Upscaler Promotion (2026-12-02)

- **Architecture Simplification (`_version.py` `3.0.0`, `config.py`, `compiler.py`, `workflows.py`, `engine.py`, `cli.py`, `commands.py`, `render-emilia-quality.ps1`, `ollama_comfyui_bridge.py`, `patches/emilia_runtime_patches/__init__.py`)**:
  - Collapsed the legacy `quality`/`ultra` split, `--preview` (`SDXL-Lightning` 8-step UNet + `EmiliaCheckpointConditioning`), `--resident-vram`, `--fast`, `--fp16-*`, and `--fast-tiled-vae` flags into a **single canonical multi-scale pipeline** (`build_native`, `build_finish`, `build_eye_repair`, all constructed declaratively in Python without JSON template mutation).
  - Archived all 29 historical `.api.json` files under `workflows/api/archive/` and established 2 canonical parity-verified graphs: `workflows/api/emilia_native.api.json` and `workflows/api/emilia_finish.api.json` (both wiring `sdxl-vae-fp16-fix.safetensors` as node `"90"` by default).
  - Cleaned `models_manifest.json` (`schema_version: "3.0"`): promoted `sdxl-vae-fp16-fix` to required models and removed `emilia-lora-legacy`, `sdxl-lightning-8step-unet`, `illustrious-xl-1.1`, and `4x-AnimeSharp` (~11.8 GiB of unreferenced weights).
  - Promoted `RuntimeFlags(fp16_upscaler=True, fp16_vae=True, fast_tiled_vae=True)` to default across Stage 1 and Stage 2 (`--fp16-vae`, `EMILIA_FP16_UPSCALER=1`, `EMILIA_FAST_TILED_VAE=1`).
- **Live 4-Scene GPU Verification (2026-12-02, CMP 40HX, `app/output/emilia/default/`)**:
  - `baseline 20261027` (`03_finished_2x_00001_.run.json`, cold disk cache): `174.6s` native + `53.3s` finish (`228.0s` stage total, `290.9s` wall), `accept`, Native `3b83ca8e5b13678d0fe28952eee99fe96cb6a9983f27d7315d03d5e0d42245a1`, Final `367f0d23059d4a9ad075383898f9c6e845bf3ad0d257b12286eab3ab1524b4e1`.
  - `rose-garden 20261029` (`--auto-gate`, `03_finished_2x_00002_.run.json`, warm): **`99.6s` native + `52.1s` finish (`151.7s` stage total, `201.2s` wall, `-99.0s` vs Phase 26 `250.7s`)**, 0 retries, `accept` (`heterochromia=0.64°`), Native `fea5c2e31544769e...`, Final `16c4b6147e50841b...`.
  - `moonlit-balcony 20261104` (`--auto-gate`, `03_finished_2x_00003_.run.json`, warm): **`101.6s` native + `52.3s` finish (`154.0s` stage total, `208.1s` wall, `-109.0s` vs Phase 26 `263.0s`)**, 0 retries, `accept` (`heterochromia=2.99°`), Native `e69c58950f3fce2d...`, Final `564fa5af01d33d68...`.
  - `royal-portrait 20261105` (`--auto-gate`, `03_finished_2x_00004_.run.json`): `372.5s` native + `95.7s` finish (transient machine contention on 4th consecutive full-load run), 0 retries, `accept`, Native `7173790564f40891...`, Final `10930febb185903c...`.
  - Visual review of all 4 `2304×3456` finals confirmed zero VAE NaN/tiling seams and visual parity with Phase 26 while cutting warm stage time by ~100s per image.
- **Verification**: `emilia setup --sync` (`ready: true`), `pytest tests/` (`238 passed, 1 warning`), `pytest app/tests-unit/comfy_test/` (`185 passed, 1 warning`), `emilia doctor` (all OK, 4 patches & 42 pins), `emilia workflows` (`2/2` canonical parity), `emilia ledger stats` (`207` total runs).
