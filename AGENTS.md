# AGENTS.md — Emilia Studio Engineering & Agent Guidelines

## 1. Repository Topology (Option A: Standalone Top-Level Studio + ComfyUI Runtime)

This repository uses an **Option A** two-tier layout separating our declarative studio orchestration (`emilia_studio/`) from the underlying ComfyUI execution engine (`app/`):

- **`emilia_studio/`** (Top-level Python package — Primary Ownership, `v3.0.0`):
  - `_version.py` & `config.py`: Canonical package version, path resolution, environment variable overrides (`EMILIA_*`), `config.toml` loader, and canonical Emilia character/prompt constants.
  - `workflows.py`: `EmiliaWorkflowBuilder` generating the single canonical multi-scale API execution pipeline (`build_native`, `build_pass1_candidate`, `build_finish`, `build_eye_repair`, all built declaratively in code) and synchronized GUI visual workflows (`sync_visual_workflow`). A graph depends only on its arguments and configuration, never on which model files are installed.
  - `inspector.py` & `inspection_worker.py`: Zero-VRAM (CPU-enforced) `QualityInspector` and persistent JSON-lines YOLO worker using YOLOv8n (`face_yolov8n.pt`, `hand_yolov8n.pt`, `yolov8n-pose.pt`), COCO eye-landmark constrained HSV circular hue analysis, full-body standing/ankle completeness gates, and advisory garment/corner-watermark diagnostics.
  - `compiler.py`: `OllamaPromptCompiler` translating Chinese natural-language ideas into Danbooru-style SDXL tags with persistent memory/disk tag caching, dynamic composition framing (`portrait` / `upper_body` / `full_body`), non-canonical outfit LoRA decoupling (`0.0 -> 0.28`), and IPAdapter weight routing.
  - `engine.py`: Commit-audited unified pure-checkpoint rendering engine (`EmiliaRenderEngine`) with per-graph total (`stage_timeout_s`) and prompt-event silence (`stall_timeout_s`) watchdogs. Pure-checkpoint runs (zero IPAdapter) share one ComfyUI process across Stage 1 (optional Pass 1 Best-of-N `--candidates`) and Stage 2 after releasing Stage 1's execution cache via `/free` and checking Windows commit headroom (`>= 5.0 GiB`), falling back automatically to isolated two-stage processes when headroom is tight, `--isolate-stages` is passed, or IPAdapter is enabled; `.run.json` receipts are written beside the image they describe.
  - `ledger.py`: WAL-mode SQLite experiment and render ledger (`ExperimentLedger`) indexing `.run.json` receipts under `output/emilia/` and historical 10-seed benchmark rounds.
  - `cli.py`, `commands.py` & `tui.py`: Unified single-profile CLI/TUI entrypoint (`emilia` / `emilia-studio` / `python -m emilia_studio.cli`).
  - `runtime_env.py`: Pinned-runtime bootstrap (`setup --bootstrap`: clone/checkout ComfyUI and custom nodes at manifest commits, apply `patches/*.patch`, never discarding local changes), inference-interpreter installs (`setup --install-deps`), and the doctor's commit/patch/version-drift checks.
- **Top-Level Tracked Assets (`workflows/`, `patches/`, `assets/`, `tests/`, `scripts/`)**:
  - `workflows/api/`: 2 canonical parity-verified graphs (`emilia_native.api.json`, `emilia_finish.api.json`) plus 29 archived historical graphs in `workflows/api/archive/`.
  - `workflows/visual/`: 10 ComfyUI visual workflows (`Emilia_01..10`; `Emilia_09` re-synced via `emilia workflows --sync-visual`).
  - `workflows/reports/` & `workflows/WORKFLOW_DECISIONS.txt`: Historical benchmark/ablation JSON reports and architectural decision records.
  - `patches/`: `emilia_runtime_patches/` custom-node plugin (`EmiliaRelativeGarmentSEGS`, opt-in `EmiliaGuidanceInterval`, and source-verified runtime hooks) plus `comfyui_core.patch` (7 core files), `ipadapter_plus.patch`, `impact_pack.patch`, and `impact_subpack.patch`. Base commits are pinned in `models_manifest.json`.
  - `assets/`: `official_face_center_clean.png` plus 10 crops in `assets/official_references/` (`official_face_center_clean.png`, `official_references/emilia_official_face_3q.png`, and `official_references/emilia_official_skirt_and_bodice.png` are wired into production graphs).
  - `tests/`: 9 standalone top-level test modules (`tests/test_*.py`), `tests/conftest.py`, and 5 ComfyUI operator unit modules (`tests/comfy_core/test_*.py`).
  - `scripts/`: 10-seed benchmark round runner (`benchmark_architecture_iterations.py`), evaluator (`evaluate_architecture_iteration.py`), and shared PowerShell Python resolver (`EmiliaPython.ps1`).
- **Root Launchers & Config**:
  - `render-emilia-quality.ps1`: PowerShell shortcut for `emilia render` (`-Seed`, `-Preset`, `-Pag`, `-AutoGate`).
  - `start-comfyui.ps1`: Interactive GUI server launcher (`-Listen`, `-Port`, default `127.0.0.1:8188`).
  - `ollama_comfyui_bridge.py`: Thin CLI bridge delegating Chinese ideas to `emilia idea`.
  - `config.example.toml` & `models_manifest.json`: Portable TOML configuration template; manifest of 8 required publicly-downloadable models (`waiIllustriousSDXL_v170`, `sdxl-vae-fp16-fix`, `2xNomosUni_esrgan_multijpg`, `Anzhc Face seg 640 v2 y8n`, `sam_vit_b`, `face_yolov8n`, `hand_yolov8n`, `yolov8n-pose`), reference assets, pinned commits/patches, and the inference `python_env` (Python 3.13, `torch==2.13.0` cu130 index, `requirements-inference.txt`).
  - `requirements-inference.txt`: Exact `name==version` pins of the inference interpreter (ComfyUI + Impact Pack/Subpack requirements at the pinned commits). Bumping a pinned commit or package updates this file in the same commit.
  - `gpu_profile.py` & `install-gpu-profile-task.ps1`: Optional CMP 40HX safe sustained-load profile (`175 W`, unlocked stock clocks `+0/+0 MHz`, `100%` fan) and versioned, ACL-audited `%ProgramData%\EmiliaGPUProfile` SYSTEM scheduled task.
- **`app/`** (Git-Ignored External ComfyUI Runtime Subtree):
  - Upstream ComfyUI checkout (`Comfy-Org/ComfyUI`, retaining its own `app/.git`) plus custom nodes (`comfyui-ipadapter-plus`, `comfyui-impact-pack`, `comfyui-impact-subpack`), each pinned to a commit in `models_manifest.json` and modified by the matching `patches/*.patch`. `emilia doctor` verifies both.
  - On a new machine `python -m emilia_studio.cli setup --bootstrap --install-deps` creates this subtree from the manifest; `setup --sync` (implied by `--bootstrap`) syncs top-level `assets/`, the patch plugin, `workflows/`, and runtime tests into `app/`.
  - When modifying anything inside `app/comfy/` or `app/nodes.py`, also follow `app/AGENTS.md` and regenerate `patches/comfyui_core.patch`.
---

## 2. Hardware, Memory, and Process Isolation Rules

Target workstation baseline: **8 GiB NVIDIA CMP 40HX (Turing, compute capability 7.5)** + **Intel Xeon E5-2690 v2 (10C/20T)** on Windows with bounded system commit limits. All models remain on `D:` drive (never store heavy weights on `C:` SSD).

1. **Mandatory Server Flags**:
   - Always launch headless ComfyUI stages with:
     `--reserve-vram 0.8 --fp16-vae --disable-pinned-memory --mmap-torch-files --preview-method none --disable-api-nodes` plus stage-specific `--disable-all-custom-nodes --whitelist-custom-nodes` and environment flags `EMILIA_HEADLESS_FAST_BOOT=1`, `EMILIA_FP16_UPSCALER=1`, `EMILIA_FAST_TILED_VAE=1` (pairing `sdxl-vae-fp16-fix.safetensors`, single-pass feathered tiled VAE, and FP16 `channels_last` RealESRGAN).
   - Interactive GUI launcher `start-comfyui.ps1` retains `--fp32-vae --mmap-torch-files --preview-method latent2rgb`.
   - Do **not** enable pinned memory or static VRAM modes (`--disable-dynamic-vram`); historical trials exhausted the Windows commit limit regardless of free physical RAM.
2. **Two-Stage Process Isolation**:
   - **Stage 1 (`native`)** loads `waiIllustriousSDXL_v170.safetensors` + `sdxl-vae-fp16-fix.safetensors` (pure checkpoint by default: `lora=0.0`, `ipadapter=0.0`, `skirt_ipa=0.0`, skipping `CLIP-ViT-H` + IPAdapter + LoRA unless explicitly overridden):
     - Pass 1 `832×1216` (28 steps, `euler_ancestral` `normal`, CFG 5.0, `RescaleCFG 0.7`) $\rightarrow$ 1-pass FP16-fix tiled VAE + aspect-preserving Lanczos bridge $\rightarrow$ Pass 2 `1152×1728` (18 steps, `dpmpp_2m` `beta`, CFG 4.5, denoise 0.40).
   - **Stage 2 (`finish`)** loads `waiIllustriousSDXL_v170.safetensors` + `sdxl-vae-fp16-fix.safetensors` + `Anzhc Face seg 640 v2 y8n.pt` + `hand_yolov8n.pt` + SAM (`sam_vit_b_01ec64.pth`) + optional pre-finish `eye_repair` + `FaceDetailer` (768/1024, crop 1.6, denoise 0.28, `drop_size: 48`, `segm_detector_opt` anime face segmentation) + `DetailerForEach` (hands crop 2.0, 512/1024, denoise 0.40, `noise_mask_feather: 8`) + FP16 `channels_last` native 2× `2xNomosUni_esrgan_multijpg.safetensors` directly to `2304×3456` (no 4×→0.5× downsample).
   - Pure-checkpoint default runs (zero `CLIP-ViT-H` / IPAdapter) share one ComfyUI process across Stage 1 and Stage 2 after `POST /free {"unload_models": false, "free_memory": true}` and a live Windows commit headroom guard (`>= 5.0 GiB`, audited peak `23.02 / 25.38 GiB`); opt-in IPAdapter runs, `--isolate-stages`, or low-headroom hosts automatically isolate Stage 1 and Stage 2 into separate sequential child processes.
3. **Zero-VRAM Pre-Flight & Inspection**:
   - **Ollama**: Must always be invoked with `"options": {"num_gpu": 0, ...}` and `"keep_alive": 0` so LLM weights never touch GPU VRAM.
   - **QualityInspector**: All YOLO inference (`face_yolov8n.pt`, `hand_yolov8n.pt`, `yolov8n-pose.pt`) in `inspection_worker.py` / `inspector.py` MUST explicitly run on `device="cpu"`.
4. **No Unsupported Kernel or CLIP-Skip Experiments**:
   - Do not install xFormers, Triton, SageAttention, or FP8/INT8 quantization kernels for this Turing GPU. PyTorch native memory-efficient SDPA is optimal on CC 7.5.
   - Do not insert `CLIPSetLastLayer`: ComfyUI's `SDXLClipModel` (`app/comfy/sdxl_clip.py`) natively initializes both `clip_l` and `clip_g` at penultimate `layer_idx = -2` (WebUI CLIP Skip 2), matching Illustrious-XL's training setup.
   - Do not re-enable `UltimateSDUpscale` or `TiledDiffusion` in `app/custom_nodes/`; their audited disabled copies reside in `temp/community_quality/*-tested-disabled/` so global sampler hooks stay clean.

---

## 3. Workflow & Quality Invariants

1. **Single Source of Truth for Workflows**:
   - Do not proliferate ad-hoc static JSON copies for minor seed, weight, or resolution tweaks. Use `EmiliaWorkflowBuilder` in `emilia_studio/workflows.py`.
   - Default calls to `build_native(seed=20261027, pag=False)` and `build_finish(image_path="emilia_selected_native.png", seed=20261027, pag=False)` **must remain 100% key-and-value identical** to `workflows/api/emilia_native.api.json` and `workflows/api/emilia_finish.api.json` (synced to `app/emilia/` by `setup --sync`). An intentional default change regenerates the canonical files from the builder in the same commit and is recorded in `PROGRESS.md`; `emilia workflows` exits `2` on any other drift.
   - Every detailer sets `noise_mask_feather` explicitly and keeps paste-back `feather: 12`: `FaceDetailer` (node `21`) uses `0` and the hand `DetailerForEach` (node `28`) uses `8` (DifferentialDiffusion soft mask).
2. **Bit-Exact Pixel Reproducibility (v3.0 Phase B Baseline)**:
   - For fixed seed `20261027` (`pag=False`, `strict_seed_lock=True`), lossless performance or structural changes must preserve exact decoded PNG SHA-256 hashes (`hashlib.sha256(Image.open(p).tobytes()).hexdigest()`):
     - Native (`1152×1728`): `989fb2997e4a361fffbc805d70fa496e05aed532c6439a4cda4fd01e913e2bcd`
     - Final (`2304×3456`): `3cd0df82cb30ee903f53f097c96a0981b1fb5a66bd9a45e5dca43a39151cb5f9`
   - If a hash differs, first rule out the hardware: `python gpu_profile.py status` shows whether the clock offsets are active, and `gpu_profile.py reset` (elevated) removes them for a control run.
3. **Quality Gate Operating Rule**:
   - Never upscale malformed anatomy or unaccepted eye repairs in unattended creative mode (`--auto-gate`).
   - `QualityInspector` flags `multiple_subjects` (`face_count > 1` on solo prompts), missing faces, and (on `full_body` upright prompts under `--auto-gate` or `inspect --require-full-body-pose`) seated, kneeling or cropped-foot poses (`yolov8n-pose.pt`; face-height body proportions on the best-supported person box) as `reject_seed`. Lying flat seen from above is not detectable from 2D keypoints.
   - It flags heterochromia (`heterochromia_score > 32.0°`) or non-violet irises (`hue` outside `[250°, 302°]`) as `repair_eyes`, routing through `build_eye_repair(...)` (`lora_strength >= 0.25`, `denoise=0.42`, no upscale) inside Stage 2 and re-inspecting before finishing. An eye with fewer than 8 iris pixels is unmeasured (`eye_color_verified=false`), never reported as violet and never repaired.
   - In default fixed-seed mode (`strict_seed_lock=True`), `QualityInspector` records full diagnostics into the `.run.json` receipt and SQLite ledger without altering execution flow or pixel hashes.
---

## 4. Verification & Testing Requirements

Before completing any code or workflow change, run the unit test suite with the configured inference interpreter (`emilia config show` → `conda_python`; on the reference workstation `D:\conda-data\envs\comfyui\python.exe`):

```powershell
$Py = '<conda_python>'
# 1. Run the top-level Emilia Studio unit suite
& $Py -m pytest tests/

# 2. Run the full ComfyUI runtime unit suite in app/tests-unit/comfy_test/ (after `setup --sync`)
& $Py -m pytest app/tests-unit/comfy_test/

# 3. Verify CLI health (doctor, workflows, and SQLite ledger)
& $Py -m emilia_studio.cli doctor
& $Py -m emilia_studio.cli workflows
& $Py -m emilia_studio.cli ledger stats
```

## 5. Git & Repository Hygiene

- Never commit model weights (`*.safetensors`, `*.pth`, `*.pt`, `*.task`), local Conda environments (`env/`), runtime caches (`cache/`, `temp/`), SQLite databases (`*.sqlite3`, `*.db`), or generated image outputs (`app/output/`).
- Keep `config.toml` local-only (ignored by Git); commit schema changes to `config.example.toml`.
- Document every workflow, quality, or performance finding in `PROGRESS.md` and `workflows/WORKFLOW_DECISIONS.txt` with exact seed numbers, wall times, and decoded pixel SHA-256 hashes.
