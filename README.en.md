# Emilia Studio (v3.0.0)

<div align="center">

**[简体中文](README.md) | English**

*A single-profile Illustrious-XL character illustration pipeline for 8 GiB GPUs: declarative workflow builder, two-process isolated rendering, CPU-only quality gate, and SQLite experiment ledger.*

</div>

---

## Overview

Emilia Studio orchestrates `2304×3456` illustrations of Emilia (Re:Zero) on top of [ComfyUI](https://github.com/Comfy-Org/ComfyUI). The target machine is an **NVIDIA CMP 40HX (8 GiB, Turing CC 7.5) + Xeon E5-2690 v2 with a bounded Windows commit limit**. Every design decision follows one constraint: Stage 1 (checkpoint + IPAdapter + CLIP Vision) and Stage 2 (detailers + YOLO + SAM + upscaler) never share a process.

- The controller `emilia_studio/` (wheel and `emilia.exe`) ships orchestration, the workflow builder, inspection, and assets — no inference dependencies.
- The runtime `app/` is ComfyUI plus three custom nodes at pinned commits, modified by `patches/*.patch`; `emilia doctor` verifies both.
- The same arguments always build the same graph: the builder never rewrites a workflow according to installed files; a missing model fails ComfyUI validation.

---

## Single Canonical Pipeline

`render`, `batch`, `idea`, `render-emilia-quality.ps1`, and `ollama_comfyui_bridge.py` all run the same multi-scale pipeline (legacy `quality`/`ultra` split and `--preview` were removed in v3.0):

| Stage | Configuration |
| :--- | :--- |
| Stage 1 Native | Pure `waiIllustriousSDXL_v170.safetensors` (default zero LoRA / zero IPAdapter, saving ~4.46 GiB of model loads): Pass 1 `832×1216`, 28 steps `euler_ancestral`/`normal`, CFG 5.0, `RescaleCFG 0.7` → single-pass `sdxl-vae-fp16-fix` tiled VAE + center-crop Lanczos → Pass 2 `1152×1728`, 18 steps `dpmpp_2m`/`beta`, CFG 4.5, denoise 0.40 |
| Stage 2 Finish | FaceDetailer (`segm/Anzhc Face seg 640 v2 y8n.pt` anime contour segmentation, `768/1024`, crop `1.6×`, `denoise 0.28`, `drop_size 48`); SAM hands crop `2.0×`, `512/1024`, `denoise 0.40`, soft mask (`noise_mask_feather 8`, dilated `12 px`); FP16 `channels_last` native 2× `2xNomosUni_esrgan_multijpg.safetensors` directly to `2304×3456` |
| Creative Controls | 6 built-in scene presets, 5 outfits (cleanly rendered without LoRA bleed), 6 angles, Puck companion, ice magic, Chinese idea compilation, `--candidates N` Pass 1 Best-of-N |
| Process Scheduling | Pure-checkpoint runs share one ComfyUI process across Stage 1 and Stage 2 after `/free` cache release and a `>= 5.0 GiB` Windows commit headroom guard (automatic two-process fallback on low headroom, `--isolate-stages`, or IPAdapter) |

---

## Pipeline

```mermaid
flowchart TB
    IN["Preset / --prompt / emilia idea (CPU-only Ollama)"] --> S1
    subgraph S1["Stage 1 process: every seed"]
        N["native graph (quality, or ultra two-pass)"] --> G{"CPU inspection<br/>YOLOv8n face / hand / pose + HSV iris hue"}
    end
    G -- "default strict_seed_lock: record only" --> S2
    G -- "--auto-gate: reject_seed" --> R["seed +1000 retry (≤ --max-retries, default 2)"] --> N
    G -- "--auto-gate: repair_eyes" --> E
    subgraph S2["Stage 2 process (starts after Stage 1 exits)"]
        E["eye repair denoise 0.42 (no upscale) → reinspect"] --> F
        F["FaceDetailer → SAM hand detailer → RealESRGAN 4× → Lanczos 0.5×"]
    end
    F --> O["2304×3456 PNG + sibling .run.json + SQLite ledger"]
```

- $N$ seeds cost exactly $2$ ComfyUI cold starts; Stage 2 reads Stage 1 outputs through `[output]` references without upload or copy.
- Each seed gets its receipt and ledger row the moment it finishes or is rejected; a later crash never loses earlier results.
- Each graph has a total deadline `stage_timeout_s=900` and a current-prompt event silence deadline `stall_timeout_s=300`; a timeout stops only the child process Emilia started.
- Headless `SaveImage` uses PNG compression 0 for `01_`/`02_`/`eye_repair_` prefixes, 1 for other headless outputs, 4 in the GUI; only file size changes.

---

## Quality Gate

`QualityInspector` runs `face_yolov8n`, `hand_yolov8n`, and `yolov8n-pose` on the CPU and never touches VRAM.

| Check | Action | Active when |
| :--- | :--- | :--- |
| No face, or several faces on a solo prompt | `reject_seed` | `--auto-gate` |
| Seated/kneeling/cropped full body (face ratio > 0.165, ankle confidence < 0.30, hip y > 0.60, ankle y < 0.68; in face heights: < 3.05 below the hips, or < 6.3 tall with shin drop ≥ 1.6 × thigh drop, or < 5 tall with unreliable hips) | `reject_seed` | `ultra` + `full_body` + `--auto-gate`; or `inspect --require-full-body-pose` |
| Iris hue difference > 32°, or an eye outside `[250°, 302°]` | `repair_eyes` | `--auto-gate` |
| Garment colors, corner watermark stroke density | recorded only | never changes the flow |

- Iris localization prefers COCO eye keypoints from the same CPU pass and falls back to a face-geometry prior; candidates are extracted from a ≤ `384×384` working image, hue is measured on original pixels.
- An eye with fewer than 8 iris pixels is unmeasured (`eye_color_verified=false`): neither verified violet nor repaired.
- Limits: COCO keypoints are not an anime face/body model; ornaments, occlusion, tiny or warm irises may stay ambiguous. The pose gate uses the face-containing person box with the best-supported leg keypoints; a figure lying flat seen from above has a standing 2D skeleton and is not detected (the negative prompt handles it); a standing figure shot from above can be rejected, costing one reseed.
- A repaired native is reinspected and never upscaled after a failed gate. Without `--auto-gate` every finding is recorded but execution and pixels are unchanged.

---

## Quick Start

### 1. Install

```powershell
git clone https://github.com/just1cez/emilia_studio.git; cd emilia_studio
python -m pip install -e .                                   # controller: aiohttp / numpy / Pillow
conda create -n comfyui python=3.13                          # inference environment (a venv works too)
emilia config init --root-dir . --app-dir ./app --python <inference-env>/python.exe

emilia setup --bootstrap --install-deps   # clone ComfyUI and the 3 custom nodes at the commits pinned in models_manifest.json,
                                          # apply the patches, sync app/, then install the pinned torch (cu130; EMILIA_TORCH_INDEX_URL
                                          # switches the index) and requirements-inference.txt into the inference environment
emilia pull all          # resumable, SHA-256 verified; the two Emilia LoRAs have no public URL and go into app/models/loras/ by hand
emilia doctor            # commits, patches, dependency-version drift and models
```

`--bootstrap` is rerunnable: checkouts already on their pinned commit and patches already applied are skipped; a checkout on another commit with local changes is an error, never discarded. `--install-deps` calls pip only for versions that differ from the pins. `idea` and the bridge script also need [Ollama](https://ollama.com) with `ollama pull qwen3.5:9b`; behind a TUN fake-ip proxy Ollama refuses the download with `redirect target not allowed ... non-public 198.18.x.x`, so start `ollama serve` with `HTTPS_PROXY` set before pulling.

Running `emilia` without arguments opens the interactive shell (`help <command>`, `exit`).

### 2. Render

```powershell
# Built-in scene + automatic gate
emilia render --preset rose-garden --auto-gate

# Outfit / angle / Puck / ice magic
emilia render --preset moonlit-balcony --outfit nightgown --angle three-quarter --puck --magic ice --auto-gate

# Chinese idea compiled by CPU-only Ollama
emilia idea "爱蜜莉雅站在飘雪的月光庭院里微笑，双手轻捧冰晶花" --outfit cloak --magic blizzard --auto-gate

# Batch: every seed shares one Stage 1 and one Stage 2 process
emilia batch --preset rose-garden --seed 20261027 --count 4 --auto-gate

# Baseline reproduction (bit-exact with the hashes below)
.\render-emilia-quality.ps1 -Seed 20261027
```

Exit codes: `0` success; `2` rejected by the gate (any seed of a batch); `1` failure; `130` interrupted.

### 3. Inspect and archive

```powershell
emilia inspect app/output/emilia/default/03_finished_2x_00001_.png --stage final --require-full-body-pose
emilia compare <a.png|a.run.json> <b.png|b.run.json> [--json]
emilia gallery --limit 10 [--open 1]
emilia export ./deliverables [--image <png|run.json>]
emilia ledger stats | recent | compare --round-a 1 --round-b 5 | ingest --refresh
emilia benchmark --limit 10 [--run --seed 20261027]
emilia clean --older-than-hours 1 [--dry-run]     # a running render holds a file lock and is never removed
```

---

## CLI Reference

### Commands

| Command | Description |
| :--- | :--- |
| `render` | One seed through both stages. `--seed` defaults to the preset seed or `20261027` |
| `batch` | Several seeds. `--seeds A B C`, or `--seed S --count N` (default 2) |
| `idea` | Chinese idea → Ollama → render (random seed). `--style anime\|illustration\|cinematic` |
| `inspect` | CPU inspection of one image. `--stage native\|final`, `--framing`, `--require-full-body-pose` |
| `compare` / `gallery` / `export` | Side-by-side metrics; recent outputs; bundle with native, receipt and embedded workflow |
| `ledger` / `benchmark` | `ingest\|stats\|recent\|compare`; timing summary or one live run |
| `workflows` | Verifies the 2 default builder calls equal their canonical graphs (exit `2` on drift); `--sync-visual` rewrites GUI finish workflow |
| `setup` / `doctor` / `pull` | Manifest check and `--sync`; environment check; model download |
| `config init\|show\|set\|path` | TOML configuration. `set` accepts path keys and `comfy_host`, `comfy_port`, `quality_port`, `ollama_base`, `ollama_model` |
| `presets` / `outfits` | 6 scene presets; 5 outfits (`--framing` previews the prompt) |
| `clean` / `shell` / `banner` | Temp cleanup; interactive shell; banner |

### Render options (`render` / `batch` / `idea`)

| Option | Description |
| :--- | :--- |
| `--preset NAME` / `--prompt TEXT` | Scene preset or custom positive prompt (mutually exclusive; not on `idea`) |
| `--auto-gate` / `--max-retries N` | Gate, seed retry and eye repair; retry limit defaults to 2 |
| `--pag` | `PerturbedAttentionGuidance` (scale `0.8`; one extra UNet pass per step) |
| `--port N` | Stage server port (default: configured `quality_port`, 8199) |
| `--steps` / `--face-steps` / `--hand-steps` | Step overrides |
| `--guidance-interval [SIGMA]` | Stage 1 runs the conditional pass only (no CFG) once sigma <= SIGMA (default 0.35); ~1.3x faster sampling, pixels change |
| `--outfit` `--angle` `--puck` `--magic` | `royal\|cloak\|frozen-bond\|sanctuary\|nightgown`; `auto\|front\|three-quarter\|side\|high-angle\|low-angle`; `none\|ice\|blizzard` |
| `--reference-mode single\|paired` | Top-cropped single face, or averaged front + three-quarter embeddings |
| `--hires-bridge lanczos\|anime` | Pass 1→2 pixel bridge |
| `--checkpoint` `--garment-region` `--upscaler` `--secondary-upscaler` `--upscale-blend` | Checkpoint override; brooch/bodice/full-garment geometry-prior detailer; primary/secondary upscaler and blend |

---

## Configuration

Precedence: `EMILIA_*` environment > `--config` / `EMILIA_CONFIG_TOML` > user config (`%APPDATA%\EmiliaStudio\config.toml`, directory overridable via `EMILIA_CONFIG_DIR`) > checkout `config.toml`. Relative TOML paths resolve beside that file. See [`config.example.toml`](config.example.toml) for the template and every environment variable.

| Section | Keys |
| :--- | :--- |
| `[paths]` | `root_dir` `app_dir` `output_dir` `temp_dir` `workflows_dir` `visual_workflows_dir` `conda_python` `ollama_exe` `resources_dir` |
| `[services]` | `comfy_host` `comfy_port` `quality_port` `ollama_base` `ollama_model` `stage_timeout_s` `stall_timeout_s` (≤0 disables) |
| `[models]` | `lora_name` (legacy `ultra_lora_name` accepted; missing file fails, no fallback) |

---

## Reproducibility Baseline

Seed `20261027`, `pag=False`, no `--auto-gate`; decoded-pixel SHA-256 (`hashlib.sha256(Image.open(p).tobytes())`):

| Run | Native | Final |
| :--- | :--- | :--- |
| `emilia render --seed 20261027` (v3.0 default) | `3b83ca8e5b13678d0fe28952eee99fe96cb6a9983f27d7315d03d5e0d42245a1` | `367f0d23059d4a9ad075383898f9c6e845bf3ad0d257b12286eab3ab1524b4e1` |

These hashes hold only on the reference workstation (CMP 40HX, PyTorch 2.13.0+cu130, cuDNN 9.20, the versions in `requirements-inference.txt`); another GPU, driver or library version changes the pixels, so record a new baseline with the same command on a new machine. If a hash differs here, rule out the hardware first: `python gpu_profile.py status` shows clock offsets; `gpu_profile.py reset` (elevated) removes them for a control run. `ultra` hashes and their history are in [PROGRESS.md](PROGRESS.md).

---

## Tuning Rationale (community docs checked against local source)

- **CLIP skip**: ComfyUI's `SDXLClipModel` (`app/comfy/sdxl_clip.py`) already takes the penultimate layer of both `clip_l` and `clip_g` (WebUI CLIP Skip 2), matching Illustrious-XL training. Graphs contain no `CLIPSetLastLayer`.
- **Quality tags**: the Illustrious-XL v0.1 [model card](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) and [technical report](https://arxiv.org/abs/2409.19946) list `worst/bad/average/good/best quality`, `masterpiece`, and year tags such as `newest`; recommended Euler a, 20–28 steps, CFG 5–7.5. v0.1 was trained on comma-separated Danbooru tags only and handles long prose poorly; CLIP behaves close to a bag of words, so adjacent words such as `purple border` or `hawk` activate the matching Danbooru concepts (frame border, bird).
- **RescaleCFG vs PAG**: at runtime `RescaleCFG` (`sampler_cfg_function`) runs before PAG (`sampler_post_cfg_function`) regardless of node order; PAG's term bypasses RescaleCFG's variance damping, so its scale must stay conservative.
- **IPAdapter** ([cubiq](https://github.com/cubiq/ComfyUI_IPAdapter_plus)): `V only` scales the attention output without changing the attention distribution; `ease in-out` weights transformer layers and is not a time schedule — `start_at/end_at` are. With one reference image `combine_embeds` has no effect.
- **Detailers** ([Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)): with `guide_size_for=bbox` the crop is scaled by `guide_size / min(bbox)` and then clamped by `max_size`, so a large `crop_factor` leaves far fewer face/hand pixels than `guide_size`; `feather` affects only paste-back, while `noise_mask_feather > 0` softens the sampling mask and enables `DifferentialDiffusion` automatically (still loaded under headless fast boot).
- **Prompt hygiene (Phase 19)**: the `ultra` outfit text now says `thin purple hem trim` and `yellow emblem`, the negative bans `border, purple border, framed`, `rose-garden` adds `outdoors, blue sky`, and the negative keeps `sitting, kneeling, lying, on back` only when the scene mentions standing or walking (the compiler removes them for any other scene). Seed `20261027` changed from "purple frame + yellow bird + lying, seen from above" to a standing full body; seated/kneeling seeds still occur and `--auto-gate` catches only some of them.

---

## Lossless Optimizations

All verified to keep decoded pixels unchanged on the fixed seed and the historical 50-image benchmark.

- **IPAdapter** (`ipadapter_plus.patch`): precomputed per-layer `(k, v)` projections with immediate release of `image_proj_model` and `to_kvs` weights (~`808 MiB` saved in `quality`, ~`1,616 MiB` in `ultra`), cross-step `(ip_k, ip_v)` fallback cache, `[B,S,1]` broadcast spatial mask, zero-image negative CLIP Vision embedding, per-step `sigma` scalar.
- **VAE / quantization / upscaler** (`comfyui_core.patch`, 7 files): VAE destination writes and tiled accumulation, `tiled_scale_multidim` mask reuse, 256-row blocked `float32↔uint8`, per-tile GPU transfer in `ImageUpscaleWithModel`, PyAV-free static PNG load, storage-deduplicated `RAMPressureCache` accounting, Windows `PrefetchVirtualMemory` sequential prefetch.
- **SAM / detection** (`impact_pack.patch`, `impact_subpack.patch`): `meta + mmap + assign` loading, feature cache, `soft_empty_cache()` in `SAMWrapper.release_device()`, no GPU transfer for zero detections, no redundant grayscale copies.
- **Boot & orchestration** (`engine.py`, `inspector.py`, `app/main.py`, `app/nodes.py`): per-stage custom-node whitelists, only 13 essential `comfy_extras`, `<1 ms` exclusive port check and log-driven readiness, CPU YOLO warm-up and Stage 2 weight read-ahead during Stage 1 sampling, inspection overlapped with process teardown.

---

## Repository Layout

```text
emilia_studio/       controller: cli / commands / tui / config / _version / workflows / compiler / engine / inspector / inspection_worker / ledger / runtime_env
workflows/api/       2 canonical graphs (emilia_native / emilia_finish, builder-verified) + 29 archived experiments in archive/
workflows/visual/    Emilia_01..10 GUI workflows (09 rewritten by workflows --sync-visual)
workflows/reports/   ablation, image-quality and hardware reports; WORKFLOW_DECISIONS.txt is the decision record
patches/             4 git patches + emilia_runtime_patches (EmiliaRelativeGarmentSEGS, EmiliaGuidanceInterval, source-signature checks)
assets/              official_face_center_clean.png + 10 design crops in official_references/
scripts/             10-seed benchmark runner/evaluator, shared PowerShell interpreter resolver
tests/               9 top-level modules + 5 operator modules in comfy_core/
packaging/           PyInstaller spec and Windows build script
render-emilia-quality.ps1 · start-comfyui.ps1 · ollama_comfyui_bridge.py · gpu_profile.py · install-gpu-profile-task.ps1
config.example.toml · models_manifest.json (11 required models, references, pinned commits and patches, inference torch build) · requirements-inference.txt (exact inference-environment pins)
```

`app/` is ignored by Git. It is not a clean upstream checkout; upgrading ComfyUI or a custom node requires regenerating its patch.

### Optional GPU scheduled task

`install-gpu-profile-task.ps1` stages a protected, versioned Python/pynvml copy under `%ProgramData%\EmiliaGPUProfile\versions\`, runs it with `-I -S`, and audits the ACLs of everything it executes before registering.

```powershell
.\install-gpu-profile-task.ps1 -Python <inference-env>\python.exe   # elevated
.\install-gpu-profile-task.ps1 -Audit                                           # unelevated
.\install-gpu-profile-task.ps1 -Remove                                          # elevated
```

Reinstall after editing the repository script to update the SYSTEM copy. `-AllowUserWritable` is an insecure opt-out and still fails the audit.

---

## Build & Test

```powershell
python -m pip install ".[build]"
powershell -NoProfile -ExecutionPolicy Bypass -File packaging/build_windows.ps1 -Python <inference-env>/python.exe

python -m pytest tests/                        # no GPU needed; cases needing app/ or torch skip themselves
python -m pytest app/tests-unit/comfy_test/    # inference environment, after setup --sync
```

## License

- Controller, workflows, patches and tests: [MIT](LICENSE).
- `app/` (ComfyUI): GPL-3.0.
- Model weights: their upstream licenses (Illustrious-XL under fair-ai-public-license-1.0-sd, RealESRGAN, Ultralytics YOLOv8, Segment Anything, SDXL-Lightning, …).
