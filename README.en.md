# Emilia Studio (v3.0.0)

<div align="center">

**[简体中文](README.md) | English**

*A single-profile WAI Illustrious-XL character illustration pipeline for 8 GiB GPUs: declarative workflow builder, commit-guarded unified/isolated scheduling, Pass 1 Best-of-N candidate selection, CPU-only quality gate, and SQLite experiment ledger.*

</div>

---

## Overview

Emilia Studio orchestrates `2304×3456` character illustrations of Emilia (Re:Zero) on top of [ComfyUI](https://github.com/Comfy-Org/ComfyUI). The reference machine is an **NVIDIA CMP 40HX (8 GiB, Turing CC 7.5 mining card) + Intel Xeon E5-2690 v2 with a bounded Windows commit limit**, and every architectural decision targets bounded VRAM, bounded system commit, and deterministic output quality:

- **Pure-checkpoint zero-LoRA / zero-IPAdapter default pipeline (v3.0)**: upgrading to `waiIllustriousSDXL_v170.safetensors` natively reproduces Emilia's canonical and alternate outfits without external LoRAs or `CLIP-ViT-H` / IPAdapter, saving `~4.46 GiB` of Stage 1 model loads. `models_manifest.json` now requires **8 100% publicly downloadable models (`~7.6 GiB`)** — no manual private LoRAs needed.
- **Commit-audited adaptive process scheduling**: pure-checkpoint runs call `POST /free` after Stage 1 and check live Windows commit headroom (`>= 5.0 GiB`). When headroom is sufficient, Stage 2 reuses the same ComfyUI process (`~144 s` CLI wall time); on tight headroom, `--isolate-stages`, or opt-in IPAdapter, Stage 2 automatically runs in a separate isolated child process.
- **Deterministic controller + pinned runtime**: `emilia_studio/` (wheel and `emilia.exe`) ships orchestration, the declarative workflow builder, CPU inspection, and ledger — zero inference dependencies. `app/` is ComfyUI plus three custom nodes at pinned commits modified by `patches/*.patch`, verified by `emilia doctor`. The same arguments always emit the exact same graph, never mutating silently based on installed files.

---

## Single Canonical Pipeline

`render`, `batch`, `idea`, `render-emilia-quality.ps1`, and `ollama_comfyui_bridge.py` all drive the same multi-scale pipeline (legacy `quality`/`ultra` profiles and `--preview` were removed in v3.0):

| Stage | Configuration |
| :--- | :--- |
| Stage 1 Native | Pure `waiIllustriousSDXL_v170.safetensors` (default `lora=0`, `ipadapter=0`, `skirt_ipa=0`): Pass 1 `832×1216`, 28 steps `euler_ancestral`/`normal`, CFG 5.0, `RescaleCFG 0.7` (optional `--candidates N` Pass 1 Best-of-N) → single-pass `sdxl-vae-fp16-fix` tiled VAE + center-crop Lanczos → Pass 2 `1152×1728`, 18 steps `dpmpp_2m`/`beta`, CFG 4.5, `denoise 0.40` |
| Stage 2 Finish | `FaceDetailer` (`segm/Anzhc Face seg 640 v2 y8n.pt` anime contour segmentation, `768/1024`, crop `1.6×`, `denoise 0.28`, `drop_size 48`, `noise_mask_feather 0`); SAM hands crop `2.0×`, `512/1024`, `denoise 0.40`, soft mask (`noise_mask_feather 8`, dilated `12 px`); FP16 `channels_last` native 2× `2xNomosUni_esrgan_multijpg.safetensors` directly to `2304×3456` |
| Creative Controls | 6 built-in scene presets, 5 outfits (rendered without LoRA bleed), 6 angles, Puck companion, ice magic, CPU-only Ollama Chinese idea compilation, `--candidates N` Pass 1 Best-of-N |
| Process Scheduling | Reuse one process only after a successful `/free` and known Windows commit headroom `>= 5.0 GiB`; isolate when `/free` fails, headroom is unknown or low, `--isolate-stages` is set, or IPAdapter is enabled |

---

## Pipeline

```mermaid
flowchart TB
    IN["Preset / --prompt / emilia idea (CPU-only Ollama)"] --> C{"--candidates N > 1 ?"}
    C -- "yes" --> P1C["N fast Pass 1 previews (832×1216, ~15–26s each)<br/>Deterministic CPU QualityInspector ranking"] --> P2
    C -- "no" --> P1["Pass 1 (832×1216, 28 steps euler_ancestral)"] --> P2
    P2["Pass 2 Hires.fix (1152×1728, 18 steps dpmpp_2m/beta)"] --> G{"CPU inspection<br/>YOLOv8n face / hand / pose + HSV iris hue"}
    G -- "default strict_seed_lock: record only" --> CG
    G -- "--auto-gate: reject_seed" --> R["seed +1000 retry (≤ --max-retries, default 2)"] --> P1
    G -- "--auto-gate: repair_eyes" --> CG
    CG{"POST /free + Windows commit headroom >= 5.0 GiB<br/>and no IPAdapter / --isolate-stages ?"}
    CG -- "yes: reuse process" --> S2
    CG -- "no: exit Stage 1, launch isolated Stage 2" --> S2
    subgraph S2["Stage 2: Refinement & Native 2× Upscale"]
        E["optional eye repair denoise 0.42 (no upscale) → reinspect"] --> F
        F["FaceDetailer (Anzhc Face Segm v2) → SAM soft-mask hands → 2xNomosUni native 2×"]
    end
    F --> O["2304×3456 PNG + sibling .run.json + SQLite ledger"]
```

- Default pure-checkpoint runs require `1` ComfyUI cold start (`2` when commit headroom or options trigger Stage 2 isolation); Stage 2 reads Stage 1 outputs directly through `[output]` references without upload or copy.
- Each seed writes its sibling `.run.json` receipt and ledger row as soon as it finishes or is rejected; the receipt includes the runtime fingerprint and quality-gate decision.
- Every graph enforces a total deadline `stage_timeout_s=900` and a current-prompt event silence watchdog `stall_timeout_s=300`; timeouts terminate only the child process Emilia started.
- Headless `SaveImage` uses PNG compression 0 for `01_`/`02_`/`eye_repair_` intermediates, 1 for other headless outputs, and 4 in the GUI; decoded pixels are identical.

---

## Quality Gate

`QualityInspector` runs `face_yolov8n`, `hand_yolov8n`, and `yolov8n-pose` strictly on the CPU and never touches VRAM.

| Check | Action | Active when |
| :--- | :--- | :--- |
| No face, or multiple faces on a solo prompt | `reject_seed` | `--auto-gate` |
| Seated/kneeling/cropped full body (face ratio > 0.165, ankle confidence < 0.30, hip y > 0.60, ankle y < 0.68; in face heights: < 3.05 below the hips, or < 6.3 tall with shin drop ≥ 1.6 × thigh drop, or < 5 tall with unreliable hips) | `reject_seed` | `full_body` + `--auto-gate`; or `inspect --require-full-body-pose` |
| Iris hue difference > 32°, or either eye outside `[250°, 302°]` | `repair_eyes` | `--auto-gate` |
| Garment colors, corner watermark stroke density | recorded only | never changes the flow |

- Iris localization prefers COCO eye keypoints from the same CPU pass and falls back to a face-geometry prior; candidates are extracted from a ≤ `384×384` working image while hue is measured on original pixels.
- An eye with fewer than 8 iris pixels is marked unmeasured (`eye_color_verified=false`): neither verified violet nor repaired.
- Limits: COCO keypoints are not an anime-specific landmark model; hair ornaments, occlusion, tiny or warm irises may remain unmeasured. The pose gate selects the face-containing person box with the best-supported leg keypoints; a figure lying flat seen from above has a standing-like 2D skeleton and is handled by the negative prompt rather than keypoints.
- A repaired native is reinspected and never upscaled after a failed gate. Without `--auto-gate`, all findings are recorded into `.run.json` without changing execution flow or pixels.

---

## Quick Start

### 1. Install

```powershell
git clone https://github.com/just1cez/emilia_studio.git; cd emilia_studio
python -m pip install -e .                                   # controller: aiohttp / numpy / Pillow
conda create -n comfyui python=3.13                          # inference environment (a venv works too)
emilia config init --root-dir . --app-dir ./app --python <inference-env>/python.exe

emilia setup --bootstrap --install-deps   # clone ComfyUI and the 3 custom nodes at pinned manifest commits,
                                          # apply patches, sync app/, then install pinned torch (cu130;
                                          # EMILIA_TORCH_INDEX_URL overrides index) and requirements-inference.txt
emilia pull all          # resumable, SHA-256 verified download of all 8 public required models (~7.6 GiB; zero manual downloads)
emilia doctor            # verifies commits, patches, dependency-version drift, and models
```

`--bootstrap` is idempotent: checkouts already at their pinned commit and already-applied patches are skipped; checkouts on another commit with local changes fail without discarding local changes. `--install-deps` invokes pip only when installed versions differ from pins. `idea` and the bridge script also need [Ollama](https://ollama.com) with `ollama pull qwen3.5:9b`; behind a TUN fake-ip proxy Ollama may reject downloads with `redirect target not allowed ... non-public 198.18.x.x`, in which case start `ollama serve` with `HTTPS_PROXY` set.

Running `emilia` without arguments opens the interactive shell (`help <command>`, `exit`).

### 2. Render

```powershell
# Built-in scene + automatic quality gate
emilia render --preset rose-garden --auto-gate

# Outfit / angle / Puck / ice magic combinations
emilia render --preset crystal-sanctuary --puck --magic ice --auto-gate
emilia render --preset royal-portrait --outfit nightgown --angle three-quarter --auto-gate

# Pass 1 Best-of-N: generate 3 fast 832x1216 previews, promote the best seed through Pass 2 + Stage 2
emilia render --preset sunset-terrace --outfit sanctuary --magic blizzard --candidates 3 --auto-gate

# Chinese idea compiled by CPU-only Ollama
emilia idea "爱蜜莉雅站在飘雪的月光庭院里微笑，双手轻捧冰晶花" --outfit cloak --magic blizzard --auto-gate

# Multi-seed batch
emilia batch --preset rose-garden --seed 20261027 --count 4 --auto-gate

# Baseline reproduction (bit-exact with the v3.0 hashes below)
.\render-emilia-quality.ps1 -Seed 20261027
```

Exit codes: `0` success; `2` rejected by quality gate (including any seed in a batch); `1` failure; `130` interrupted.

### 3. Inspect and Archive

```powershell
emilia inspect app/output/emilia/default/03_finished_2x_00001_.png --stage final --require-full-body-pose
emilia compare <a.png|a.run.json> <b.png|b.run.json> [--json]
emilia gallery --limit 10 [--open 1]
emilia export ./deliverables [--image <png|run.json>]
emilia ledger stats | recent | compare --round-a 1 --round-b 5 | ingest --refresh
emilia benchmark --limit 10 [--run --seed 20261027]
emilia clean --older-than-hours 1 [--dry-run]     # active renders hold an OS file lock and are never removed
```

---

## CLI Reference

### Commands

| Command | Description |
| :--- | :--- |
| `render` | Single-seed complete render. `--seed` defaults to the preset seed or `20261027` |
| `batch` | Multi-seed batch. `--seeds A B C`, or `--seed S --count N` (default 2) |
| `idea` | Chinese idea → CPU-only Ollama → render (random seed if omitted). `--style anime\|illustration\|cinematic` |
| `inspect` | CPU inspection of one image. `--stage native\|final`, `--framing`, `--require-full-body-pose` |
| `compare` / `gallery` / `export` | Side-by-side metrics; recent outputs; export bundle with native, receipt, and embedded workflow |
| `ledger` / `benchmark` | `ingest\|stats\|recent\|compare`; historical timing summary or a live benchmark run |
| `workflows` | Verifies the 2 default builder calls equal their canonical graphs (exit `2` on drift); `--sync-visual` rewrites GUI finish workflow |
| `setup` / `doctor` / `pull` | Runtime bootstrap & `--sync`; environment health check; model downloader |
| `config init\|show\|set\|path` | TOML configuration. `set` accepts path keys and `comfy_host`, `comfy_port`, `quality_port`, `ollama_base`, `ollama_model` |
| `presets` / `outfits` | 6 scene presets (`rose-garden`, `sunset-terrace`, `crystal-sanctuary`, `moonlit-balcony`, `royal-portrait`, `snowy-capital`); 5 outfits (`--framing` previews prompt) |
| `clean` / `shell` / `banner` | Temp cleanup; interactive shell; banner |

### Render Options (`render` / `batch` / `idea`)

| Option | Description |
| :--- | :--- |
| `--preset NAME` / `--prompt TEXT` | Scene preset or custom positive prompt (mutually exclusive; omitted on `idea`) |
| `--auto-gate` / `--max-retries N` | Enable quality gate, seed retry, and eye repair; retry limit defaults to 2 |
| `--candidates N` | Generate `N` Pass 1 (`832×1216`) previews (`1..16`, default `1`) and promote the top CPU-ranked seed through Pass 2 + Stage 2 |
| `--isolate-stages` | Force Stage 1 and Stage 2 into separate ComfyUI child processes even without IPAdapter |
| `--pag` | `PerturbedAttentionGuidance` (scale `0.8`; one extra UNet pass per step) |
| `--port N` | Stage server port (default: configured `quality_port`, 8199) |
| `--steps` / `--face-steps` / `--hand-steps` | Pass 1 / face / hand step overrides |
| `--guidance-interval [SIGMA]` | Stage 1 runs the conditional pass only (no CFG) once `sigma <= SIGMA` (default `0.35`); ~1.3× faster sampling, pixels change |
| `--outfit` `--angle` `--puck` `--magic` | `royal\|cloak\|frozen-bond\|sanctuary\|nightgown`; `auto\|front\|three-quarter\|side\|high-angle\|low-angle`; `none\|ice\|blizzard` |
| `--reference-mode single\|paired` | Reference mode when opt-in IPAdapter is enabled (top-cropped front face, or averaged front + three-quarter embeddings) |
| `--hires-bridge lanczos\|anime` | Pass 1→2 pixel bridge |
| `--checkpoint` `--garment-region` `--upscaler` `--secondary-upscaler` `--upscale-blend` | Checkpoint override; brooch/bodice/full-garment geometry-prior detailer; primary/secondary upscaler and blend |

---

## Configuration

Precedence: `EMILIA_*` environment > `--config` / `EMILIA_CONFIG_TOML` > user config (`%APPDATA%\EmiliaStudio\config.toml`, directory overridable via `EMILIA_CONFIG_DIR`) > checkout `config.toml`. Relative TOML paths resolve beside that file. See [`config.example.toml`](config.example.toml) for the full template and environment variables.

| Section | Keys |
| :--- | :--- |
| `[paths]` | `root_dir` `app_dir` `output_dir` `temp_dir` `workflows_dir` `visual_workflows_dir` `conda_python` `ollama_exe` `resources_dir` |
| `[services]` | `comfy_host` `comfy_port` `quality_port` `ollama_base` `ollama_model` `stage_timeout_s` `stall_timeout_s` (≤0 disables) |
| `[models]` | `lora_name` (used only when a non-zero LoRA strength is explicitly requested; legacy `ultra_lora_name` accepted; missing file fails, no fallback) |

---

## Reproducibility Baseline

Seed `20261027`, `pag=False`, no `--auto-gate`; decoded-pixel SHA-256 (`hashlib.sha256(Image.open(p).tobytes())`):

| Run | Native (`1152×1728`) | Final (`2304×3456`) | Reference Timing (CMP 40HX) |
| :--- | :--- | :--- | :--- |
| **`emilia render --seed 20261027` (v3.0 default)** | `989fb2997e4a361fffbc805d70fa496e05aed532c6439a4cda4fd01e913e2bcd` | `3cd0df82cb30ee903f53f097c96a0981b1fb5a66bd9a45e5dca43a39151cb5f9` | `~144 s` unified CLI wall (`~70 s` native + `~49 s` finish) |

These hashes hold only on the reference workstation (CMP 40HX, PyTorch 2.13.0+cu130, cuDNN 9.20, and the exact pins in `requirements-inference.txt`); another GPU, driver, or library version changes pixels, so record a fresh baseline on new hardware. If a hash differs here, check hardware state first (`python gpu_profile.py status`; elevated `gpu_profile.py reset` restores driver defaults for a control run). Historical Phase A / `ultra` / `quality` hashes are logged in [PROGRESS.md](PROGRESS.md).

---

## Tuning Rationale (Controlled A/Bs + Local Source Checks)

- **Checkpoint & zero-LoRA/IPAdapter comparison (Phase 28 Exp B1)**: 4-scene controlled A/B comparing `NoobAI-XL v1.1` (eps), `NoobAI-XL Vpred v1.0` (v-pred + ZSNR), and `waiIllustriousSDXL_v170` with zero LoRA and zero IPAdapter. `WAI v17.0` rendered all 4 scenes with Emilia's royal dress and purple V-cuff ankle boots without LoRA/IPAdapter, while eliminating outfit bleed on `frozen-bond` and `nightgown` and dropping `~4.46 GiB` of Stage 1 auxiliary models.
- **Native 2× upscaler (Phase 28 Exp B2)**: 1:1 `2304×3456` crop comparison of `2xNomosUni_span_multijpg_ldl`, `RealESRGAN_x4plus_anime_6B` (4×→0.5×), and `2xNomosUni_esrgan_multijpg`. Native 2× `2xNomosUni_esrgan_multijpg` preserved delicate cheek blush strokes and hair gradients while removing the `4608×6912` intermediate tensor and `ImageScaleBy` downsample.
- **Anime face segmentation (Phase 28 Exp B3)**: `Anzhc Face seg 640 v4 y11n` hallucinated 13 white roses as small faces on `seed=20261027` (`207.9 s` finish); `segm/Anzhc Face seg 640 v2 y8n.pt` with `drop_size=48` gave zero false positives and the highest true-face confidence (`0.904`).
- **CLIP skip**: ComfyUI's `SDXLClipModel` (`app/comfy/sdxl_clip.py`) natively takes the penultimate layer of both `clip_l` and `clip_g` (WebUI CLIP Skip 2), matching Illustrious-XL training. Graphs omit `CLIPSetLastLayer`.
- **RescaleCFG vs PAG**: at runtime `RescaleCFG` (`sampler_cfg_function`) executes before PAG (`sampler_post_cfg_function`) regardless of node order; PAG's term bypasses RescaleCFG variance damping, so its scale stays conservative (`0.8`).
- **Detailer budgets** ([Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)): under `guide_size_for=bbox`, crops scale by `guide_size / min(bbox)` clamped by `max_size`, so crop factors stay tight (`1.6×` face, `2.0×` hands). `feather` only affects paste-back; hands set `noise_mask_feather: 8` (`DifferentialDiffusion` soft mask) to avoid latent seams while `FaceDetailer` explicitly keeps `0`.
- **Prompt hygiene**: avoids CLIP bag-of-words concept leaks (`thin purple hem trim`, `yellow emblem` instead of frame/bird triggers); upright posture negatives (`sitting, kneeling, lying, on back`) are kept only when the scene requests standing or walking.

---

## Runtime & Memory Optimizations

- **Unified pure-checkpoint reuse & commit guard** (`engine.py`): executes `POST /free {"unload_models": false, "free_memory": true}` between Stage 1 and Stage 2 (lowering 3-seed batch peak commit to `23.02 / 25.38 GiB`) and reuses one process whenever Windows commit headroom is `>= 5.0 GiB`, falling back automatically to isolated Stage 2 otherwise.
- **Default FP16 VAE / single-pass tiled VAE / FP16 upscaler**: `sdxl-vae-fp16-fix.safetensors` + single-pass feathered tiled VAE (`EMILIA_FAST_TILED_VAE=1`) + FP16 `channels_last` upscaler (`EMILIA_FP16_UPSCALER=1`).
- **Core, SAM & IPAdapter patches** (`comfyui_core.patch`, `impact_pack.patch`, `impact_subpack.patch`, `ipadapter_plus.patch`): direct VAE destination writes and tiled accumulation, `tiled_scale_multidim` mask reuse, 256-row L3-blocked `float32↔uint8`, PyAV-free static PNG load, storage-deduplicated `RAMPressureCache` accounting, Windows `PrefetchVirtualMemory` sequential prefetch; SAM `meta + mmap + assign` loading, feature caching, and zero-detection short-circuit; opt-in IPAdapter `(k, v)` precomputation and broadcast spatial masks.
- **Boot & orchestration** (`engine.py`, `inspector.py`, `app/main.py`, `app/nodes.py`): per-stage custom-node whitelists, 13 essential `comfy_extras` under headless fast boot, `<1 ms` exclusive port check and log-driven readiness, background CPU YOLO warm-up and Stage 2 weight read-ahead during Stage 1 sampling.

---

## Repository Layout

```text
emilia_studio/       controller: cli / commands / tui / config / _version / workflows / compiler / engine / inspector / inspection_worker / ledger / runtime_env
workflows/api/       2 canonical graphs (emilia_native / emilia_finish, builder-verified) + 29 archived experiments in archive/
workflows/visual/    Emilia_01..10 GUI workflows (09 rewritten by workflows --sync-visual)
workflows/reports/   ablation, image-quality and hardware reports; WORKFLOW_DECISIONS.txt is the decision record
patches/             4 git patches + emilia_runtime_patches (EmiliaRelativeGarmentSEGS, EmiliaGuidanceInterval, source-signature checks)
assets/              official_face_center_clean.png + 10 design crops in official_references/
scripts/             10-seed benchmark runner/evaluator, shared PowerShell interpreter resolver (EmiliaPython.ps1)
tests/               9 top-level modules + 5 operator modules in comfy_core/
packaging/           PyInstaller spec and Windows build script
render-emilia-quality.ps1 · start-comfyui.ps1 · ollama_comfyui_bridge.py · gpu_profile.py · install-gpu-profile-task.ps1
config.example.toml · models_manifest.json (8 public required models, references, pinned commits and patches, inference torch build) · requirements-inference.txt (exact inference-environment pins)
```

`app/` is ignored by Git. It is an upstream checkout with tracked patches; upgrading ComfyUI or a custom node requires regenerating its patch.

### Optional CMP 40HX Safe GPU Profile & Scheduled Task

[gpu_profile.py](gpu_profile.py) defaults to a sustained-load safe profile tailored to the **CMP 40HX mining card**: **`175 W` power limit** (below the 184 W default and 220 W VBIOS ceiling), **unlocked stock boost clocks (`+0/+0 MHz`)**, and **`100%` fan target** (measured `71°C` peak single-seed / `87°C` peak warm back-to-back Best-of-3 with zero resets, eliminating the `Kernel-Power 41` hard resets seen at `220 W +105/+500` inside a desktop chassis).

`install-gpu-profile-task.ps1` auto-resolves the inference Python via `scripts/EmiliaPython.ps1`, stages an ACL-protected versioned Python/pynvml copy under `%ProgramData%\EmiliaGPUProfile\versions\`, and runs it with `-I -S`:

```powershell
.\install-gpu-profile-task.ps1                                                    # elevated (auto-resolves conda_python from config.toml)
.\install-gpu-profile-task.ps1 -Audit                                             # unelevated ACL and task audit
.\install-gpu-profile-task.ps1 -Remove                                            # elevated uninstall
```

Re-run elevated after editing `gpu_profile.py` to update the SYSTEM copy. `-AllowUserWritable` is an explicit insecure opt-out that still fails `-Audit`.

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
- Model weights: their upstream licenses (WAI Illustrious SDXL / Illustrious-XL `fair-ai-public-license-1.0-sd`, `sdxl-vae-fp16-fix` MIT, `2xNomosUni ESRGAN`, `Anzhc Face Segm`, `Ultralytics YOLOv8`, `Segment Anything`, …).
