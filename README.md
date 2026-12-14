# Emilia Studio (v3.0.0)

<div align="center">

**简体中文 | [English](README.en.md)**

*面向 8 GiB 显存显卡的 WAI Illustrious-XL 角色插画管线：单轨声明式工作流、提交内存守护单/双进程调度、Pass 1 Best-of-N 择优、纯 CPU 质检门禁与 SQLite 实验账本。*

</div>

---

## 项目简介

Emilia Studio 在 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 之上编排《Re:Zero》爱蜜莉雅的 `2304×3456` 角色插画生成。目标参考机为 **NVIDIA CMP 40HX（8 GiB，Turing CC 7.5 矿卡）+ Intel Xeon E5-2690 v2 + 受限的 Windows 提交内存**，围绕低显存、低提交峰值与高画质确定性设计：

- **纯底模零 LoRA / 零 IPAdapter 默认管线（v3.0）**：升级至 `waiIllustriousSDXL_v170.safetensors` 后无需外部 LoRA 或 `CLIP-ViT-H` / IPAdapter 即可稳定还原爱蜜莉雅官服与异服，Stage 1 少载入约 `4.46 GiB` 权重；清单缩减至 **8 个 100% 公开可下载模型（约 `7.6 GiB`）**，不再需要手动放置私有 LoRA。
- **提交内存审计的自适应进程调度**：默认纯底模路径在 Stage 1 与 Stage 2 之间执行成功的 `POST /free` 并检查已知的 Windows 提交内存余量（`>= 5.0 GiB`），满足条件时复用同一个 ComfyUI 进程（单图墙钟约 `144 s`）；`/free` 失败、余量未知或不足、`--isolate-stages` 或启用可选 IPAdapter 时使用双进程隔离。
- **确定性控制器 + 固定 commit 运行时**：顶层 `emilia_studio/`（Wheel 与 `emilia.exe`）只含调度、声明式构建器、CPU 质检与账本，不含推理依赖；`app/` 是固定 commit 的 ComfyUI 与三个自定义节点加 `patches/*.patch` 源码补丁，由 `emilia doctor` 逐项校验。同一参数永远生成同一张图，从不按本机文件暗中改写工作流。

---

## 唯一默认管线

`render`、`batch`、`idea`、`render-emilia-quality.ps1` 与 `ollama_comfyui_bridge.py` 统一走同一套多尺度高画质管线（v3.0 已移除旧 `quality`/`ultra` 分档与 `--preview`）：

| 阶段 | 配置 |
| :--- | :--- |
| Stage 1 原生 | 纯底模 `waiIllustriousSDXL_v170.safetensors`（默认 `lora=0` / `ipadapter=0` / `skirt_ipa=0`）：Pass 1 `832×1216`，28 步 `euler_ancestral`/`normal`，CFG 5.0，`RescaleCFG 0.7`（可选 `--candidates N` Pass 1 择优）→ 单遍 `sdxl-vae-fp16-fix` 分块 VAE + 居中裁切 Lanczos → Pass 2 `1152×1728`，18 步 `dpmpp_2m`/`beta`，CFG 4.5，`denoise 0.40` |
| Stage 2 精修与超分 | `FaceDetailer`（`segm/Anzhc Face seg 640 v2 y8n.pt` 动漫轮廓分割，`768/1024`，裁剪 `1.6×`，`denoise 0.28`，`drop_size 48`，`noise_mask_feather 0`）；手部 SAM 裁剪 `2.0×`、`512/1024`、`denoise 0.40` 软掩码（`noise_mask_feather 8`，外扩 `12 px`）；FP16 `channels_last` 原生 2× `2xNomosUni_esrgan_multijpg.safetensors` 直出 `2304×3456` |
| 创作控制 | 6 个内置场景预设、5 套服装（无 LoRA 串色/串服）、6 种视角、帕克同行、冰魔法、Ollama 纯 CPU 中文创意直出、`--candidates N` Pass 1 择优 |
| 进程调度 | 默认单进程复用 Stage 1+2（`/free` 释放执行缓存 + Windows 提交内存余量 `>= 5.0 GiB` 实时守护）；余量不足、`--isolate-stages` 或启用 IPAdapter 时自动切换双进程隔离 |

---

## 管线流程

```mermaid
flowchart TB
    IN["预设 / --prompt / emilia idea（Ollama 纯 CPU 编译）"] --> C{"--candidates N > 1 ?"}
    C -- "是" --> P1C["Pass 1 轻量候选 N 张（832×1216，~15–26s/张）<br/>CPU QualityInspector 确定性打分择优"] --> P2
    C -- "否" --> P1["Pass 1（832×1216，28 步 euler_ancestral）"] --> P2
    P2["Pass 2 Hires.fix（1152×1728，18 步 dpmpp_2m/beta）"] --> G{"CPU 质检<br/>YOLOv8n face / hand / pose + HSV 虹膜色相"}
    G -- "默认 strict_seed_lock：仅记录" --> CG
    G -- "--auto-gate：reject_seed" --> R["种子 +1000 重跑（≤ --max-retries，默认 2）"] --> P1
    G -- "--auto-gate：repair_eyes" --> CG
    CG{"POST /free + Windows 提交余量 >= 5.0 GiB<br/>且未启用 IPAdapter / --isolate-stages ?"}
    CG -- "是：单进程复用" --> S2
    CG -- "否：退出 Stage 1 后启动独立 Stage 2" --> S2
    subgraph S2["Stage 2：精修与原生 2× 超分"]
        E["可选修眼 denoise 0.42（不超分）→ 复检"] --> F
        F["FaceDetailer（Anzhc Face Segm v2）→ 手部 SAM 软掩码 → 2xNomosUni 原生 2×"]
    end
    F --> O["2304×3456 PNG + 同目录 .run.json + SQLite 账本"]
```

- 纯底模默认路径仅冷启动 `1` 个 ComfyUI 进程（回退隔离时最多 `2` 个）；Stage 2 通过 `[output]` 引用直接读取 Stage 1 落盘文件，不上传、不复制。
- 每个种子在完成或被拒的那一刻写回执并入账本；回执包含运行环境指纹和质检决策；后续种子异常不影响已有结果。
- 每张图有总期限 `stage_timeout_s=900` 与当前任务事件静默期限 `stall_timeout_s=300`；超时只回收自己启动的子进程，从不停止端口上已有的外部服务。
- 无界面 `SaveImage` 对 `01_`/`02_`/`eye_repair_` 中间图用 PNG 压缩级别 0，其余无界面输出级别 1，GUI 保持 4；解码像素完全一致。

---

## 质检门禁

`QualityInspector` 在 CPU 上运行 `face_yolov8n`、`hand_yolov8n`、`yolov8n-pose`，绝不占用显存。

| 检查 | 判定 | 生效条件 |
| :--- | :--- | :--- |
| 无脸，或单人提示词出现多张脸 | `reject_seed` | `--auto-gate` |
| 全身构图跪坐/坐姿/裁脚（脸高比 > 0.165、脚踝置信 < 0.30、髋 y > 0.60、脚踝 y < 0.68；以脸高为单位：髋以下 < 3.05、或身高 < 6.3 且小腿下垂/大腿下垂 ≥ 1.6、或髋点不可靠且身高 < 5） | `reject_seed` | `full_body` + `--auto-gate`；或 `inspect --require-full-body-pose` |
| 双眼色相差 > 32° 或任一眼不在 `[250°, 302°]` | `repair_eyes` | `--auto-gate` |
| 服装颜色、四角水印笔画密度 | 仅记录 | 永不改变流程 |

- 虹膜定位优先使用同一次 CPU 推理得到的 COCO 眼部关键点，不可靠时退回人脸几何先验；候选区域在 ≤ `384×384` 的工作图上提取，色相在原图像素上测量。
- 少于 8 个虹膜像素的眼睛记为未测量（`eye_color_verified=false`），既不算紫瞳也不触发修眼。
- 局限：COCO 关键点不是动漫专用模型；发饰、遮挡、极小或暖色虹膜可能无法辨认。姿态门禁取包含该脸、腿部关键点置信度最高的人体框；俯拍平躺的 2D 骨架与站立相近，无法仅靠关键点检测（靠负面提示词规避）。
- 修眼后必须复检，未通过不放大。未开 `--auto-gate` 时所有结论只写入 `.run.json` 回执，不改变执行流程与像素。

---

## 快速开始

### 1. 安装

```powershell
git clone https://github.com/just1cez/emilia_studio.git; cd emilia_studio
python -m pip install -e .                                   # 控制层：aiohttp / numpy / Pillow
conda create -n comfyui python=3.13                          # 推理环境（venv 亦可）
emilia config init --root-dir . --app-dir ./app --python <推理环境>/python.exe

emilia setup --bootstrap --install-deps   # 按 models_manifest.json 克隆 ComfyUI 与 3 个节点到固定 commit、打补丁、同步 app/；
                                          # 再向推理环境安装固定版本 torch（cu130，可用 EMILIA_TORCH_INDEX_URL 换源）与 requirements-inference.txt
emilia pull all          # 断点续传 + SHA-256 校验，自动下载全部 8 个公开必需模型（约 7.6 GiB，零手动模型）
emilia doctor            # 校验 commit、补丁、依赖版本漂移与模型完整性
```

`--bootstrap` 可重复执行：已在固定 commit 的检出和已打的补丁直接跳过；检出不在固定 commit 且有本地改动时报错，保留本地改动。`--install-deps` 仅在版本与固定值不符时调用 pip。`idea` 与桥接脚本另需 [Ollama](https://ollama.com) 和 `ollama pull qwen3.5:9b`；若代理工作在 TUN fake-ip 模式，Ollama 会以 `redirect target not allowed ... non-public 198.18.x.x` 拒绝下载，启动 `ollama serve` 时带上 `HTTPS_PROXY` 即可。

无参数运行 `emilia` 进入交互式终端（`help <子命令>`，`exit` 退出）。

### 2. 渲染

```powershell
# 内置场景 + 自动质检门禁
emilia render --preset rose-garden --auto-gate

# 服装 / 视角 / 帕克 / 冰魔法组合
emilia render --preset crystal-sanctuary --puck --magic ice --auto-gate
emilia render --preset royal-portrait --outfit nightgown --angle three-quarter --auto-gate

# Pass 1 Best-of-N：先抽 3 张 832×1216 轻量候选，CPU 打分择优后再精修超分
emilia render --preset sunset-terrace --outfit sanctuary --magic blizzard --candidates 3 --auto-gate

# 中文创意经 Ollama 纯 CPU 编译后直出
emilia idea "爱蜜莉雅站在飘雪的月光庭院里微笑，双手轻捧冰晶花" --outfit cloak --magic blizzard --auto-gate

# 批量渲染
emilia batch --preset rose-garden --seed 20261027 --count 4 --auto-gate

# 基准复现（与下方 v3.0 哈希逐像素一致）
.\render-emilia-quality.ps1 -Seed 20261027
```

退出码：`0` 成功；`2` 质检拒绝（批量中任一种子被拒亦然）；`1` 执行失败；`130` 用户中断。

### 3. 检查与归档

```powershell
emilia inspect app/output/emilia/default/03_finished_2x_00001_.png --stage final --require-full-body-pose
emilia compare <a.png|a.run.json> <b.png|b.run.json> [--json]
emilia gallery --limit 10 [--open 1]
emilia export ./deliverables [--image <png|run.json>]
emilia ledger stats | recent | compare --round-a 1 --round-b 5 | ingest --refresh
emilia benchmark --limit 10 [--run --seed 20261027]
emilia clean --older-than-hours 1 [--dry-run]     # 正在运行的渲染目录持有文件锁，永不删除
```

---

## CLI 参考

### 子命令

| 子命令 | 说明 |
| :--- | :--- |
| `render` | 单种子完整渲染。`--seed` 缺省取预设默认种子或 `20261027` |
| `batch` | 多种子渲染。`--seeds A B C` 或 `--seed S --count N`（默认 2） |
| `idea` | 中文创意 → Ollama 纯 CPU 编译 → 渲染（缺省随机种子）。`--style anime\|illustration\|cinematic` |
| `inspect` | 单图 CPU 质检。`--stage native\|final`、`--framing`、`--require-full-body-pose` |
| `compare` / `gallery` / `export` | 双图对比；最近输出列表；打包导出（含原生图、回执、嵌入工作流） |
| `ledger` / `benchmark` | `ingest\|stats\|recent\|compare`；历史耗时汇总或一次实测 |
| `workflows` | 校验 2 个默认构建调用与规范图逐键一致（漂移退出 `2`）；`--sync-visual` 重写 GUI 精修工作流 |
| `setup` / `doctor` / `pull` | 运行时引导与 `--sync`；环境体检；模型下载 |
| `config init\|show\|set\|path` | TOML 配置。`set` 支持路径键与 `comfy_host`、`comfy_port`、`quality_port`、`ollama_base`、`ollama_model` |
| `presets` / `outfits` | 6 个场景预设（`rose-garden` / `sunset-terrace` / `crystal-sanctuary` / `moonlit-balcony` / `royal-portrait` / `snowy-capital`）；5 套服装（`--framing` 预览提示词） |
| `clean` / `shell` / `banner` | 清理临时目录；交互终端；标志 |

### 渲染参数（`render` / `batch` / `idea` 共用）

| 参数 | 说明 |
| :--- | :--- |
| `--preset NAME` / `--prompt TEXT` | 场景预设或自定义正面提示词（二选一；`idea` 无此二项） |
| `--auto-gate` / `--max-retries N` | 开启门禁、自动换种子与修眼；重试上限默认 2 |
| `--candidates N` | 先生成 `N` 张 Pass 1（`832×1216`，`1..16`，默认 `1`），由 CPU `QualityInspector` 择优后才执行 Pass 2 与 Stage 2 |
| `--isolate-stages` | 即使未启用 IPAdapter，也强制 Stage 1 与 Stage 2 分离为两个独立 ComfyUI 进程 |
| `--pag` | `PerturbedAttentionGuidance`（尺度 `0.8`；每步多一次 UNet 前向） |
| `--port N` | Stage 服务端口（默认配置中的 `quality_port` 8199） |
| `--steps` / `--face-steps` / `--hand-steps` | Pass 1 / 脸部 / 手部采样步数覆盖 |
| `--guidance-interval [SIGMA]` | Stage 1 在 `sigma <= SIGMA`（默认 `0.35`）后仅算正向条件、跳过 CFG；采样约快 1.3 倍，像素会变化 |
| `--outfit` `--angle` `--puck` `--magic` | `royal\|cloak\|frozen-bond\|sanctuary\|nightgown`；`auto\|front\|three-quarter\|side\|high-angle\|low-angle`；`none\|ice\|blizzard` |
| `--reference-mode single\|paired` | 可选 IPAdapter 启用时的参考图模式（单张顶部裁剪正脸，或正脸 + 3/4 脸平均） |
| `--hires-bridge lanczos\|anime` | Pass 1→2 像素桥 |
| `--checkpoint` `--garment-region` `--upscaler` `--secondary-upscaler` `--upscale-blend` | 底模覆盖；胸针/躯干/全服装几何先验精修；主/副超分与混合比 |

---

## 配置

优先级：`EMILIA_*` 环境变量 > `--config` / `EMILIA_CONFIG_TOML` > 用户配置（`%APPDATA%\EmiliaStudio\config.toml`，目录可用 `EMILIA_CONFIG_DIR` 改） > 源码目录 `config.toml`。TOML 相对路径相对于该 TOML 文件解析。模板与全部环境变量名见 [`config.example.toml`](config.example.toml)。

| 节 | 键 |
| :--- | :--- |
| `[paths]` | `root_dir` `app_dir` `output_dir` `temp_dir` `workflows_dir` `visual_workflows_dir` `conda_python` `ollama_exe` `resources_dir` |
| `[services]` | `comfy_host` `comfy_port` `quality_port` `ollama_base` `ollama_model` `stage_timeout_s` `stall_timeout_s`（≤0 关闭对应期限） |
| `[models]` | `lora_name`（仅在显式启用非零 LoRA 时使用，兼容旧键 `ultra_lora_name`；缺失即报错，不回退） |

---

## 复现基线

种子 `20261027`、`pag=False`、无 `--auto-gate`，解码像素 SHA-256（`hashlib.sha256(Image.open(p).tobytes())`）：

| 运行 | 原生 (`1152×1728`) | 成品 (`2304×3456`) | 参考耗时（CMP 40HX） |
| :--- | :--- | :--- | :--- |
| **`emilia render --seed 20261027`（v3.0 默认）** | `989fb2997e4a361fffbc805d70fa496e05aed532c6439a4cda4fd01e913e2bcd` | `3cd0df82cb30ee903f53f097c96a0981b1fb5a66bd9a45e5dca43a39151cb5f9` | 单进程总墙钟约 `144 s`（原生 `~70 s` + 精修 `~49 s`） |

这些哈希仅在参考工作站（CMP 40HX、PyTorch 2.13.0+cu130、cuDNN 9.20、`requirements-inference.txt` 固定版本）上成立；更换 GPU、驱动或库版本后像素必然变化，请在新机器上用同一命令重新记录基线。哈希不一致时先排查硬件状态：`python gpu_profile.py status` 可查看当前功耗墙与超频偏置，管理员执行 `gpu_profile.py reset` 可恢复驱动默认作对照。历代 Phase A / `ultra` / `quality` 哈希与完整实测记录见 [PROGRESS.md](PROGRESS.md)。

---

## 调参依据（对照实验 + 本地源码核对）

- **底模与零 LoRA/IPAdapter 对比（Phase 28 Exp B1）**：4 场景控制变量 A/B 对比 `NoobAI-XL v1.1`（eps）、`NoobAI-XL Vpred v1.0`（v-pred + ZSNR）与 `waiIllustriousSDXL_v170`，`WAI v17.0` 在不挂任何 LoRA/IPAdapter 时即可原生准确还原白紫官服、紫色 V 口短靴及建筑光影，同时杜绝异服（`frozen-bond`、`nightgown`）的官服串色，并省去 `~4.46 GiB` 辅助权重加载。
- **原生 2× 超分（Phase 28 Exp B2）**：1:1 `2304×3456` 裁图对比 `2xNomosUni_span_multijpg_ldl`、`RealESRGAN_x4plus_anime_6B`（4×→0.5×）与 `2xNomosUni_esrgan_multijpg`，后者既保留细腻的脸颊腮红笔触与发丝渐变，又省去 `4608×6912` 中间张量与缩图节点。
- **动漫人脸分割（Phase 28 Exp B3）**：`Anzhc Face seg 640 v4 y11n` 在白蔷薇背景误检 13 朵花为小脸（精修暴涨至 `207.9 s`）；选用 `segm/Anzhc Face seg 640 v2 y8n.pt` + `drop_size=48`，零误检且真脸置信度最高（`0.904`）。
- **CLIP Skip**：ComfyUI 的 `SDXLClipModel`（`app/comfy/sdxl_clip.py`）默认对 `clip_l` 与 `clip_g` 均取倒数第二层（等同 WebUI CLIP Skip 2），与 Illustrious-XL 训练一致，图中不插入 `CLIPSetLastLayer`。
- **RescaleCFG 与 PAG**：运行时 `RescaleCFG` 走 `sampler_cfg_function`，先于 `sampler_post_cfg_function` 的 PAG 执行；PAG 增量不经方差压缩，因此尺度保持保守（`0.8`）。
- **Detailer 预算**（[Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)）：`guide_size_for=bbox` 下先按 `guide_size / min(bbox)` 放大再截断到 `max_size`，需控制 `crop_factor`（脸部 `1.6×`、手部 `2.0×`）；`feather` 只控制贴回羽化，手部设置 `noise_mask_feather: 8` 触发 `DifferentialDiffusion` 软掩码避免潜空间接缝，脸部显式保持 `0`。
- **提示词卫生**：规避 CLIP 词袋误触发（以 `thin purple hem trim`、`yellow emblem` 替代易激活边框/飞鸟的词汇）；仅当场景请求站立/行走时保留负面 `sitting, kneeling, lying, on back`，避免误伤坐姿/卧姿构图。

---

## 运行时与内存优化

- **单进程复用与提交内存守护**（`engine.py`）：纯底模任务在 Stage 1 结束后执行 `POST /free {"unload_models": false, "free_memory": true}`（3 种子批量提交峰值压至 `23.02 / 25.38 GiB`），实时检查 Windows 提交余量 `>= 5.0 GiB` 后直接复用进程执行 Stage 2，省去 Stage 2 冷启动；余量紧张时自动切换双进程隔离。
- **FP16 VAE / 单遍分块 / FP16 超分**（默认开启）：`sdxl-vae-fp16-fix.safetensors` + 单遍羽化分块 VAE（`EMILIA_FAST_TILED_VAE=1`）+ FP16 `channels_last` 超分（`EMILIA_FP16_UPSCALER=1`）。
- **核心与检测补丁**（`comfyui_core.patch`、`impact_pack.patch`、`impact_subpack.patch`、`ipadapter_plus.patch`）：VAE 目标缓冲直写与分块累加、`tiled_scale_multidim` 掩码复用、256 行 L3 分块 `float32↔uint8`、静态 PNG 免 PyAV 读取、`RAMPressureCache` 按存储去重计量、Windows `PrefetchVirtualMemory` 顺序预取；SAM `meta + mmap + assign` 加载与特征缓存、零检测短路；可选 IPAdapter 路径保留 `(k, v)` 预计算释放与广播掩码优化。
- **启动与编排**（`engine.py`、`inspector.py`、`app/main.py`、`app/nodes.py`）：分阶段自定义节点白名单、无界面仅载入 13 个必需 `comfy_extras`、`<1 ms` 独占端口检测与日志就绪握手、Stage 1 采样期间后台预热 CPU YOLO 并预读 Stage 2 权重进系统缓存。

---

## 仓库结构

```text
emilia_studio/       控制器：cli / commands / tui / config / _version / workflows / compiler / engine / inspector / inspection_worker / ledger / runtime_env
workflows/api/       2 个规范图（emilia_native / emilia_finish，构建器逐键校验）+ archive/ 29 个历史实验
workflows/visual/    Emilia_01..10 GUI 工作流（09 可由 workflows --sync-visual 重写）
workflows/reports/   消融、画质与硬件实验报告；WORKFLOW_DECISIONS.txt 为决策记录
patches/             4 个 git 补丁 + emilia_runtime_patches（EmiliaRelativeGarmentSEGS、EmiliaGuidanceInterval、源码签名自检）
assets/              official_face_center_clean.png + official_references/ 10 张设定裁图
scripts/             10 种子基准轮次运行/评估脚本、PowerShell 共用解释器解析（EmiliaPython.ps1）
tests/               9 个顶层模块 + comfy_core/ 5 个算子模块
packaging/           PyInstaller 规范与 Windows 构建脚本
render-emilia-quality.ps1 · start-comfyui.ps1 · ollama_comfyui_bridge.py · gpu_profile.py · install-gpu-profile-task.ps1
config.example.toml · models_manifest.json（8 个公开必需模型、参考图、固定 commit 与补丁、推理环境 torch 版本）· requirements-inference.txt（推理环境精确版本）
```

`app/` 整目录被 Git 忽略。它是带有跟踪补丁的上游检出；升级 ComfyUI 或自定义节点后必须重新生成对应补丁。

### 可选 CMP 40HX GPU 安全功耗档与计划任务

[gpu_profile.py](gpu_profile.py) 默认面向 **CMP 40HX 矿卡**设定为保守持久负载安全档：**`175 W` 功耗墙**（低于 184 W 默认值与 220 W VBIOS 上限）、**默频解锁加速曲线（`+0/+0 MHz`）**与 **`100%` 风扇目标**（实测单图峰值 `71°C`、连续热态 3 候选峰值 `87°C` 且零重启；此前 `220 W +105/+500` 在普通机箱风道下曾触发 `Kernel-Power 41` 掉电重启）。

`install-gpu-profile-task.ps1` 会自动通过 `scripts/EmiliaPython.ps1` 解析推理环境并在 `%ProgramData%\EmiliaGPUProfile\versions\` 下创建受 ACL 保护的版本化 Python/pynvml 副本，以 `-I -S` 运行：

```powershell
.\install-gpu-profile-task.ps1                                                    # 管理员（自动解析 config.toml 中的 conda_python）
.\install-gpu-profile-task.ps1 -Audit                                             # 普通权限可执行，审计任务与目录 ACL
.\install-gpu-profile-task.ps1 -Remove                                            # 管理员卸载
```

修改 `gpu_profile.py` 后需以管理员重新运行安装脚本以更新 SYSTEM 执行副本。`-AllowUserWritable` 是不安全的显式绕过，审计仍会失败。

---

## 构建与测试

```powershell
python -m pip install ".[build]"
powershell -NoProfile -ExecutionPolicy Bypass -File packaging/build_windows.ps1 -Python <推理环境>/python.exe

python -m pytest tests/                        # 不需要 GPU；缺 app/ 或 torch 的用例自动跳过
python -m pytest app/tests-unit/comfy_test/    # 需推理环境，先 setup --sync
```

## 开源协议

- 控制器、工作流、补丁与测试：[MIT](LICENSE)。
- `app/`（ComfyUI）：GPL-3.0。
- 模型权重：遵循各自上游协议（WAI Illustrious SDXL / Illustrious-XL `fair-ai-public-license-1.0-sd`、`sdxl-vae-fp16-fix` MIT、`2xNomosUni ESRGAN`、`Anzhc Face Segm`、`Ultralytics YOLOv8`、`Segment Anything` 等）。
