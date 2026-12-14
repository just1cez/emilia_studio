"""Two-stage isolated rendering engine: process lifecycle, quality-gate routing and receipts."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import json
import math
import os
import shutil
import datetime as _datetime
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from .config import StudioConfig, load_config, requests_upright_pose
from .inspector import InspectionReport, QualityInspector
from .ledger import ExperimentLedger
from .runtime_info import collect_runtime_fingerprint
from .workflows import (
    DEFAULT_FACE_DETECTOR,
    DEFAULT_UPSCALER,
    DEFAULT_VAE,
    EYE_REPAIR_OUTPUT_NODE,
    FINAL_OUTPUT_NODE,
    NATIVE_OUTPUT_NODE,
    PASS1_CANDIDATE_OUTPUT_NODE,
    EmiliaWorkflowBuilder,
)

# Custom nodes each stage may load. Pure-checkpoint runs may share "unified"; IPAdapter runs isolate stages.
_STAGE_CUSTOM_NODES: dict[str, tuple[str, ...]] = {
    "native": ("comfyui-ipadapter-plus", "emilia_runtime_patches"),
    "finish": ("comfyui-impact-pack", "comfyui-impact-subpack", "emilia_runtime_patches"),
    "unified": ("comfyui-impact-pack", "comfyui-impact-subpack", "emilia_runtime_patches"),
}

# Minimum Windows commit headroom (GiB) required after Stage 1 /free to reuse the live server for Stage 2.
_MIN_UNIFIED_COMMIT_HEADROOM_GIB = 5.0
_MIN_OUTPUT_FREE_BYTES = 256 * 1024 * 1024
_MODEL_INPUT_ROOTS: dict[tuple[str, str], str] = {
    ("CheckpointLoaderSimple", "ckpt_name"): "checkpoints",
    ("VAELoader", "vae_name"): "vae",
    ("LoraLoader", "lora_name"): "loras",
    ("IPAdapterModelLoader", "ipadapter_file"): "ipadapter",
    ("CLIPVisionLoader", "clip_name"): "clip_vision",
    ("UpscaleModelLoader", "model_name"): "upscale_models",
    ("UltralyticsDetectorProvider", "model_name"): "ultralytics",
    ("SAMLoader", "model_name"): "sams",
}


def _commit_headroom_gib() -> float | None:
    """Return available Windows system commit headroom in GiB, or None on non-Windows hosts."""
    if sys.platform != "win32":
        return None
    try:
        class _PerfInfo(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("CommitTotal", ctypes.c_size_t),
                ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t),
                ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t),
                ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t),
                ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t),
                ("PageSize", ctypes.c_size_t),
                ("HandleCount", ctypes.c_uint32),
                ("ProcessCount", ctypes.c_uint32),
                ("ThreadCount", ctypes.c_uint32),
            ]

        pi = _PerfInfo()
        pi.cb = ctypes.sizeof(pi)
        if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
            return None
        return float((pi.CommitLimit - pi.CommitTotal) * pi.PageSize) / (1024 ** 3)
    except Exception:
        return None


def _unified_isolation_reason(
    *, free_ok: bool, free_reason: str, headroom_gib: float | None
) -> str | None:
    """Return the reason to close Stage 1 before launching an isolated Stage 2."""
    if not free_ok:
        return f"ComfyUI /free failed: {free_reason}"
    if sys.platform == "win32":
        if headroom_gib is None:
            return "Windows commit headroom is unavailable"
        if headroom_gib < _MIN_UNIFIED_COMMIT_HEADROOM_GIB:
            return (
                f"Windows commit headroom {headroom_gib:.2f} GiB is below "
                f"{_MIN_UNIFIED_COMMIT_HEADROOM_GIB:.1f} GiB"
            )
    return None


def _candidate_score(
    report: InspectionReport, *, framing: str, require_pose: bool = False
) -> tuple[Any, ...]:
    """Deterministic quality ranking tuple for Pass 1 candidate selection."""
    action_rank = {"accept": 2, "repair_eyes": 1, "reject_seed": 0}.get(report.recommended_action, 0)
    face_ok = 1 if (report.face_count == 1 and not report.multiple_subjects) else 0
    pose_ok = 1 if (not require_pose or report.pose_analysis.get("full_body_complete", True)) else 0
    eyes_ok = 1 if report.eye_color_verified else 0
    watermark_ok = 0 if report.corner_artifact_analysis.get("suspected_corner_watermark") else 1
    hands_ok = min(int(report.hand_count), 2) if framing != "portrait" else 0
    hetero = -(float(report.heterochromia_score) if report.heterochromia_score is not None else 18.0)
    face_conf = round(float(report.face_confidences[0]) if report.face_confidences else 0.0, 4)
    return (action_rank, face_ok, pose_ok, eyes_ok, watermark_ok, hands_ok, round(hetero, 2), face_conf)

# Output sizes, seeds and file paths remain controlled by the pipeline contract.
_NATIVE_OPTION_KEYS = frozenset({
    "pag_scale", "base_width", "base_height", "base_steps", "hires_steps",
    "cfg_base", "cfg_hires", "hires_denoise", "rescale_cfg_multiplier",
    "lora_name", "lora_strength_base", "lora_strength_hires",
    "skirt_ipadapter_weight", "ipadapter_start_at", "ipadapter_end_at",
    "framing", "camera_angle", "reference_mode", "hires_bridge",
    "checkpoint_name", "vae_name", "downscale_factor",
})
_FINISH_OPTION_KEYS = frozenset({
    "lora_name", "lora_strength", "face_denoise", "hand_denoise",
    "face_steps", "hand_steps", "face_guide_size", "face_max_size",
    "hand_guide_size", "hand_max_size", "checkpoint_name", "vae_name",
    "garment_region", "garment_denoise", "garment_steps",
    "upscale_blend_strength", "upscaler_name", "secondary_upscaler_name",
    "face_detector_name",
})


_STARTUP_READY_MARKER = b"To see the GUI go to:"
_LOG_SCAN_CHUNK_BYTES = 64 * 1024


def _scan_appended_log(
    path: Path, offset: int, carry: bytes
) -> tuple[int, bytes, bool]:
    """Find the startup marker without rereading the existing log."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            if size < offset:
                offset = 0
                carry = b""
            stream.seek(offset)
            while offset < size:
                chunk = stream.read(min(_LOG_SCAN_CHUNK_BYTES, size - offset))
                if not chunk:
                    break
                offset += len(chunk)
                window = carry + chunk
                if _STARTUP_READY_MARKER in window:
                    return offset, b"", True
                keep = len(_STARTUP_READY_MARKER) - 1
                carry = window[-keep:] if keep else b""
    except OSError:
        pass
    return offset, carry, False


def _output_path(output_dir: Path, meta: dict[str, Any]) -> Path:
    """Resolve SaveImage metadata against the directory passed to ComfyUI."""
    return output_dir / meta.get("subfolder", "") / meta["filename"]


def _assert_port_available(host: str, port: int) -> None:
    """Check port availability in <1 ms via exclusive socket bind instead of 2s Winsock SYN retry."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(
                f"Port {port} is occupied; existing ComfyUI was not stopped."
            ) from exc


_RUN_LOCK_NAME = ".lock"


def _acquire_exclusive(handle: Any) -> None:
    """Take a non-blocking exclusive OS lock on an open file; OSError when someone else holds it."""
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextlib.contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """Mark a run directory as in use for as long as its pipeline is running.

    The OS releases the lock when the process ends, however it ends, so a crashed
    run never looks active afterwards.
    """
    with (run_dir / _RUN_LOCK_NAME).open("a+b") as handle:
        _acquire_exclusive(handle)
        yield


def run_is_active(run_dir: Path) -> bool:
    """Whether a live pipeline still holds the directory (see :func:`run_lock`)."""
    lock_path = run_dir / _RUN_LOCK_NAME
    if not lock_path.is_file():
        return False
    try:
        with lock_path.open("a+b") as handle:
            _acquire_exclusive(handle)
    except OSError:
        return True
    return False


class QualityGateRejected(RuntimeError):
    """Generation stopped by the gate; its completed work has a receipt."""

    def __init__(self, reason: str, receipt_path: Path, receipt: dict[str, Any]) -> None:
        super().__init__(f"{reason} Receipt: {receipt_path}")
        self.receipt_path = receipt_path
        self.receipt = receipt


@dataclass
class StageResult:
    """Result of a single stage execution in ComfyUI."""

    stage: str
    prompt_id: str
    seconds: float
    outputs: dict[str, Any]
    submitted_graph: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "seconds": self.seconds,
            "outputs": self.outputs,
            "submitted_graph": self.submitted_graph,
        }


@dataclass(frozen=True)
class RuntimeFlags:
    """Runtime execution flags applied to every stage server of one run."""

    fp16_upscaler: bool = True
    fp16_vae: bool = True
    fast_tiled_vae: bool = True


@dataclass
class StageServer:
    """One live isolated ComfyUI child process and the HTTP session bound to it."""

    session: Any
    base_url: str
    home: Path
    temp_dir: Path
    process: subprocess.Popen[Any] | None


@dataclass(frozen=True)
class _RenderPlan:
    """Validated settings shared by every seed of one pipeline run."""

    port: int
    pag: bool
    positive_prompt: str | None
    negative_prompt: str | None
    ipadapter_weight: float
    user_idea: str | None
    strict_seed_lock: bool
    auto_eye_repair: bool
    max_seed_retries: int
    native_options: dict[str, Any]
    finish_options: dict[str, Any]
    native_steps: int | None
    face_steps: int | None
    hand_steps: int | None
    flags: RuntimeFlags
    framing: str
    require_pose: bool
    guidance_interval: float | None = None
    isolate_stages: bool = False
    candidates: int = 1

    @property
    def gated(self) -> bool:
        """Whether inspection findings may change the stage sequence."""
        return not self.strict_seed_lock

    @property
    def can_share_server(self) -> bool:
        """Whether Stage 1 and Stage 2 may safely share one ComfyUI process (zero IPAdapter/CLIP-ViT-H)."""
        return (
            not self.isolate_stages
            and self.ipadapter_weight == 0.0
            and float(self.native_options.get("skirt_ipadapter_weight", 0.0)) == 0.0
        )


@dataclass
class _RenderItem:
    """Mutable progress of one requested seed through both stages."""

    requested_seed: int
    seed: int
    output_prefix: str = ""
    generated: Path | None = None
    error_stage: str | None = None
    error: str | None = None
    candidates_evaluated: list[dict[str, Any]] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    native_graph: dict[str, Any] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)
    native: Path | None = None
    selected: Path | None = None
    native_report: InspectionReport | None = None
    eye_repair: dict[str, Any] | None = None
    repaired_report: InspectionReport | None = None
    finishing: dict[str, Any] = field(default_factory=dict)
    final: Path | None = None
    final_report: InspectionReport | None = None
    rejection: str | None = None
    receipt: dict[str, Any] | None = None
    shared_server: bool = False
    isolation_reason: str | None = None

    @property
    def settled(self) -> bool:
        """Finished, rejected, or failed: the only states that get a receipt."""
        return self.receipt is not None or self.rejection is not None or self.final_report is not None

    @property
    def needs_eye_repair(self) -> bool:
        return (
            self.rejection is None
            and self.native_report is not None
            and self.native_report.recommended_action == "repair_eyes"
        )


def _native_rejection(plan: _RenderPlan, report: InspectionReport) -> str | None:
    if not report.dimensions_match:
        return "Native output dimensions differ from the workflow contract."
    if not plan.gated:
        return None
    if report.recommended_action == "reject_seed":
        return "Quality gate rejected all permitted seed attempts."
    if not report.passed and report.recommended_action != "repair_eyes":
        return "Native image did not pass the quality gate."
    return None


class EmiliaRenderEngine:
    """Orchestrates two-stage multi-scale generation, quality inspection, and finishing."""

    def __init__(
        self,
        config: StudioConfig | None = None,
        builder: EmiliaWorkflowBuilder | None = None,
        inspector: QualityInspector | None = None,
        ledger: ExperimentLedger | None = None,
    ) -> None:
        self.config = config or load_config()
        self.builder = builder or EmiliaWorkflowBuilder(self.config)
        self.inspector = inspector or QualityInspector(
            app_dir=self.config.app_dir, python_executable=self.config.conda_python
        )
        self.ledger = ledger or ExperimentLedger(config=self.config)
        self._fingerprint_cache: dict[str, Any] | None = None

    def _runtime_fingerprint(self) -> dict[str, Any]:
        if self._fingerprint_cache is None:
            self._fingerprint_cache = collect_runtime_fingerprint(
                inference_python=self._python_executable(),
                app_dir=self.config.app_dir,
                manifest_path=self.config.manifest_path,
            )
        return self._fingerprint_cache

    @property
    def _output_dir(self) -> Path:
        assert self.config.app_dir is not None
        return (self.config.output_dir or self.config.app_dir / "output").resolve()

    def _python_executable(self) -> str:
        if self.config.conda_python is not None:
            executable = str(self.config.conda_python)
            if getattr(sys, "frozen", False):
                resolved = shutil.which(executable) or executable
                if Path(resolved).resolve() == Path(sys.executable).resolve():
                    raise RuntimeError("conda_python must be an external Python interpreter, not Emilia.")
            return executable
        if getattr(sys, "frozen", False):
            raise RuntimeError("Configure conda_python with an external Python interpreter to launch ComfyUI.")
        return sys.executable

    def _stage_custom_node_whitelist(self, stage: str) -> list[str]:
        """Return the stage-minimal custom_nodes whitelist when all of its directories exist."""
        if self.config.app_dir is None:
            return []
        cn_root = self.config.app_dir / "custom_nodes"
        desired = _STAGE_CUSTOM_NODES[stage]
        missing = [name for name in desired if not (cn_root / name).exists()]
        if missing:
            raise RuntimeError(
                f"{stage}: required custom nodes missing from {cn_root}: {', '.join(missing)}"
            )
        return list(desired)
    @staticmethod
    def _validate_graph_contract(
        graph: dict[str, Any], *, stage: str, output_node: str
    ) -> None:
        """Reject malformed API graphs before ComfyUI can load any model."""
        if not graph:
            raise ValueError(f"{stage}: builder returned an empty graph")
        for node_id, node in graph.items():
            if not isinstance(node_id, str) or not isinstance(node, dict):
                raise ValueError(f"{stage}: graph node {node_id!r} is malformed")
            if not isinstance(node.get("class_type"), str) or not isinstance(node.get("inputs"), dict):
                raise ValueError(f"{stage}: graph node {node_id} is malformed")
            for input_name, value in node["inputs"].items():
                if not isinstance(value, list) or len(value) != 2:
                    continue
                ref_node, output_index = value
                if (
                    str(ref_node) not in graph
                    or isinstance(output_index, bool)
                    or not isinstance(output_index, int)
                    or output_index < 0
                ):
                    raise ValueError(
                        f"{stage}: graph node {node_id} input {input_name!r} "
                        f"references missing or invalid output {value!r}"
                    )
        output = graph.get(output_node)
        if not isinstance(output, dict) or output.get("class_type") != "SaveImage":
            raise ValueError(f"{stage}: graph contract requires SaveImage output node {output_node}")
        images = (output.get("inputs") or {}).get("images")
        if (
            not isinstance(images, list)
            or len(images) != 2
            or str(images[0]) not in graph
            or isinstance(images[1], bool)
            or not isinstance(images[1], int)
            or images[1] < 0
        ):
            raise ValueError(f"{stage}: SaveImage output node {output_node} has an invalid images link")

    @staticmethod
    def _graph_model_paths(graph: dict[str, Any]) -> list[Path]:
        """Resolve model-loader inputs without hashing or importing model runtimes."""
        paths: list[Path] = []
        for node in graph.values():
            class_type = node.get("class_type")
            inputs = node.get("inputs") or {}
            for (expected_class, input_name), category in _MODEL_INPUT_ROOTS.items():
                if class_type != expected_class or input_name not in inputs:
                    continue
                name = inputs[input_name]
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        f"model loader {class_type}.{input_name} must name a model file"
                    )
                normalized = name.replace("\\", "/")
                if (
                    normalized.startswith("/")
                    or ":" in normalized
                    or any(part in ("", ".", "..") for part in normalized.split("/"))
                ):
                    raise ValueError(
                        f"model loader {class_type}.{input_name} has an invalid path {name!r}"
                    )
                paths.append(Path(category, *normalized.split("/")))
        return paths

    def _validate_preflight_resources(
        self,
        plan: _RenderPlan,
        *,
        native_graph: dict[str, Any],
        finish_graph: dict[str, Any],
    ) -> None:
        """Check runtime files and bounded local storage prerequisites before launch."""
        assert self.config.app_dir is not None
        app_dir = self.config.app_dir.resolve()
        main_path = app_dir / "main.py"
        if not app_dir.is_dir() or not main_path.is_file():
            raise RuntimeError(f"preflight: ComfyUI app/main.py is missing: {main_path}")
        self._stage_custom_node_whitelist("native")
        self._stage_custom_node_whitelist("finish")

        missing_models: list[str] = []
        for stage, graph in (("native", native_graph), ("finish", finish_graph)):
            for relative in self._graph_model_paths(graph):
                path = app_dir / "models" / relative
                if not path.is_file():
                    missing_models.append(f"{stage}: {path}")
        if getattr(self.inspector, "use_yolo", False):
            inspector_paths = [
                ("inspector: face", getattr(self.inspector, "face_model_path", None)),
                ("inspector: hand", getattr(self.inspector, "hand_model_path", None)),
            ]
            if plan.require_pose:
                inspector_paths.append(
                    ("inspector: pose", getattr(self.inspector, "pose_model_path", None))
                )
            for label, path in inspector_paths:
                if path is None or not Path(path).is_file():
                    missing_models.append(f"{label}: {path}")
        if missing_models:
            raise RuntimeError("preflight: required model paths are missing: " + "; ".join(missing_models))

        missing_references: list[str] = []
        for node in native_graph.values():
            if node.get("class_type") != "LoadImage":
                continue
            image_name = (node.get("inputs") or {}).get("image")
            if not isinstance(image_name, str):
                raise ValueError("native: LoadImage image path is not a string")
            image_path = Path(image_name)
            if not image_path.is_absolute():
                image_path = app_dir / "input" / image_path
            if not image_path.is_file():
                missing_references.append(str(image_path))
        if missing_references:
            raise RuntimeError("native: required reference paths are missing: " + ", ".join(missing_references))

        for label, directory in (
            ("output", self._output_dir),
            ("temp", (self.config.temp_dir or app_dir / "temp").resolve()),
        ):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise RuntimeError(f"preflight: {label} directory is not writable: {directory}") from exc
            if not os.access(directory, os.W_OK):
                raise RuntimeError(f"preflight: {label} directory is not writable: {directory}")
        try:
            free_bytes = shutil.disk_usage(self._output_dir).free
        except OSError as exc:
            raise RuntimeError(
                f"preflight: cannot check free space for output directory {self._output_dir}"
            ) from exc
        if free_bytes < _MIN_OUTPUT_FREE_BYTES:
            raise RuntimeError(
                f"preflight: output directory has only {free_bytes} bytes free; "
                f"at least {_MIN_OUTPUT_FREE_BYTES} bytes are required"
            )

    def _preflight(self, plan: _RenderPlan, *, seed: int, output_prefix: str) -> None:
        """Build and audit every selected stage graph before creating a child."""
        try:
            native_graph = self._native_graph(plan, seed, f"{output_prefix}/native")
            self._validate_graph_contract(native_graph, stage="native", output_node=NATIVE_OUTPUT_NODE)
            if plan.candidates > 1:
                candidate_graph = self._pass1_candidate_graph(
                    plan, seed, f"{output_prefix}/candidate_1"
                )
                self._validate_graph_contract(
                    candidate_graph, stage="native candidate", output_node=PASS1_CANDIDATE_OUTPUT_NODE
                )
            preflight_item = _RenderItem(
                requested_seed=seed, seed=seed, output_prefix=output_prefix, native_graph=native_graph
            )
            finish_graph = self._finish_graph(plan, preflight_item, f"{output_prefix}/native.png")
            self._validate_graph_contract(finish_graph, stage="finish", output_node=FINAL_OUTPUT_NODE)
            if plan.auto_eye_repair:
                repair_graph = self._eye_repair_graph(plan, preflight_item, f"{output_prefix}/native.png")
                self._validate_graph_contract(repair_graph, stage="eye repair", output_node=EYE_REPAIR_OUTPUT_NODE)
        except (TypeError, ValueError, KeyError) as exc:
            message = str(exc)
            if message.startswith(("native:", "finish:", "eye repair:")):
                raise
            raise ValueError(f"preflight builder validation failed: {exc}") from exc
        self._validate_preflight_resources(plan, native_graph=native_graph, finish_graph=finish_graph)

    def _prewarm_stage2_files_in_ram(self, flags: RuntimeFlags) -> None:
        """Sequentially read Stage 2 exclusive model files into OS standby RAM cache while HDD is idle during Stage 1."""
        if self.config.app_dir is None:
            return
        models = self.config.app_dir / "models"
        candidates = [
            models / "sams" / "sam_vit_b_01ec64.pth",
            models / "upscale_models" / DEFAULT_UPSCALER,
            models / "ultralytics" / DEFAULT_FACE_DETECTOR,
            models / "ultralytics" / "bbox" / "hand_yolov8n.pt",
        ]
        if flags.fp16_vae:
            candidates.append(models / "vae" / DEFAULT_VAE)
        view = memoryview(bytearray(4 * 1024 * 1024))
        for path in candidates:
            if not path.is_file():
                continue
            try:
                with path.open("rb", buffering=0) as stream:
                    while stream.readinto(view):
                        pass
            except OSError:
                pass

    def _resolve_local_load_image_ref(self, image_path: Path, stage_temp: Path | None = None) -> str | None:
        """Return zero-copy ComfyUI LoadImage annotated reference if image_path is inside local output/input/temp dirs."""
        if self.config.app_dir is None or not image_path.is_file():
            return None
        resolved = image_path.resolve()
        temp_dir = stage_temp or self.config.temp_dir or self.config.app_dir / "temp"
        candidates = [
            (self._output_dir, "[output]"),
            ((self.config.app_dir / "input").resolve(), "[input]"),
            (temp_dir.resolve(), "[temp]"),
        ]
        for base_dir, tag in candidates:
            try:
                rel = resolved.relative_to(base_dir).as_posix()
                return f"{rel} {tag}" if tag != "[input]" else rel
            except ValueError:
                continue
        return None

    def _load_image_ref(self, image_path: Path, server: StageServer) -> str:
        reference = self._resolve_local_load_image_ref(image_path, server.temp_dir)
        if reference is None:
            raise FileNotFoundError(f"Stage input is not inside a ComfyUI output/input/temp directory: {image_path}")
        return reference

    async def _execute_graph(
        self,
        server: StageServer,
        *,
        graph: dict[str, Any],
        stage: str,
        log_dir: Path | None = None,
        on_first_progress: Callable[[], None] | None = None,
    ) -> StageResult:
        """Bound connect, submission, execution and history by one per-graph deadline."""
        timeout_s = self.config.stage_timeout_s
        deadline = asyncio.timeout(timeout_s if timeout_s > 0 else None)
        try:
            async with deadline:
                return await self._execute_graph_session(
                    server, graph=graph, stage=stage, log_dir=log_dir,
                    on_first_progress=on_first_progress,
                )
        except TimeoutError as exc:
            if deadline.expired():
                raise TimeoutError(
                    f"{stage}: execution exceeded stage_timeout_s ({timeout_s:g}s); "
                    f"see {server.home / 'server.log'}"
                ) from exc
            raise

    async def _execute_graph_session(
        self,
        server: StageServer,
        *,
        graph: dict[str, Any],
        stage: str,
        log_dir: Path | None,
        on_first_progress: Callable[[], None] | None,
    ) -> StageResult:
        """Queue one graph on a live stage server and wait for its outputs."""
        session, base_url = server.session, server.base_url
        client_id = str(uuid.uuid4())
        ws_url = base_url.replace("http:", "ws:") + "/ws"
        async with session.ws_connect(
            ws_url,
            params={"clientId": client_id},
            max_msg_size=32 * 1024**2,
        ) as ws:
            started = time.monotonic()
            async with session.post(
                f"{base_url}/prompt", json={"prompt": graph, "client_id": client_id}
            ) as response:
                try:
                    submitted = await response.json(content_type=None)
                except Exception:
                    body = (await response.text())[:500]
                    raise RuntimeError(
                        f"{stage}: ComfyUI returned HTTP {response.status} with non-JSON body: {body}"
                    ) from None
                if response.status != 200:
                    raise RuntimeError(
                        f"{stage}: ComfyUI rejected the workflow: {json.dumps(submitted, ensure_ascii=False)}"
                    )
            prompt_id = submitted["prompt_id"]
            print(f"{stage}: queued {prompt_id}", file=sys.stderr, flush=True)
            from .tui import ProgressBar

            pbar: ProgressBar | None = None
            current_max: int = 0
            current_node: str | None = None
            progress_node: str | None = None
            previous_value = -1
            pass_number = 0
            reset_progress = False
            stall_timeout = self.config.stall_timeout_s
            last_activity = started
            while True:
                if server.process is not None and server.process.poll() is not None:
                    raise RuntimeError(
                        f"{stage}: ComfyUI process exited mid-execution (code {server.process.returncode}); see {server.home / 'server.log'}"
                    )
                now = time.monotonic()
                wait_s: float | None = None
                if stall_timeout > 0:
                    rem_stall = (last_activity + stall_timeout) - now
                    if rem_stall <= 0:
                        raise TimeoutError(
                            f"{stage}: WebSocket stalled with no progress for {stall_timeout:.1f}s; see {server.home / 'server.log'}"
                        )
                    wait_s = rem_stall if wait_s is None else min(wait_s, rem_stall)
                recv_step = 5.0 if server.process is not None else wait_s
                if wait_s is not None and recv_step is not None:
                    recv_step = min(wait_s, recv_step)
                try:
                    message = (
                        await asyncio.wait_for(ws.receive(), timeout=recv_step)
                        if recv_step is not None
                        else await ws.receive()
                    )
                except TimeoutError:
                    continue
                if message.type == aiohttp.WSMsgType.BINARY:
                    continue
                if message.type != aiohttp.WSMsgType.TEXT:
                    raise RuntimeError(
                        f"{stage}: WebSocket closed before completion; see {server.home / 'server.log'}"
                    )
                event = json.loads(message.data)
                kind, payload = event["type"], event["data"]
                if payload.get("prompt_id") != prompt_id:
                    continue
                last_activity = time.monotonic()
                if kind in ("execution_error", "execution_interrupted"):
                    raise RuntimeError(f"{stage}: {payload}")
                if kind == "executing":
                    node = payload.get("node")
                    if node is None:
                        break
                    current_node = str(node)
                    reset_progress = True
                if kind == "progress":
                    if on_first_progress is not None:
                        on_first_progress()
                        on_first_progress = None
                    val = int(payload["value"])
                    mx = int(payload["max"])
                    node = payload.get("node", current_node)
                    node = str(node) if node is not None else None
                    if (
                        pbar is None or reset_progress or node != progress_node
                        or mx != current_max or val < previous_value
                        or (previous_value >= current_max and val <= previous_value)
                    ):
                        if pbar is not None and pbar.is_tty:
                            print(file=sys.stderr, flush=True)
                        pass_number = pass_number + 1 if node == progress_node else 1
                        current_max = mx
                        progress_node = node
                        label = f"{stage} node {node}" if node is not None else stage
                        pbar = ProgressBar(
                            f"{label} pass {pass_number}", total=mx, unit="step", stream=sys.stderr
                        )
                        reset_progress = False
                    pbar.update(val, total=mx)
                    previous_value = val

            async with session.get(f"{base_url}/history/{prompt_id}") as response:
                response.raise_for_status()
                history = (await response.json())[prompt_id]
            if history["status"]["status_str"] != "success":
                raise RuntimeError(f'{stage}: {history["status"]}')
            elapsed = time.monotonic() - started
            if log_dir is not None:
                log_dir.mkdir(parents=True, exist_ok=True)
                (log_dir / "history.json").write_text(
                    json.dumps(history, indent=2), encoding="utf-8"
                )
            if pbar is not None and pbar.is_tty:
                pbar.finish(f"{stage}: completed in {elapsed:.1f}s")
            else:
                print(f"{stage}: completed in {elapsed:.1f}s", file=sys.stderr, flush=True)
            return StageResult(
                stage=stage,
                prompt_id=prompt_id,
                seconds=elapsed,
                outputs=history["outputs"],
                submitted_graph=graph,
            )

    @asynccontextmanager
    async def _stage_server(
        self, stage: str, run_dir: Path, port: int, flags: RuntimeFlags
    ) -> AsyncIterator[StageServer]:
        """Launch one isolated ComfyUI process for every graph of a stage; it exits with the context."""
        assert self.config.app_dir is not None
        base = f"http://127.0.0.1:{port}"
        _assert_port_available("127.0.0.1", port)
        home = run_dir / stage
        (home / "user").mkdir(parents=True, exist_ok=True)
        stage_temp = (home / "temp").resolve()
        stage_temp.mkdir(parents=True, exist_ok=True)
        output_dir = self._output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            self._python_executable(),
            "-u",
            str((self.config.app_dir / "main.py").resolve()),
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--reserve-vram",
            "0.8",
            "--fp16-vae" if flags.fp16_vae else "--fp32-vae",
            "--disable-pinned-memory",
            "--mmap-torch-files",
            "--preview-method",
            "none",
            "--disable-api-nodes",
            "--disable-auto-launch",
            "--user-directory",
            str((home / "user").resolve()),
            "--temp-directory",
            str(stage_temp),
            "--output-directory",
            str(output_dir),
            "--database-url",
            "sqlite:///:memory:",
            "--log-stdout",
        ]
        whitelist = self._stage_custom_node_whitelist(stage)
        if whitelist:
            command.extend(["--disable-all-custom-nodes", "--whitelist-custom-nodes", *whitelist])
        environment = os.environ.copy()
        environment.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            DO_NOT_TRACK="1",
            EMILIA_HEADLESS_FAST_BOOT="1",
        )
        environment.pop("EMILIA_FP16_UPSCALER", None)
        environment.pop("EMILIA_FAST_TILED_VAE", None)
        if flags.fp16_upscaler:
            environment["EMILIA_FP16_UPSCALER"] = "1"
        if flags.fast_tiled_vae:
            environment["EMILIA_FAST_TILED_VAE"] = "1"
        server_log_path = home / "server.log"
        with server_log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=self.config.app_dir,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=60),
                    trust_env=False,
                ) as session:
                    deadline = time.monotonic() + 300
                    log_ready_deadline = time.monotonic() + 25.0
                    log_seen_ready = False
                    log_offset = 0
                    log_carry = b""
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError(
                                f"{stage} server exited; see {server_log_path}"
                            )
                        if not log_seen_ready and time.monotonic() < log_ready_deadline:
                            log_offset, log_carry, log_seen_ready = _scan_appended_log(
                                server_log_path, log_offset, log_carry
                            )
                            if not log_seen_ready:
                                await asyncio.sleep(0.025)
                                continue
                        try:
                            async with session.get(
                                base + "/system_stats",
                                timeout=aiohttp.ClientTimeout(total=3),
                            ) as response:
                                if response.status == 200:
                                    break
                        except (aiohttp.ClientError, TimeoutError):
                            pass
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"{stage} server did not start; see {server_log_path}"
                            )
                        await asyncio.sleep(0.05)
                    yield StageServer(
                        session=session, base_url=base, home=home, temp_dir=stage_temp, process=process
                    )
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        await asyncio.to_thread(process.wait, timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        await asyncio.to_thread(process.wait, timeout=10)

    # ------------------------------------------------------------------ pipeline

    async def render_pipeline(
        self, *, seed: int = 20261027, **options: Any
    ) -> dict[str, Any]:
        """Render one seed; single-seed form of :meth:`render_batch_pipeline` with the same options.

        Raises :class:`QualityGateRejected`, carrying the saved receipt, when the gate stops the seed.
        """
        receipt = (await self.render_batch_pipeline(seeds=[seed], **options))[0]
        if receipt["status"] == "quality_rejected":
            raise QualityGateRejected(receipt["rejection_reason"], Path(receipt["receipt_path"]), receipt)
        return receipt

    async def render_batch_pipeline(
        self,
        *,
        seeds: list[int],
        port: int = 8199,
        pag: bool = False,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
        ipadapter_weight: float | None = None,
        user_idea: str | None = None,
        strict_seed_lock: bool = True,
        auto_eye_repair: bool = False,
        max_seed_retries: int = 0,
        native_options: dict[str, Any] | None = None,
        finish_options: dict[str, Any] | None = None,
        native_steps: int | None = None,
        face_steps: int | None = None,
        hand_steps: int | None = None,
        fp16_upscaler: bool = True,
        fp16_vae: bool = True,
        fast_tiled_vae: bool = True,
        guidance_interval: float | None = None,
        isolate_stages: bool = False,
        candidates: int = 1,
        filename_prefix: str | None = None,
    ) -> list[dict[str, Any]]:
        """Render seeds through Stage 1 (native), CPU quality gate, and Stage 2 (finish).

        Pure-checkpoint runs (zero IPAdapter/CLIP-ViT-H) reuse one ComfyUI server across
        Stage 1 and Stage 2 after releasing Stage 1's execution cache via ``/free`` and
        verifying safe Windows commit headroom (>= 5 GiB); IPAdapter runs and
        ``--isolate-stages`` always isolate Stage 1 and Stage 2 into separate processes.
        """
        if isinstance(seeds, (str, bytes)) or not isinstance(seeds, list):
            raise TypeError("seeds must be a list of non-negative 64-bit integers")
        if not seeds:
            raise ValueError("seeds must not be empty")
        for index, seed_value in enumerate(seeds):
            if (
                isinstance(seed_value, bool)
                or not isinstance(seed_value, int)
                or not 0 <= seed_value <= 0xFFFFFFFFFFFFFFFF
            ):
                raise ValueError(
                    f"seed at index {index} must be a non-negative 64-bit integer"
                )
        assert self.config.app_dir is not None
        plan = self._plan(
            port=port, pag=pag, positive_prompt=positive_prompt,
            negative_prompt=negative_prompt, ipadapter_weight=ipadapter_weight, user_idea=user_idea,
            strict_seed_lock=strict_seed_lock, auto_eye_repair=auto_eye_repair,
            max_seed_retries=max_seed_retries, native_options=native_options,
            finish_options=finish_options, native_steps=native_steps, face_steps=face_steps,
            hand_steps=hand_steps, guidance_interval=guidance_interval,
            isolate_stages=isolate_stages, candidates=candidates,
            flags=RuntimeFlags(bool(fp16_upscaler), bool(fp16_vae), bool(fast_tiled_vae)),
        )
        self._preflight(plan, seed=seeds[0], output_prefix="__preflight")
        temp_dir = self.config.temp_dir or self.config.app_dir / "temp"
        invocation_id = uuid.uuid4().hex
        run_dir = temp_dir.resolve() / f"default_{invocation_id[:12]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        output_root = (filename_prefix or "emilia/runs").rstrip("/")
        output_root = f"{output_root}/{invocation_id}"
        items = [
            _RenderItem(
                requested_seed=seed,
                seed=seed,
                output_prefix=f"{output_root}/item_{index + 1:04d}",
            )
            for index, seed in enumerate(seeds)
        ]
        with run_lock(run_dir):
            try:
                if plan.can_share_server:
                    needs_isolated_finish = False
                    async with self._stage_server("unified", run_dir, plan.port, plan.flags) as server:
                        await self._native_wave(plan, items, run_dir, server=server)
                        if not plan.auto_eye_repair:
                            for item in items:
                                if plan.gated and item.needs_eye_repair:
                                    item.rejection = "Eye repair is required but automatic eye repair is disabled."
                        if any(item.rejection is None for item in items):
                            free_ok, free_reason = await self._free_server_memory(server)
                            headroom = _commit_headroom_gib() if free_ok else None
                            isolation_reason = _unified_isolation_reason(
                                free_ok=free_ok,
                                free_reason=free_reason,
                                headroom_gib=headroom,
                            )
                            if isolation_reason is not None:
                                print(
                                    f"commit-guard: {isolation_reason}; "
                                    "closing Stage 1 and launching isolated Stage 2.",
                                    file=sys.stderr, flush=True,
                                )
                                for item in items:
                                    item.isolation_reason = isolation_reason
                                needs_isolated_finish = True
                            else:
                                for item in items:
                                    item.shared_server = True
                                    item.isolation_reason = "Stage 1 and Stage 2 shared after successful /free and commit audit"
                                await self._finish_wave(plan, items, run_dir, server=server)
                    if needs_isolated_finish:
                        await self._finish_wave(plan, items, run_dir)
                else:
                    for item in items:
                        item.isolation_reason = (
                            "Stage isolation was requested."
                            if plan.isolate_stages
                            else "IPAdapter conditioning requires separate Stage 1 and Stage 2 processes."
                        )
                    await self._native_wave(plan, items, run_dir)
                    if not plan.auto_eye_repair:
                        for item in items:
                            if plan.gated and item.needs_eye_repair:
                                item.rejection = "Eye repair is required but automatic eye repair is disabled."
                    if any(item.rejection is None for item in items):
                        await self._finish_wave(plan, items, run_dir)
            except Exception as exc:
                for item in items:
                    if item.generated is not None and item.receipt is None and item.rejection is None:
                        item.error = item.error or str(exc)
                        item.error_stage = item.error_stage or "pipeline"
                raise
            finally:
                persist_error: Exception | None = None
                for item in items:
                    if item.generated is not None and item.receipt is None:
                        try:
                            self._persist(plan, item, run_dir)
                        except Exception as exc:
                            if persist_error is None:
                                persist_error = exc
                if persist_error is not None:
                    raise persist_error
        return [item.receipt for item in items if item.receipt is not None]

    async def _free_server_memory(self, server: StageServer) -> tuple[bool, str]:
        """Ask ComfyUI to drop Stage 1 execution-cache tensors before Stage 2."""
        if server.session is None:
            return False, "HTTP session unavailable"
        try:
            async with server.session.post(
                f"{server.base_url}/free",
                json={"unload_models": False, "free_memory": True},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                await resp.read()
                if not 200 <= resp.status < 300:
                    return False, f"HTTP {resp.status}"
                return True, f"HTTP {resp.status}"
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _plan(
        self,
        *,
        port: int,
        pag: bool,
        positive_prompt: str | None,
        negative_prompt: str | None,
        ipadapter_weight: float | None,
        user_idea: str | None,
        strict_seed_lock: bool,
        auto_eye_repair: bool,
        max_seed_retries: int,
        native_options: dict[str, Any] | None,
        finish_options: dict[str, Any] | None,
        native_steps: int | None,
        face_steps: int | None,
        hand_steps: int | None,
        guidance_interval: float | None = None,
        isolate_stages: bool = False,
        candidates: int = 1,
        flags: RuntimeFlags = RuntimeFlags(),
    ) -> _RenderPlan:
        """Validate a request before any process is launched."""
        assert self.config.app_dir is not None
        if not isinstance(max_seed_retries, int) or max_seed_retries < 0:
            raise ValueError("max_seed_retries must be a nonnegative integer")
        if isinstance(candidates, bool) or not isinstance(candidates, int) or not 1 <= candidates <= 16:
            raise ValueError("candidates must be an integer between 1 and 16")
        for name, options, allowed in (
            ("native_options", native_options, _NATIVE_OPTION_KEYS),
            ("finish_options", finish_options, _FINISH_OPTION_KEYS),
        ):
            if options is not None and not isinstance(options, dict):
                raise TypeError(f"{name} must be a dictionary")
            unknown = set(options or {}) - allowed
            if unknown:
                raise ValueError(f"Unsupported {name}: {', '.join(sorted(map(str, unknown)))}")
        for name, value in (("native_steps", native_steps), ("face_steps", face_steps), ("hand_steps", hand_steps)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if guidance_interval is not None:
            if isinstance(guidance_interval, bool) or not isinstance(guidance_interval, (int, float)) or not math.isfinite(guidance_interval) or guidance_interval <= 0:
                raise ValueError("guidance_interval must be a positive sigma")
        native_options = dict(native_options or {})
        finish_options = dict(finish_options or {})
        if native_steps is not None:
            native_options.setdefault("base_steps", native_steps)
        if face_steps is not None:
            finish_options.setdefault("face_steps", face_steps)
        if hand_steps is not None:
            finish_options.setdefault("hand_steps", hand_steps)
        framing = str(native_options.get("framing", "full_body"))
        effective_positive_prompt = self.config.positive_prompt if positive_prompt is None else positive_prompt
        effective_negative_prompt = self.config.negative_prompt if negative_prompt is None else negative_prompt
        return _RenderPlan(
            port=port, pag=pag,
            positive_prompt=effective_positive_prompt, negative_prompt=effective_negative_prompt,
            ipadapter_weight=0.0 if ipadapter_weight is None else ipadapter_weight,
            user_idea=user_idea, strict_seed_lock=strict_seed_lock, auto_eye_repair=auto_eye_repair,
            max_seed_retries=max_seed_retries, native_options=native_options, finish_options=finish_options,
            native_steps=native_steps, face_steps=face_steps, hand_steps=hand_steps, flags=flags,
            framing=framing,
            require_pose=bool(
                not strict_seed_lock and framing == "full_body" and requests_upright_pose(effective_positive_prompt)
            ),
            guidance_interval=None if guidance_interval is None else float(guidance_interval),
            isolate_stages=bool(isolate_stages),
            candidates=candidates,
        )

    def _vae_kwargs(self, plan: _RenderPlan, options: dict[str, Any]) -> dict[str, Any]:
        if "vae_name" in options:
            return {}
        return {} if plan.flags.fp16_vae else {"vae_name": None}

    def _native_graph(
        self, plan: _RenderPlan, seed: int, filename_prefix: str | None = None
    ) -> dict[str, Any]:
        graph = self.builder.build_native(
            seed=seed, pag=plan.pag, positive_prompt=plan.positive_prompt,
            negative_prompt=plan.negative_prompt, ipadapter_weight=plan.ipadapter_weight,
            filename_prefix=filename_prefix,
            **plan.native_options,
            **self._vae_kwargs(plan, plan.native_options),
        )
        if plan.guidance_interval is not None:
            graph = self.builder.inject_guidance_interval(graph, plan.guidance_interval)
        return graph

    def _eye_repair_graph(self, plan: _RenderPlan, item: _RenderItem, image_ref: str) -> dict[str, Any]:
        repair_seed = (item.seed + 9) & 0xFFFFFFFFFFFFFFFF
        vae_override = (
            {"vae_name": plan.finish_options["vae_name"]}
            if "vae_name" in plan.finish_options
            else ({} if plan.flags.fp16_vae else {"vae_name": None})
        )
        return self.builder.build_eye_repair(
            image_path=image_ref, seed=repair_seed, native_graph=item.native_graph,
            filename_prefix=f"{item.output_prefix}/eye_repair",
            lora_name=plan.finish_options.get("lora_name"),
            lora_strength=plan.finish_options.get("lora_strength"),
            **vae_override,
        )

    def _finish_graph(self, plan: _RenderPlan, item: _RenderItem, image_ref: str) -> dict[str, Any]:
        return self.builder.build_finish(
            image_path=image_ref, seed=item.seed, pag=plan.pag,
            filename_prefix=f"{item.output_prefix}/finish",
            **plan.finish_options,
            **self._vae_kwargs(plan, plan.finish_options),
        )

    def _inspect(
        self, plan: _RenderPlan, path: Path, size: tuple[int, int], stage: str, *, strict: bool
    ) -> asyncio.Task[InspectionReport]:
        """Start CPU inspection on a worker thread so it overlaps GPU work or process teardown."""
        return asyncio.create_task(asyncio.to_thread(
            self.inspector.inspect_image, path, expected_size=size, stage=stage, solo_prompt=True,
            strict_seed_lock=strict, framing=plan.framing, require_full_body_pose=plan.require_pose,
        ))

    def _warm_cpu_side(self, plan: _RenderPlan) -> None:
        """Best-effort work for the idle CPU and disk while Stage 1 samples on the GPU."""
        self.inspector.warmup(run_pose=True)
        self._prewarm_stage2_files_in_ram(plan.flags)

    def _pass1_candidate_graph(
        self, plan: _RenderPlan, seed: int, filename_prefix: str | None = None
    ) -> dict[str, Any]:
        graph = self.builder.build_pass1_candidate(
            seed=seed, pag=plan.pag, positive_prompt=plan.positive_prompt,
            negative_prompt=plan.negative_prompt, ipadapter_weight=plan.ipadapter_weight,
            filename_prefix=filename_prefix,
            **plan.native_options,
            **self._vae_kwargs(plan, plan.native_options),
        )
        if plan.guidance_interval is not None:
            graph = self.builder.inject_guidance_interval(graph, plan.guidance_interval)
        return graph

    async def _select_best_candidate(
        self,
        server: StageServer,
        plan: _RenderPlan,
        item: _RenderItem,
        *,
        base_stage: str,
        start_warmup: Callable[[], None] | None,
    ) -> None:
        """Generate N fast Pass 1 (832x1216) previews and promote the highest-scoring seed."""
        base_w = int(plan.native_options.get("base_width", 832))
        base_h = int(plan.native_options.get("base_height", 1216))
        cand_seeds = [(item.seed + i * 100) & 0xFFFFFFFFFFFFFFFF for i in range(plan.candidates)]
        scored: list[tuple[tuple[Any, ...], int, int, dict[str, Any]]] = []
        pending_cand: tuple[int, int, Path, float, asyncio.Task[InspectionReport]] | None = None

        async def settle_cand() -> None:
            nonlocal pending_cand
            if pending_cand is None:
                return
            idx, cseed, cpath, secs, task = pending_cand
            pending_cand = None
            item.generated = cpath
            try:
                rep = await task
            except Exception as exc:
                item.error_stage = f"{base_stage}_cand_{idx + 1}_inspection"
                item.error = str(exc)
                raise
            sc = _candidate_score(rep, framing=plan.framing, require_pose=plan.require_pose)
            entry = {
                "index": idx + 1,
                "seed": cseed,
                "seconds": round(secs, 2),
                "image": str(cpath),
                "recommended_action": rep.recommended_action,
                "face_count": rep.face_count,
                "hand_count": rep.hand_count,
                "heterochromia_score": rep.heterochromia_score,
                "score": list(sc),
            }
            item.candidates_evaluated.append(entry)
            scored.append((sc, -idx, cseed, entry))

        try:
            for idx, cseed in enumerate(cand_seeds):
                stage = f"{base_stage}_cand_{idx + 1}"
                graph = self._pass1_candidate_graph(
                    plan, cseed, f"{item.output_prefix}/candidate_{idx + 1}"
                )
                item.error_stage = f"{stage}_generation"
                res = await self._execute_graph(
                    server, graph=graph, stage=stage, log_dir=server.home / stage,
                    on_first_progress=start_warmup if (idx == 0 and start_warmup is not None) else None,
                )
                cpath = _output_path(self._output_dir, res.outputs[PASS1_CANDIDATE_OUTPUT_NODE]["images"][0])
                item.generated = cpath
                await settle_cand()
                task = asyncio.create_task(asyncio.to_thread(
                    self.inspector.inspect_image, cpath, expected_size=(base_w, base_h),
                    stage="pass1_candidate", solo_prompt=True, strict_seed_lock=False,
                    framing=plan.framing, require_full_body_pose=(plan.framing == "full_body" and requests_upright_pose(plan.positive_prompt)),
                ))
                pending_cand = (idx, cseed, cpath, res.seconds, task)
        finally:
            await settle_cand()

        best_score, _, winner_seed, winner_entry = max(scored, key=lambda row: (row[0], row[1]))
        item.seed = winner_seed
        print(
            f"best-of-{plan.candidates}: selected seed {winner_seed} "
            f"(action={winner_entry['recommended_action']}, faces={winner_entry['face_count']}, "
            f"hands={winner_entry['hand_count']}, hetero={winner_entry['heterochromia_score']})",
            file=sys.stderr, flush=True,
        )

    async def _native_wave(
        self,
        plan: _RenderPlan,
        items: list[_RenderItem],
        run_dir: Path,
        *,
        server: StageServer | None = None,
    ) -> None:
        """Stage 1: every seed (and optional Best-of-N / retries) in one process, overlapping CPU inspection."""
        numbered = len(items) > 1
        can_retry = plan.gated and plan.max_seed_retries > 0
        warmup: asyncio.Task[None] | None = None
        pending: tuple[_RenderItem, asyncio.Task[InspectionReport]] | None = None

        def start_warmup() -> None:
            nonlocal warmup
            warmup = asyncio.create_task(asyncio.to_thread(self._warm_cpu_side, plan))

        def record(item: _RenderItem, report: InspectionReport) -> None:
            item.native_report = report
            item.attempts[-1]["inspection"] = report.to_dict()

        async def settle() -> None:
            nonlocal pending
            if pending is None:
                return
            (item, task), pending = pending, None
            try:
                report = await task
            except Exception as exc:
                item.error_stage = "native_inspection"
                item.error = str(exc)
                raise
            record(item, report)
            item.error_stage = None
            item.rejection = _native_rejection(plan, report)
            if item.rejection:
                item.error_stage = "native_quality_gate"

        server_cm = (
            contextlib.nullcontext(server)
            if server is not None
            else self._stage_server("native", run_dir, plan.port, plan.flags)
        )
        try:
            async with server_cm as active_server:
                for index, item in enumerate(items):
                    base = f"native_{index + 1}" if numbered else "native"
                    if plan.candidates > 1:
                        await self._select_best_candidate(
                            active_server, plan, item, base_stage=base,
                            start_warmup=start_warmup if warmup is None else None,
                        )
                    while True:
                        attempt = len(item.attempts) + 1
                        stage = base if attempt == 1 else f"{base}_retry_{attempt}"
                        item.error_stage = f"{stage}_generation"
                        graph = self._native_graph(
                            plan, item.seed, f"{item.output_prefix}/{stage}"
                        )
                        result = await self._execute_graph(
                            active_server, graph=graph, stage=stage, log_dir=active_server.home / stage,
                            on_first_progress=start_warmup if warmup is None else None,
                        )
                        generation = result.to_dict()
                        item.native_graph, item.generation = graph, generation
                        item.native = item.selected = _output_path(
                            self._output_dir, generation["outputs"][NATIVE_OUTPUT_NODE]["images"][0]
                        )
                        item.generated = item.native
                        item.attempts.append({"seed": item.seed, "generation": generation, "inspection": {}})
                        await settle()
                        task = self._inspect(
                            plan, item.native, QualityInspector.NATIVE_SIZE, "native", strict=plan.strict_seed_lock
                        )
                        if not can_retry:
                            pending = (item, task)
                            break
                        report = await task
                        record(item, report)
                        item.error_stage = None
                        if (
                            report.dimensions_match
                            and report.recommended_action == "reject_seed"
                            and attempt <= plan.max_seed_retries
                        ):
                            print(
                                f"quality-gate: seed {item.seed} rejected ({report.reasons}); retrying with new seed...",
                                file=sys.stderr, flush=True,
                            )
                            item.seed = (item.seed + 1000) & 0xFFFFFFFFFFFFFFFF
                            continue
                        item.rejection = _native_rejection(plan, report)
                        if item.rejection:
                            item.error_stage = "native_quality_gate"
                        break
        finally:
            try:
                await settle()
            finally:
                if warmup is not None:
                    with contextlib.suppress(Exception):
                        await warmup

    async def _finish_wave(
        self,
        plan: _RenderPlan,
        items: list[_RenderItem],
        run_dir: Path,
        *,
        server: StageServer | None = None,
    ) -> None:
        """Stage 2: eye repairs, then finishing, sharing one process and one checkpoint load."""
        numbered = len(items) > 1
        pending: tuple[_RenderItem, asyncio.Task[InspectionReport]] | None = None

        async def settle() -> None:
            nonlocal pending
            if pending is None:
                return
            (item, task), pending = pending, None
            try:
                report = await task
            except Exception as exc:
                item.error_stage = "final_inspection"
                item.error = str(exc)
                raise
            item.final_report = report
            if not report.dimensions_match:
                item.rejection = "Finished output dimensions differ from the workflow contract."
            elif plan.gated and not report.passed:
                item.rejection = "Finished image did not pass the quality gate."
            item.error_stage = "final_quality_gate" if item.rejection else None
            self._persist(plan, item, run_dir)

        server_cm = (
            contextlib.nullcontext(server)
            if server is not None
            else self._stage_server("finish", run_dir, plan.port, plan.flags)
        )
        try:
            async with server_cm as active_server:
                for index, item in enumerate(items):
                    if not (plan.gated and item.needs_eye_repair):
                        continue
                    assert item.selected is not None
                    stage = f"eye_repair_{index + 1}" if numbered else "eye_repair"
                    item.error_stage = f"{stage}_generation"
                    graph = self._eye_repair_graph(plan, item, self._load_image_ref(item.selected, active_server))
                    result = await self._execute_graph(active_server, graph=graph, stage=stage, log_dir=active_server.home / stage)
                    item.eye_repair = result.to_dict()
                    item.selected = _output_path(
                        self._output_dir, item.eye_repair["outputs"][EYE_REPAIR_OUTPUT_NODE]["images"][0]
                    )
                    item.generated = item.selected
                    item.error_stage = f"{stage}_inspection"
                    try:
                        item.repaired_report = await self._inspect(
                            plan, item.selected, QualityInspector.NATIVE_SIZE, "eye_repair", strict=False
                        )
                    except Exception as exc:
                        item.error = str(exc)
                        raise
                    if not item.repaired_report.passed:
                        item.rejection = "Repaired native image did not pass the quality gate."
                        item.error_stage = "eye_repair_quality_gate"
                    else:
                        item.error_stage = None
                for index, item in enumerate(items):
                    if item.rejection is not None:
                        continue
                    assert item.selected is not None
                    stage = f"finish_{index + 1}" if numbered else "finish"
                    item.error_stage = f"{stage}_generation"
                    graph = self._finish_graph(plan, item, self._load_image_ref(item.selected, active_server))
                    result = await self._execute_graph(active_server, graph=graph, stage=stage, log_dir=active_server.home / stage)
                    item.finishing = result.to_dict()
                    item.final = _output_path(
                        self._output_dir, item.finishing["outputs"][FINAL_OUTPUT_NODE]["images"][0]
                    )
                    item.generated = item.final
                    item.error_stage = f"{stage}_inspection"
                    await settle()
                    pending = (item, self._inspect(
                        plan, item.final, QualityInspector.FINAL_SIZE, "final", strict=plan.strict_seed_lock
                    ))
        finally:
            await settle()

    def _persist(self, plan: _RenderPlan, item: _RenderItem, run_dir: Path) -> None:
        """Atomically publish a lifecycle receipt and index completed inspections."""
        if item.receipt is not None:
            return
        native_report = item.native_report
        generated = item.generated or item.final or item.selected or item.native
        if generated is None:
            return
        if item.error:
            status, terminal_status = "failed", "failed"
        elif item.rejection:
            status, terminal_status = "quality_rejected", "rejected"
        elif item.final_report is not None:
            status, terminal_status = "completed", "accepted"
        else:
            status, terminal_status = "generated", "generated"
        guidance = "Multi-Scale + PAG" if plan.pag else "Multi-Scale (832->1152->2304)"
        overrides = {
            key: value
            for key, value in {
                "native_steps": plan.native_steps,
                "face_steps": plan.face_steps,
                "hand_steps": plan.hand_steps,
                "guidance_interval": plan.guidance_interval,
            }.items()
            if value is not None
        }
        receipt_path = generated.with_suffix(".run.json")
        actual_positive = (
            ((item.native_graph.get("6") or {}).get("inputs") or {}).get("text")
            if isinstance(item.native_graph, dict) else None
        )
        native_dict = native_report.to_dict() if native_report is not None else {}
        receipt: dict[str, Any] = {
            "seed": item.seed,
            "requested_seed": item.requested_seed,
            "profile": "default",
            "status": status,
            "terminal_status": terminal_status,
            "generation_status": terminal_status,
            "error": item.error,
            "error_stage": item.error_stage,
            "rejection_reason": item.rejection,
            "timestamp": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
            "resolved_prompt": actual_positive or plan.positive_prompt or self.config.positive_prompt,
            "environment_fingerprint": self._runtime_fingerprint(),
            "quality_gate": {
                "gated": plan.gated,
                "strict_seed_lock": plan.strict_seed_lock,
                "auto_eye_repair": plan.auto_eye_repair,
                "framing": plan.framing,
                "require_pose": plan.require_pose,
                "native_action": native_report.recommended_action if native_report is not None else None,
                "final_action": item.final_report.recommended_action if item.final_report is not None else None,
            },
            "guidance": guidance,
            "python": self._python_executable(),
            "isolation": (
                "Unified pure-checkpoint process shared across Stage 1 and Stage 2 after /free cache release and commit headroom audit."
                if item.shared_server
                else "Stage 1 process exited before the Stage 2 process started; no model overlap across stages."
            ),
            "isolation_reason": item.isolation_reason,
            "native": str(item.native) if item.native is not None else None,
            "selected_native": str(item.selected) if item.selected is not None else None,
            "final": str(item.final) if item.final is not None else None,
            "generated": str(generated),
            "generation": item.generation,
            "finishing": item.finishing,
            "attempts": item.attempts,
            **({"candidates_evaluated": item.candidates_evaluated} if item.candidates_evaluated else {}),
            "logs": str(run_dir),
            "receipt_path": str(receipt_path),
            "selected_settings": {
                "pag": plan.pag,
                "ipadapter_weight": plan.ipadapter_weight,
                "strict_seed_lock": plan.strict_seed_lock,
                "auto_eye_repair": plan.auto_eye_repair,
                "max_seed_retries": plan.max_seed_retries,
                "isolate_stages": plan.isolate_stages,
                "candidates": plan.candidates,
                "native_options": plan.native_options,
                "finish_options": plan.finish_options,
                "runtime_flags": {
                    "fp16_upscaler": plan.flags.fp16_upscaler,
                    "fp16_vae": plan.flags.fp16_vae,
                    "fast_tiled_vae": plan.flags.fast_tiled_vae,
                },
                **({"overrides": overrides} if overrides else {}),
            },
            "quality_inspection": {
                "native": native_dict,
                "final": item.final_report.to_dict() if item.final_report is not None else {},
                "eye_repair": item.eye_repair,
                "repaired": item.repaired_report.to_dict() if item.repaired_report is not None else {},
            },
        }
        if plan.user_idea:
            receipt["user_idea"] = plan.user_idea
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = receipt_path.with_name(f".{receipt_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                json.dump(receipt, stream, indent=2, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, receipt_path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                temporary.unlink()
        item.receipt = receipt

        if native_report is not None and item.native is not None:
            native_seconds = sum(float(attempt["generation"].get("seconds", 0.0)) for attempt in item.attempts)
            finish_seconds = float(item.finishing.get("seconds", 0.0))
            repair_seconds = float((item.eye_repair or {}).get("seconds", 0.0))
            self.ledger.record_run(
                seed=item.seed,
                mode="default_pag" if plan.pag else "default",
                guidance=guidance,
                prompt_idea=plan.user_idea,
                positive_prompt=actual_positive or plan.positive_prompt or self.config.positive_prompt,
                native_path=str(item.native),
                final_path=str(item.final) if item.final is not None else None,
                native_sha256=native_report.pixel_sha256,
                final_sha256=item.final_report.pixel_sha256 if item.final_report is not None else None,
                native_seconds=native_seconds,
                finish_seconds=finish_seconds,
                total_seconds=native_seconds + finish_seconds + repair_seconds,
                face_count=native_report.face_count,
                hand_count=native_report.hand_count,
                heterochromia_score=native_report.heterochromia_score,
                eye_drift_detected=native_report.eye_drift_detected,
                quality_action="reject_seed" if item.rejection else (item.final_report or native_report).recommended_action,
                receipt_path=str(receipt_path.resolve()),
            )
        if item.final is not None and status == "completed":
            print(f"FINISHED: {item.final}", file=sys.stderr, flush=True)
        elif item.final is not None or item.native is not None:
            print(f"GENERATED: {item.final or item.native}", file=sys.stderr, flush=True)
        print(f"RECEIPT: {receipt_path}", file=sys.stderr, flush=True)
