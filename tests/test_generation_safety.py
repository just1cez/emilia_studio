"""Behavioral safety tests; rendering alone is replaced by CPU image fixtures."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emilia_studio.config import load_config
from emilia_studio.engine import EmiliaRenderEngine, QualityGateRejected, StageResult, StageServer
from emilia_studio.inspector import Detections, InspectionRuntimeError, QualityInspector, _ExternalWorker
from emilia_studio.ledger import ExperimentLedger
from emilia_studio.workflows import EYE_REPAIR_OUTPUT_NODE, FINAL_OUTPUT_NODE, NATIVE_OUTPUT_NODE, PASS1_CANDIDATE_OUTPUT_NODE


def _unpatched_function(*args, **kwargs):
    return None


@pytest.fixture
def runtime_plugin(monkeypatch):
    """Load the actual plugin against an unpatched stub runtime, without ComfyUI or CUDA."""
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    for name in ("model_management", "samplers", "sd", "utils"):
        module = types.ModuleType(f"comfy.{name}")
        setattr(comfy, name, module)
        monkeypatch.setitem(sys.modules, f"comfy.{name}", module)
    comfy.sd.VAE = type("VAE", (), {})
    comfy.utils.tiled_scale_multidim = _unpatched_function
    comfy.utils.lanczos = _unpatched_function
    nodes = types.ModuleType("nodes")
    for name in ("LoadImage", "LoadLatent", "SaveImage"):
        setattr(nodes, name, type(name, (), {"IS_CHANGED": staticmethod(_unpatched_function)}))
    monkeypatch.setitem(sys.modules, "nodes", nodes)
    monkeypatch.setitem(sys.modules, "folder_paths", types.ModuleType("folder_paths"))
    monkeypatch.setitem(sys.modules, "comfy_extras", types.ModuleType("comfy_extras"))
    spec = importlib.util.spec_from_file_location(
        "garment_safety_runtime", ROOT / "patches" / "emilia_runtime_patches" / "__init__.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def garment_node(runtime_plugin):
    import torch

    return runtime_plugin.EmiliaRelativeGarmentSEGS(), torch


def test_unpatched_runtime_is_reported_inactive_and_gets_runtime_replacements(runtime_plugin):
    import comfy.utils

    status = runtime_plugin.verify_patches()
    # The stub VAE and SaveImage have no patched source to read: never claimed as active.
    assert status["vae_memory_management"] is False
    assert status["nodes_io_optimizations"] is False
    # Replaceable hooks are installed by the plugin itself.
    assert comfy.utils.tiled_scale_multidim is runtime_plugin._patched_tiled_scale_multidim
    assert comfy.utils.lanczos is runtime_plugin._patched_lanczos
    assert status["utils_mask_caching"] is True
    assert runtime_plugin.apply_all_patches() == status


@pytest.mark.parametrize("face", [(0, 20, 55, 85), (202, 20, 257, 85), (90, 135, 160, 205)])
@pytest.mark.parametrize("region", ["brooch_and_collar", "bodice_and_peplum", "full_garment"])
@pytest.mark.parametrize("crop_factor", [1.0, 1.6, 4.0])
def test_garment_crop_contains_mask_at_canvas_edges(garment_node, face, region, crop_factor):
    node, torch = garment_node
    image = torch.zeros((1, 259, 257, 3))
    mask = torch.zeros((1, 259, 257))
    x1, y1, x2, y2 = face
    mask[0, y1:y2, x1:x2] = 1
    (shape, segments), output = node.compute_segs(image, mask, region, crop_factor, 16)
    assert shape == (259, 257)
    assert len(segments) == 1
    seg = segments[0]
    cx1, cy1, cx2, cy2 = seg.crop_region
    gx1, gy1, gx2, gy2 = seg.bbox
    assert 0 <= cx1 <= gx1 < gx2 <= cx2 <= 257
    assert 0 <= cy1 <= gy1 < gy2 <= cy2 <= 259
    assert seg.cropped_mask.shape == (cy2 - cy1, cx2 - cx1)
    assert seg.confidence is None
    assert np.isfinite(seg.cropped_mask).all()
    assert 0 <= float(output.min()) <= float(output.max()) <= 1
    np.testing.assert_array_equal(output[0, cy1:cy2, cx1:cx2].numpy(), seg.cropped_mask)
    assert float(output.sum()) == pytest.approx(float(seg.cropped_mask.sum()), rel=1e-6)


def test_garment_rejects_ambiguous_components_and_batches(garment_node):
    node, torch = garment_node
    image = torch.zeros((1, 256, 256, 3))
    mask = torch.zeros((1, 256, 256))
    for candidate in (mask.clone(), torch.ones((2, 256, 256))):
        (_, segments), output = node.compute_segs(image, candidate)
        assert not segments and not bool(output.any())
    mask[0, 20:80, 30:80] = 1
    mask[0, 20:80, 150:200] = 1
    (_, segments), output = node.compute_segs(image, mask)
    assert not segments and not bool(output.any())


@pytest.mark.parametrize("feather", [0, 1, 8, 64])
def test_garment_feather_is_inner_cosine(garment_node, feather):
    node, torch = garment_node
    image = torch.zeros((1, 259, 257, 3))
    mask = torch.zeros((1, 259, 257))
    mask[0, 20:85, 80:140] = 1
    (_, segments), output = node.compute_segs(image, mask, feather_px=feather)
    x1, y1, x2, y2 = segments[0].bbox
    row = output[0, (y1 + y2) // 2, x1:x2].numpy()
    f = min(feather, (x2 - x1 - 1) // 2, (y2 - y1 - 1) // 2)
    if f:
        expected = 0.5 - 0.5 * np.cos(np.arange(f + 1) / f * np.pi)
        np.testing.assert_allclose(row[:f + 1], expected, atol=1e-6)
        assert row[0] == row[-1] == 0
    else:
        np.testing.assert_array_equal(row, 1)


def _fixture_image(path: Path, size: tuple[int, int], kind: str) -> None:
    image = Image.new("RGB", size, (128, 128, 128) if kind == "reject" else (230, 230, 230))
    if kind != "reject":
        draw = ImageDraw.Draw(image)
        w, h = size
        draw.rectangle((0, h * 0.8, w, h), fill=(40, 40, 40))
        if kind == "repair":
            draw.ellipse((w * 0.40, h * 0.19, w * 0.44, h * 0.215), fill=(30, 180, 60))
            draw.ellipse((w * 0.56, h * 0.19, w * 0.60, h * 0.215), fill=(30, 180, 60))
    image.save(path)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Real engine, builder, inspector and ledger; only the ComfyUI processes are replaced."""
    config = replace(
        load_config(),
        app_dir=tmp_path / "app",
        output_dir=tmp_path / "output",
        temp_dir=tmp_path / "temp",
        positive_prompt="1girl, emilia, sitting on a garden bench",
    )
    config.app_dir.mkdir()
    (config.app_dir / "main.py").write_text("# fake ComfyUI entrypoint\n", encoding="utf-8")
    reference = config.app_dir / "input" / "official_face_center_clean.png"
    reference.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (128, 128, 128)).save(reference)
    for node in ("comfyui-ipadapter-plus", "comfyui-impact-pack", "comfyui-impact-subpack", "emilia_runtime_patches"):
        (config.app_dir / "custom_nodes" / node).mkdir(parents=True)
    for relative in (
        "models/checkpoints/waiIllustriousSDXL_v170.safetensors",
        "models/vae/sdxl-vae-fp16-fix.safetensors",
        "models/upscale_models/2xNomosUni_esrgan_multijpg.safetensors",
        "models/ultralytics/segm/Anzhc Face seg 640 v2 y8n.pt",
        "models/ultralytics/bbox/hand_yolov8n.pt",
        "models/sams/sam_vit_b_01ec64.pth",
        "models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
        "models/ipadapter/ip-adapter-plus-face_sdxl_vit-h.safetensors",
    ):
        path = config.app_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test model")
    config.output_dir.mkdir()
    ledger = ExperimentLedger(tmp_path / "ledger.sqlite3", config)
    engine = EmiliaRenderEngine(config=config, inspector=QualityInspector(use_yolo=False), ledger=ledger)
    calls = []
    servers = []
    sequence = []

    class FreeResponse:
        status = 204

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def read(self):
            return b""

    class FreeSession:
        def post(self, *_args, **_kwargs):
            return FreeResponse()

    @asynccontextmanager
    async def stage_server(stage, run_dir, port, flags):
        servers.append(stage)
        yield StageServer(
            session=FreeSession(),
            base_url="http://test",
            home=run_dir / stage,
            temp_dir=run_dir / stage / "temp",
            process=None,
        )

    async def execute(server, *, graph, stage, log_dir=None, on_first_progress=None):
        kind = sequence.pop(0)
        if kind == "crash":
            raise RuntimeError(f"{stage}: simulated ComfyUI failure")
        calls.append((stage, graph))
        filename = f"{len(calls):02d}_{stage}.png"
        if stage.startswith("finish"):
            node_id, size = FINAL_OUTPUT_NODE, (2304, 3456)
        elif stage.startswith("eye_repair"):
            node_id, size = EYE_REPAIR_OUTPUT_NODE, (1152, 1728)
        elif "_cand_" in stage:
            latent = graph.get("5", {}).get("inputs", {})
            node_id, size = PASS1_CANDIDATE_OUTPUT_NODE, (int(latent.get("width", 832)), int(latent.get("height", 1216)))
        else:
            if "51" in graph:
                scale = graph["51"]["inputs"]
                size = (int(scale["width"]), int(scale["height"]))
            else:
                latent = graph.get("5", {}).get("inputs", {})
                size = (int(latent.get("width", 1152)), int(latent.get("height", 1728)))
            node_id = NATIVE_OUTPUT_NODE
        _fixture_image(config.output_dir / filename, size, kind)
        return StageResult(stage=stage, prompt_id="pid", seconds=1.0, outputs={node_id: {"images": [{"filename": filename}]}}, submitted_graph=graph)

    import emilia_studio.engine as engine_mod

    monkeypatch.setattr(engine_mod, "_commit_headroom_gib", lambda: 12.0)
    monkeypatch.setattr(engine, "_stage_server", stage_server)
    monkeypatch.setattr(engine, "_execute_graph", execute)
    return engine, sequence, calls, servers


def _output_ref(path: str) -> str:
    return f"{Path(path).name} [output]"


def test_preflight_rejects_missing_runtime_before_stage_launch(tmp_path, monkeypatch):
    config = replace(
        load_config(),
        app_dir=tmp_path / "missing-app",
        output_dir=tmp_path / "output",
        temp_dir=tmp_path / "temp",
    )
    engine = EmiliaRenderEngine(
        config=config,
        inspector=QualityInspector(use_yolo=False),
        ledger=ExperimentLedger(tmp_path / "ledger.sqlite3", config),
    )

    def stage_must_not_start(*_args, **_kwargs):
        raise AssertionError("stage launch must not run after preflight failure")

    monkeypatch.setattr(engine, "_stage_server", stage_must_not_start)
    with pytest.raises(RuntimeError, match=r"preflight: ComfyUI app/main.py is missing"):
        asyncio.run(engine.render_batch_pipeline(seeds=[1], strict_seed_lock=False))


def test_rejected_seed_exhaustion_never_finishes_and_saves_receipt(pipeline):
    engine, sequence, calls, servers = pipeline
    sequence.extend(["reject", "reject"])
    with pytest.raises(QualityGateRejected) as caught:
        asyncio.run(engine.render_pipeline(seed=123, strict_seed_lock=False, max_seed_retries=1))
    assert [name for name, _ in calls] == ["native", "native_retry_2"]
    assert servers == ["unified"]
    assert caught.value.receipt_path.parent == engine.config.output_dir
    receipt = json.loads(caught.value.receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "quality_rejected"
    assert receipt["final"] is None
    assert [attempt["seed"] for attempt in receipt["attempts"]] == [123, 1123]
    assert all(not attempt["inspection"]["passed"] for attempt in receipt["attempts"])
    assert engine.ledger.get_summary_stats()["total_runs"] == 1


def test_retry_acceptance_reaches_finish(pipeline):
    engine, sequence, calls, servers = pipeline
    sequence.extend(["reject", "accept", "accept"])
    receipt = asyncio.run(engine.render_pipeline(seed=123, strict_seed_lock=False, max_seed_retries=1))
    assert [name for name, _ in calls] == ["native", "native_retry_2", "finish"]
    assert servers == ["unified"]
    assert receipt["seed"] == 1123
    assert receipt["quality_inspection"]["final"]["passed"]


@pytest.mark.parametrize("kind", ["reject", "repair"])
def test_strict_seed_lock_preserves_stage_sequence_and_seed(pipeline, kind):
    engine, sequence, calls, _ = pipeline
    sequence.extend([kind, kind])
    receipt = asyncio.run(engine.render_pipeline(seed=123, strict_seed_lock=True, max_seed_retries=3, auto_eye_repair=True))
    assert [name for name, _ in calls] == ["native", "finish"]
    assert receipt["seed"] == 123
    assert len(receipt["attempts"]) == 1
    assert not receipt["quality_inspection"]["native"]["passed"]
    assert receipt["quality_inspection"]["native"]["effective_action"] == "accept"
    assert receipt["quality_inspection"]["eye_repair"] is None
    assert calls[0][1] == engine.builder.build_native(
        seed=123, ipadapter_weight=0.0,
        filename_prefix=calls[0][1][NATIVE_OUTPUT_NODE]["inputs"]["filename_prefix"],
    )
    finish_prefix = calls[1][1][FINAL_OUTPUT_NODE]["inputs"]["filename_prefix"].removesuffix("/finished")
    assert calls[1][1] == engine.builder.build_finish(
        image_path=_output_ref(receipt["native"]), seed=123, filename_prefix=finish_prefix,
    )


@pytest.mark.parametrize("repaired_kind", ["reject", "repair", "accept"])
def test_eye_repair_is_reinspected_before_finish(pipeline, repaired_kind):
    engine, sequence, calls, servers = pipeline
    sequence.extend(["repair", repaired_kind, "accept"])
    operation = engine.render_pipeline(strict_seed_lock=False, auto_eye_repair=True)
    if repaired_kind == "accept":
        receipt = asyncio.run(operation)
        assert [name for name, _ in calls] == ["native", "eye_repair", "finish"]
        assert receipt["quality_inspection"]["repaired"]["passed"]
        assert calls[-1][1]["1"]["inputs"]["image"] == _output_ref(receipt["selected_native"])
        assert receipt["selected_native"] != receipt["native"]
    else:
        with pytest.raises(QualityGateRejected) as caught:
            asyncio.run(operation)
        assert [name for name, _ in calls] == ["native", "eye_repair"]
        assert not caught.value.receipt["quality_inspection"]["repaired"]["passed"]
    # Pure-checkpoint runs reuse a single unified process across Stage 1, eye repair, and Stage 2.
    assert servers == ["unified"]


def test_final_rejection_has_receipt_without_success(pipeline):
    engine, sequence, calls, _ = pipeline
    sequence.extend(["accept", "reject"])
    with pytest.raises(QualityGateRejected) as caught:
        asyncio.run(engine.render_pipeline(strict_seed_lock=False))
    assert [name for name, _ in calls] == ["native", "finish"]
    assert Path(caught.value.receipt["final"]).is_file()
    assert caught.value.receipt_path.is_file()


@pytest.mark.parametrize("options", [{"native_options": {"width": 64}}, {"finish_options": {"seed": 9}}, {"finish_options": {"upscale_factor": 1}}])
def test_pipeline_rejects_nonwhitelisted_options_before_stages(pipeline, options):
    engine, _, calls, _ = pipeline
    with pytest.raises(ValueError):
        asyncio.run(engine.render_pipeline(**options))
    assert not calls


def test_ledger_error_propagates_after_receipt_saved(pipeline):
    engine, sequence, _, _ = pipeline
    sequence.extend(["reject"])
    engine.ledger.db_path = engine.config.output_dir
    with pytest.raises(Exception) as caught:
        asyncio.run(engine.render_pipeline(strict_seed_lock=False))
    assert not isinstance(caught.value, QualityGateRejected)
    receipts = list(engine.config.output_dir.glob("*.run.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text(encoding="utf-8"))["status"] == "quality_rejected"


def test_settled_seeds_keep_receipts_when_a_later_seed_crashes(pipeline):
    engine, sequence, calls, _ = pipeline
    sequence.extend(["reject", "accept", "accept", "accept", "crash"])
    with pytest.raises(RuntimeError, match="simulated ComfyUI failure"):
        asyncio.run(engine.render_batch_pipeline(seeds=[1, 2, 3], strict_seed_lock=False))
    receipts = sorted(
        (json.loads(path.read_text(encoding="utf-8")) for path in engine.config.output_dir.glob("*.run.json")),
        key=lambda receipt: receipt["requested_seed"],
    )
    assert [(r["requested_seed"], r["status"]) for r in receipts] == [
        (1, "quality_rejected"),
        (2, "completed"),
        (3, "failed"),
    ]
    assert engine.ledger.get_summary_stats()["total_runs"] == 3


def test_duplicate_seeds_receive_distinct_output_namespaces(pipeline):
    engine, sequence, calls, _ = pipeline
    sequence.extend(["accept"] * 4)
    receipts = asyncio.run(engine.render_batch_pipeline(seeds=[77, 77]))
    assert len({receipt["receipt_path"] for receipt in receipts}) == 2
    native_prefixes = [graph[NATIVE_OUTPUT_NODE]["inputs"]["filename_prefix"] for _, graph in calls[:2]]
    final_prefixes = [graph[FINAL_OUTPUT_NODE]["inputs"]["filename_prefix"] for _, graph in calls[2:]]
    assert len(set(native_prefixes)) == len(native_prefixes) == 2
    assert len(set(final_prefixes)) == len(final_prefixes) == 2
    assert all(prefix.startswith("emilia/runs/") for prefix in native_prefixes)


def test_inspection_failure_after_graph_writes_failure_receipt(pipeline, monkeypatch):
    engine, sequence, _, _ = pipeline
    sequence.append("accept")

    async def fail_inspection(*_args, **_kwargs):
        raise RuntimeError("inspection exploded")

    monkeypatch.setattr(
        engine, "_inspect",
        lambda *_args, **_kwargs: asyncio.create_task(fail_inspection()),
    )
    with pytest.raises(RuntimeError, match="inspection exploded"):
        asyncio.run(engine.render_pipeline(seed=77))
    receipts = list(engine.config.output_dir.glob("*.run.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["terminal_status"] == "failed"
    assert receipt["error_stage"] == "native_inspection"
    assert receipt["generated"]


def test_previous_inspection_failure_preserves_current_graph_receipt(pipeline, monkeypatch):
    engine, sequence, _, _ = pipeline
    sequence.extend(["accept", "accept"])

    async def fail_inspection(*_args, **_kwargs):
        raise RuntimeError("inspection exploded")

    monkeypatch.setattr(
        engine, "_inspect",
        lambda *_args, **_kwargs: asyncio.create_task(fail_inspection()),
    )
    with pytest.raises(RuntimeError, match="inspection exploded"):
        asyncio.run(engine.render_batch_pipeline(seeds=[77, 88]))
    receipts = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in engine.config.output_dir.glob("*.run.json")
    ]
    assert {receipt["requested_seed"] for receipt in receipts} == {77, 88}
    assert all(receipt["status"] == "failed" and receipt["generated"] for receipt in receipts)


def test_receipt_publication_is_atomic(pipeline, monkeypatch):
    engine, sequence, _, _ = pipeline
    sequence.append("reject")
    replacements = []
    import emilia_studio.engine as engine_mod

    original_replace = engine_mod.os.replace
    monkeypatch.setattr(engine_mod.os, "replace", lambda source, target: (replacements.append((source, target)), original_replace(source, target))[1])
    with pytest.raises(QualityGateRejected):
        asyncio.run(engine.render_pipeline(strict_seed_lock=False))
    assert replacements
    assert not list(engine.config.output_dir.glob(".*.tmp"))


def test_quality_rejected_final_is_generated_but_not_finished(pipeline, capsys):
    engine, sequence, _, _ = pipeline
    sequence.extend(["accept", "reject"])
    with pytest.raises(QualityGateRejected):
        asyncio.run(engine.render_pipeline(strict_seed_lock=False))
    output = capsys.readouterr().err
    assert "GENERATED:" in output
    assert "FINISHED:" not in output


@pytest.mark.parametrize("boxes", [[], [(20, 20, 80, 80), (100, 20, 160, 80)], [(0, 20, 60, 80)], [(70, 160, 130, 220)]])
def test_garment_diagnostics_unavailable_without_unclipped_single_face(boxes):
    report = QualityInspector(use_yolo=False).analyze_garment_color(Image.new("RGB", (200, 240), "white"), boxes)
    assert not report["available"]
    assert not report["brooch"]["available"]
    assert not report["garment"]["available"]


def test_garment_diagnostics_report_only_observed_color_evidence():
    inspector = QualityInspector(use_yolo=False)
    image = Image.new("RGB", (200, 240), (30, 30, 30))
    box = [(70, 20, 130, 80)]
    assert not inspector.analyze_garment_color(image, box)["available"]
    ImageDraw.Draw(image).rectangle((65, 80, 135, 125), fill=(230, 230, 230))
    ImageDraw.Draw(image).rectangle((95, 88, 105, 98), fill=(25, 170, 75))
    report = inspector.analyze_garment_color(image, box)
    assert report["advisory_only"]
    assert report["brooch"]["available"]
    assert 0 < report["brooch"]["green_pixel_fraction"] < 0.25
    assert report["garment"]["available"]


def test_missing_garment_color_evidence_does_not_reject_image(tmp_path):
    path = tmp_path / "candidate.png"
    _fixture_image(path, (1152, 1728), "accept")
    report = QualityInspector(use_yolo=False).inspect_image(path, stage="native")
    assert not report.garment_analysis["available"]
    assert report.passed


def test_required_eye_repair_disabled_stops_before_finish(pipeline):
    engine, sequence, calls, _ = pipeline
    sequence.append("repair")
    with pytest.raises(QualityGateRejected) as caught:
        asyncio.run(engine.render_pipeline(strict_seed_lock=False, auto_eye_repair=False))
    assert [name for name, _ in calls] == ["native"]
    assert caught.value.receipt["quality_inspection"]["native"]["recommended_action"] == "repair_eyes"


def test_stage_options_reach_real_builders_and_receipt(pipeline):
    engine, sequence, calls, _ = pipeline
    sequence.extend(["accept", "accept"])
    native_options = {"hires_steps": 12, "reference_mode": "single", "camera_angle": "auto"}
    finish_options = {"face_denoise": 0.21, "hand_steps": 14, "upscale_blend_strength": 0.0}
    receipt = asyncio.run(engine.render_pipeline(
        seed=123, native_options=native_options, finish_options=finish_options,
    ))
    assert calls[0][1] == engine.builder.build_native(
        seed=123, ipadapter_weight=0.0,
        filename_prefix=calls[0][1][NATIVE_OUTPUT_NODE]["inputs"]["filename_prefix"],
        **native_options,
    )
    finish_prefix = calls[1][1][FINAL_OUTPUT_NODE]["inputs"]["filename_prefix"].removesuffix("/finished")
    assert calls[1][1] == engine.builder.build_finish(
        image_path=_output_ref(receipt["native"]), seed=123,
        filename_prefix=finish_prefix, **finish_options,
    )
    assert receipt["selected_settings"]["native_options"] == native_options
    assert receipt["selected_settings"]["finish_options"] == finish_options


def test_pose_completeness_rejects_seated_full_body_and_accepts_standing():
    inspector = QualityInspector(use_yolo=False)
    canvas = Image.new("RGB", (1152, 1728))
    body_box = (200.0, 80.0, 900.0, 1620.0)

    # Seated/cropped pose: low ankle confidence (0.12) and low pelvis (hip_y=1200/1728=0.694)
    seated_kpts = [[576.0, 200.0, 0.99]] * 11 + [
        [600.0, 1200.0, 0.95], [500.0, 1200.0, 0.95],
        [600.0, 1500.0, 0.60], [500.0, 1500.0, 0.60],
        [600.0, 1600.0, 0.12], [500.0, 1600.0, 0.10],
    ]
    pose_info_bad = inspector.analyze_pose_completeness(
        canvas,
        Detections(
            face_boxes=[(380.0, 120.0, 760.0, 440.0)],  # fh = 320 -> fh_ratio = 0.1852 > 0.165
            pose_boxes=[body_box], pose_keypoints=[seated_kpts],
        ),
        framing="full_body",
    )
    assert pose_info_bad["full_body_complete"] is False
    for metric in ("face_height_ratio", "max_ankle_confidence", "hip_y_ratio"):
        assert any(metric in reason for reason in pose_info_bad["reasons"])

    # Clean standing full-body pose
    standing_kpts = [[576.0, 200.0, 0.99]] * 11 + [
        [620.0, 800.0, 0.98], [520.0, 800.0, 0.98],
        [620.0, 1150.0, 0.95], [520.0, 1150.0, 0.95],
        [620.0, 1500.0, 0.85], [520.0, 1500.0, 0.85],
    ]
    pose_info_ok = inspector.analyze_pose_completeness(
        canvas,
        Detections(
            face_boxes=[(450.0, 120.0, 680.0, 320.0)],  # fh = 200 -> fh_ratio = 0.1157 <= 0.165
            pose_boxes=[body_box], pose_keypoints=[standing_kpts],
        ),
        framing="full_body",
    )
    assert pose_info_ok["full_body_complete"] is True
    assert pose_info_ok["standing_pose"] is True
    assert pose_info_ok["reasons"] == []


def test_batch_pipeline_reuses_same_stage_sessions_and_isolates_stages(pipeline):
    engine, sequence, calls, servers = pipeline
    sequence.extend(["accept"] * 6)
    receipts = asyncio.run(engine.render_batch_pipeline(seeds=[1001, 1002, 1003]))
    assert [r["requested_seed"] for r in receipts] == [1001, 1002, 1003]
    assert servers == ["unified"]
    assert [name for name, _ in calls] == ["native_1", "native_2", "native_3", "finish_1", "finish_2", "finish_3"]
    assert all(Path(r["receipt_path"]).is_file() for r in receipts)
    assert engine.ledger.get_summary_stats()["total_runs"] == 3


def test_batch_eye_repair_reuses_finish_stage_server_without_extra_boot(pipeline):
    engine, sequence, calls, servers = pipeline
    sequence.extend(["repair", "accept", "accept", "accept", "accept"])
    receipts = asyncio.run(
        engine.render_batch_pipeline(
            seeds=[2001, 2002],
            strict_seed_lock=False,
            auto_eye_repair=True,
            native_steps=24,
            hand_steps=16,
        )
    )
    assert all(r["status"] == "completed" for r in receipts)
    assert servers == ["unified"]
    assert [name for name, _ in calls] == ["native_1", "native_2", "eye_repair_1", "finish_1", "finish_2"]
    assert receipts[0]["selected_settings"]["runtime_flags"] == {
        "fp16_upscaler": True,
        "fp16_vae": True,
        "fast_tiled_vae": True,
    }
    assert receipts[0]["selected_settings"]["overrides"] == {"native_steps": 24, "hand_steps": 16}


def test_isolate_stages_and_ipadapter_force_two_processes(pipeline):
    engine, sequence, _, servers = pipeline
    sequence.extend(["accept", "accept"])
    asyncio.run(engine.render_pipeline(seed=10, isolate_stages=True))
    assert servers == ["native", "finish"]

    servers.clear()
    sequence.extend(["accept", "accept"])
    asyncio.run(engine.render_pipeline(seed=11, ipadapter_weight=0.18))
    assert servers == ["native", "finish"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows commit headroom policy")
def test_low_windows_headroom_forces_isolated_finish(pipeline, monkeypatch):
    import emilia_studio.engine as engine_mod

    engine, sequence, _, servers = pipeline
    sequence.extend(["accept", "accept"])
    monkeypatch.setattr(engine_mod, "_commit_headroom_gib", lambda: 2.0)

    asyncio.run(engine.render_pipeline(seed=12))

    assert servers == ["unified", "finish"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows commit headroom policy")
def test_unknown_windows_headroom_forces_isolated_finish(pipeline, monkeypatch):
    import emilia_studio.engine as engine_mod

    engine, sequence, _, servers = pipeline
    sequence.extend(["accept", "accept"])
    monkeypatch.setattr(engine_mod, "_commit_headroom_gib", lambda: None)

    receipt = asyncio.run(engine.render_pipeline(seed=13))

    assert servers == ["unified", "finish"]
    assert receipt["isolation_reason"] == "Windows commit headroom is unavailable"


def test_free_failure_forces_isolated_finish(pipeline, monkeypatch):
    engine, sequence, _, servers = pipeline
    sequence.extend(["accept", "accept"])

    async def failed_free(_server):
        return False, "HTTP 503"

    monkeypatch.setattr(engine, "_free_server_memory", failed_free)
    receipt = asyncio.run(engine.render_pipeline(seed=14))

    assert servers == ["unified", "finish"]
    assert receipt["isolation_reason"] == "ComfyUI /free failed: HTTP 503"


@pytest.mark.parametrize("status", [204, 503])
def test_free_server_memory_requires_success_status(pipeline, status):
    engine, _, _, _ = pipeline

    class Response:
        def __init__(self, response_status):
            self.status = response_status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def read(self):
            return b""

    class Session:
        def post(self, *_args, **_kwargs):
            return Response(status)

    result = asyncio.run(engine._free_server_memory(
        StageServer(Session(), "http://127.0.0.1:8199", Path("."), Path("."), None)
    ))

    if status == 204:
        assert result == (True, "HTTP 204")
    else:
        assert result == (False, "HTTP 503")


def test_free_server_memory_waits_for_delayed_ack(pipeline):
    engine, _, _, _ = pipeline

    async def exercise():
        entered = asyncio.Event()
        release = asyncio.Event()

        class Response:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

            async def read(self):
                entered.set()
                await release.wait()
                return b'{"released": true}'

        class Session:
            def post(self, *_args, **_kwargs):
                return Response()

        task = asyncio.create_task(engine._free_server_memory(
            StageServer(Session(), "http://127.0.0.1:8199", Path("."), Path("."), None)
        ))
        await entered.wait()
        assert not task.done()
        release.set()
        return await task

    assert asyncio.run(exercise()) == (True, "HTTP 200")


def test_free_ack_timeout_forces_isolated_finish(pipeline, monkeypatch):
    import emilia_studio.engine as engine_mod

    engine, sequence, _, servers = pipeline
    sequence.extend(["accept", "accept"])

    async def timed_out_free(_server):
        await asyncio.sleep(0)
        return False, "acknowledgment timeout"

    def unexpected_headroom_check():
        raise AssertionError("commit headroom must follow a successful release acknowledgment")

    monkeypatch.setattr(engine, "_free_server_memory", timed_out_free)
    monkeypatch.setattr(engine_mod, "_commit_headroom_gib", unexpected_headroom_check)
    receipt = asyncio.run(engine.render_pipeline(seed=15))

    assert servers == ["unified", "finish"]
    assert receipt["isolation_reason"] == "ComfyUI /free failed: acknowledgment timeout"


def test_pass1_best_of_n_candidate_selection_promotes_winner(pipeline):
    engine, sequence, calls, servers = pipeline
    # 3 Pass 1 candidates: cand 1 rejected, cand 2 accepted, cand 3 needs eye repair -> winner is seed 223
    sequence.extend(["reject", "accept", "repair", "accept", "accept"])
    receipt = asyncio.run(engine.render_pipeline(seed=123, candidates=3))
    assert servers == ["unified"]
    assert [name for name, _ in calls] == ["native_cand_1", "native_cand_2", "native_cand_3", "native", "finish"]
    assert receipt["requested_seed"] == 123
    assert receipt["seed"] == 223
    assert len(receipt["candidates_evaluated"]) == 3
    assert [c["seed"] for c in receipt["candidates_evaluated"]] == [123, 223, 323]
    assert calls[3][1]["3"]["inputs"]["seed"] == 223
    assert "53" not in calls[0][1]
    assert PASS1_CANDIDATE_OUTPUT_NODE in calls[0][1]


def test_unmeasurable_eyes_are_reported_unverified_not_violet(tmp_path):
    path = tmp_path / "no_iris.png"
    _fixture_image(path, (1152, 1728), "accept")
    report = QualityInspector(use_yolo=False).inspect_image(path, stage="native")
    assert report.iris_analysis["left_iris_pixel_count"] == 0
    assert report.eye_color_verified is False
    assert report.left_eye_hue_deg is None and report.right_eye_hue_deg is None
    assert report.left_eye_in_violet_range is None and report.heterochromia_score is None
    assert len(report.iris_analysis["unmeasured_eyes"]) == 2
    # Unmeasured is not drift: closed or hidden eyes must not trigger a repair.
    assert report.eye_drift_detected is False and report.recommended_action == "accept"


def test_worker_survives_stderr_larger_than_a_pipe_buffer():
    script = (
        "import sys\n"
        "for line in sys.stdin:\n"
        "    sys.stderr.write('x' * 400000 + '\\n'); sys.stderr.flush()\n"
        "    print('{\"ok\": true}', flush=True)\n"
    )
    worker = _ExternalWorker([sys.executable, "-u", "-c", script])
    try:
        assert worker.request({}, timeout=30) == {"ok": True}
        assert worker.request({}, timeout=30) == {"ok": True}
    finally:
        worker.close()


def test_silent_worker_times_out_with_its_stderr_and_is_stopped():
    script = (
        "import sys, time\n"
        "for line in sys.stdin:\n"
        "    sys.stderr.write('loading detector\\n'); sys.stderr.flush()\n"
        "    time.sleep(120)\n"
    )
    worker = _ExternalWorker([sys.executable, "-u", "-c", script])
    with pytest.raises(InspectionRuntimeError, match="did not answer") as caught:
        worker.request({}, timeout=3)
    assert "loading detector" in str(caught.value)
    assert not worker.alive


def test_adaptive_iris_localization_handles_angled_tilted_eyes_and_single_profile_eye():
    inspector = QualityInspector(use_yolo=False)
    # Tilted angled face where left/right eyes sit at different heights outside fixed 0.36..0.58 band
    angled = Image.new("RGB", (600, 600), (242, 224, 214))
    draw = ImageDraw.Draw(angled)
    face_box = (150.0, 100.0, 450.0, 400.0)  # fw=300, fh=300; fixed band would be y=208..274
    # Place violet irises at y=184 (above fixed 0.36..0.58 band) and y=262 (dy=78 <= 0.30*fh)
    draw.ellipse((205, 170, 235, 198), fill=(150, 70, 220))
    draw.ellipse((345, 248, 375, 276), fill=(148, 68, 218))
    pose = [[[300.0, 250.0, 0.9], [220.0, 184.0, 0.92], [360.0, 262.0, 0.88]]]
    res = inspector.analyze_iris_color(angled, face_bbox=face_box, pose_keypoints=pose, _detect_if_missing=False)
    assert res["eye_color_verified"] is True
    assert res["left_eye_in_violet_range"] is True and res["right_eye_in_violet_range"] is True
    assert res["eye_drift_detected"] is False

    # Side-profile face with only one visible green (drifted) eye
    profile_img = Image.new("RGB", (600, 600), (242, 224, 214))
    pdraw = ImageDraw.Draw(profile_img)
    pdraw.ellipse((215, 210, 248, 242), fill=(40, 195, 70))
    pres = inspector.analyze_iris_color(profile_img, face_bbox=face_box, _detect_if_missing=False)
    assert pres["left_eye_in_violet_range"] is False
    assert pres["right_eye_hue_deg"] is None
    assert pres["eye_drift_detected"] is True


def test_pose_completeness_rejects_hanging_legs_and_half_kneel_that_pass_position_checks():
    # Both poses keep the ankles visible and low in frame, so only the body-proportion rules can see them.
    inspector = QualityInspector(use_yolo=False)
    canvas = Image.new("RGB", (1152, 1728))
    face = [(380.0, 120.0, 760.0, 320.0)]  # fh = 200
    head = [[576.0, 200.0, 0.99]] * 11
    hanging = head + [
        [620.0, 760.0, 0.95], [520.0, 760.0, 0.95],
        [620.0, 900.0, 0.95], [520.0, 900.0, 0.95],
        [620.0, 1180.0, 0.95], [520.0, 1180.0, 0.95],
    ]
    seated = inspector.analyze_pose_completeness(
        canvas, Detections(face_boxes=face, pose_boxes=[(200.0, 80.0, 900.0, 1250.0)], pose_keypoints=[hanging]),
        framing="full_body",
    )
    assert seated["full_body_complete"] is False
    assert any("legs hanging" in reason for reason in seated["reasons"])

    standing_legs = head + [
        [620.0, 800.0, 0.98], [520.0, 800.0, 0.98],
        [620.0, 1150.0, 0.95], [520.0, 1150.0, 0.95],
        [620.0, 1300.0, 0.85], [520.0, 1300.0, 0.85],
    ]
    kneel = inspector.analyze_pose_completeness(
        canvas, Detections(face_boxes=face, pose_boxes=[(200.0, 80.0, 900.0, 1340.0)], pose_keypoints=[standing_legs]),
        framing="full_body",
    )
    assert kneel["full_body_complete"] is False
    assert any("below_hip_face_heights" in reason for reason in kneel["reasons"])
    # Other framings never fail on body proportions.
    portrait = inspector.analyze_pose_completeness(
        canvas, Detections(face_boxes=face, pose_boxes=[(200.0, 80.0, 900.0, 1340.0)], pose_keypoints=[standing_legs]),
        framing="portrait",
    )
    assert portrait["full_body_complete"] is True


def test_pose_completeness_uses_the_best_supported_box_for_the_face():
    # The detector lists a partial upper-body box before the full figure; the gate must judge the full one.
    inspector = QualityInspector(use_yolo=False)
    canvas = Image.new("RGB", (1152, 1728))
    head = [[576.0, 200.0, 0.99]] * 11
    partial = head + [[600.0, 690.0, 0.26], [520.0, 690.0, 0.26], [600.0, 800.0, 0.05], [520.0, 800.0, 0.05],
                      [600.0, 897.0, 0.02], [520.0, 897.0, 0.02]]
    full = head + [[620.0, 800.0, 0.98], [520.0, 800.0, 0.98], [620.0, 1150.0, 0.95], [520.0, 1150.0, 0.95],
                   [620.0, 1500.0, 0.85], [520.0, 1500.0, 0.85]]
    info = inspector.analyze_pose_completeness(
        canvas,
        Detections(face_boxes=[(450.0, 120.0, 680.0, 320.0)],
                   pose_boxes=[(200.0, 75.0, 640.0, 702.0), (200.0, 80.0, 900.0, 1620.0)],
                   pose_keypoints=[partial, full]),
        framing="full_body",
    )
    assert info["full_body_complete"] is True, info["reasons"]
    assert info["max_ankle_confidence"] == 0.85


def test_stage_server_clears_inherited_fast_env_vars_and_pose_gate_respects_seated_prompt(tmp_path, monkeypatch):
    from emilia_studio.config import StudioConfig
    from emilia_studio.engine import RuntimeFlags

    monkeypatch.setenv("EMILIA_FP16_UPSCALER", "1")
    monkeypatch.setenv("EMILIA_FAST_TILED_VAE", "1")
    captured_env: dict[str, str] = {}

    class FakeProc:
        def poll(self):
            return 0

    def fake_popen(cmd, *, env=None, **kwargs):
        captured_env.update(env or {})
        raise RuntimeError("stop-after-env-capture")

    monkeypatch.setattr("emilia_studio.engine.subprocess.Popen", fake_popen)
    monkeypatch.setattr("emilia_studio.engine._assert_port_available", lambda host, port: None)
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    for node in ("comfyui-ipadapter-plus", "emilia_runtime_patches"):
        (app_dir / "custom_nodes" / node).mkdir(parents=True)
    cfg = StudioConfig(root_dir=tmp_path, app_dir=app_dir, conda_python=Path(sys.executable))
    engine = EmiliaRenderEngine(config=cfg)
    with pytest.raises(RuntimeError, match="stop-after-env-capture"):
        asyncio.run(engine._stage_server("native", tmp_path, 8199, RuntimeFlags(fp16_upscaler=False, fp16_vae=False, fast_tiled_vae=False)).__aenter__())
    assert "EMILIA_FP16_UPSCALER" not in captured_env
    assert "EMILIA_FAST_TILED_VAE" not in captured_env

    plan_seated = engine._plan(
        port=8199, pag=False,
        positive_prompt="1girl, emilia, sitting on a garden bench", negative_prompt=None,
        ipadapter_weight=0.18, user_idea=None, strict_seed_lock=False, auto_eye_repair=True,
        max_seed_retries=2, native_options={"framing": "full_body"}, finish_options=None,
        native_steps=None, face_steps=None, hand_steps=None, flags=RuntimeFlags(),
    )
    assert plan_seated.require_pose is False
    plan_standing = engine._plan(
        port=8199, pag=False,
        positive_prompt="1girl, emilia, standing on a garden path", negative_prompt=None,
        ipadapter_weight=0.18, user_idea=None, strict_seed_lock=False, auto_eye_repair=True,
        max_seed_retries=2, native_options={"framing": "full_body"}, finish_options=None,
        native_steps=None, face_steps=None, hand_steps=None, flags=RuntimeFlags(),
    )
    assert plan_standing.require_pose is True


def test_single_missing_hip_still_triggers_low_pelvis_and_local_yolo_error_propagates(tmp_path, monkeypatch):
    from emilia_studio import inspection_worker
    from emilia_studio.inspector import InspectionRuntimeError, _ExternalWorker

    inspector = QualityInspector(use_yolo=False)
    canvas = Image.new("RGB", (1152, 1728))
    head = [[576.0, 200.0, 0.99]] * 11
    # Left hip missing (0, 0, 0), right hip low at y=1200 (0.694 > 0.60).
    kpts = head + [
        [0.0, 0.0, 0.0], [520.0, 1200.0, 0.90],
        [620.0, 1380.0, 0.90], [520.0, 1380.0, 0.90],
        [620.0, 1600.0, 0.85], [520.0, 1600.0, 0.85],
    ]
    info = inspector.analyze_pose_completeness(
        canvas,
        Detections(face_boxes=[(450.0, 120.0, 680.0, 320.0)], pose_boxes=[(200.0, 80.0, 900.0, 1650.0)], pose_keypoints=[kpts]),
        framing="full_body",
    )
    assert info["full_body_complete"] is False
    assert any("hip_y_ratio" in r for r in info["reasons"])

    # In-process YOLO failure must raise InspectionRuntimeError, not fake valid_png=False.
    img = tmp_path / "ok.png"
    _fixture_image(img, (256, 384), "accept")
    bbox_dir = tmp_path / "app" / "models" / "ultralytics" / "bbox"
    bbox_dir.mkdir(parents=True)
    (bbox_dir / "face_yolov8n.pt").write_bytes(b"pt")
    (bbox_dir / "hand_yolov8n.pt").write_bytes(b"pt")
    yolo_inspector = QualityInspector(app_dir=tmp_path / "app", use_yolo=True)
    yolo_inspector._local_yolo = True
    monkeypatch.setattr(inspection_worker, "run_detection", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("corrupt weights")))
    with pytest.raises(InspectionRuntimeError, match="corrupt weights"):
        yolo_inspector.inspect_image(img)

    # External worker must terminate itself when stdout emits invalid JSON.
    worker = _ExternalWorker([sys.executable, "-u", "-c", "import sys; sys.stdin.readline(); print('not-json', flush=True); sys.stdin.readline()"])
    try:
        with pytest.raises(InspectionRuntimeError, match="invalid JSON"):
            worker.request({"cmd": "ping"}, timeout=5.0)
        assert not worker.alive
    finally:
        worker.close()
