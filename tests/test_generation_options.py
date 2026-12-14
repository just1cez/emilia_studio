"""Creative control boundaries rather than snapshots of incidental wording."""
import json
import pytest
from emilia_studio.compiler import OllamaPromptCompiler
from emilia_studio.config import load_config
from emilia_studio.workflows import DEFAULT_VAE, EmiliaWorkflowBuilder


def test_portrait_removes_lower_body_competition():
    compiler = OllamaPromptCompiler(load_config())
    portrait = compiler.build_emilia_prompt('soft moonlight', 'portrait')
    full = compiler.build_emilia_prompt('soft moonlight', 'full_body')
    assert 'boots' not in portrait and 'stockings' not in portrait
    assert 'boots' in full
    assert 'cropped feet' not in compiler.build_emilia_negative(framing='portrait')


def test_cloak_does_not_negate_requested_clothing():
    compiler = OllamaPromptCompiler(load_config())
    positive = compiler.build_emilia_prompt('standing', outfit='cloak')
    negative = set(compiler.build_emilia_negative(outfit='cloak').split(', '))
    assert 'hooded cloak' in positive
    assert not {'hood', 'hooded cloak', 'white cloak'} & negative


def test_companion_removes_solo_constraint():
    compiler = OllamaPromptCompiler(load_config())
    prompt = compiler.build_emilia_prompt('garden', companion='puck')
    assert 'solo' not in set(prompt.split(', '))
    assert 'Puck' in prompt


@pytest.mark.parametrize('options', [
    {'framing': 'invalid'}, {'camera_angle': 'invalid'}, {'reference_mode': 'invalid'},
    {'hires_bridge': 'invalid'}, {'checkpoint_name': '../outside.safetensors'},
    {'hires_denoise': float('nan')}, {'ipadapter_start_at': 0.9, 'ipadapter_end_at': 0.1},
])
def test_invalid_generation_settings_rejected_before_execution(options):
    with pytest.raises(ValueError):
        EmiliaWorkflowBuilder(load_config()).build_native(**options)


def test_outfit_mask_softens_internal_edges():
    import importlib.util
    import sys
    cfg = load_config()
    if not (cfg.app_dir / 'comfy_extras' / 'nodes_mask.py').is_file() or importlib.util.find_spec('torch') is None:
        pytest.skip('ComfyUI runtime or torch unavailable')
    sys.path.insert(0, str(cfg.app_dir))
    try:
        from comfy_extras.nodes_mask import SolidMask, FeatherMask, MaskComposite
        graph = EmiliaWorkflowBuilder(cfg).build_native(skirt_ipadapter_weight=0.35)
        values = {}
        classes = {'SolidMask': SolidMask, 'FeatherMask': FeatherMask, 'MaskComposite': MaskComposite}

        def execute(node_id):
            if node_id not in values:
                node = graph[node_id]
                inputs = {key: execute(value[0])[value[1]] if isinstance(value, list) else value for key, value in node['inputs'].items()}
                values[node_id] = classes[node['class_type']].execute(**inputs)
            return values[node_id]

        mask = execute(graph['44']['inputs']['attn_mask'][0])[0]
        rect = graph['202']['inputs']
        x, y = rect['x'], rect['y']
        assert float(mask[0, y, x]) < 0.01
        assert float(mask[0, y + 100, x + 100]) > 0.9
        assert float(mask[0, y - 1, x - 1]) == 0
    finally:
        sys.path.pop(0)


def test_eye_repair_omits_upscaler_and_sync_visual_skips_links():
    cfg = load_config()
    builder = EmiliaWorkflowBuilder(cfg)
    repair = builder.build_eye_repair('in.png', seed=100)
    for nid in ('13', '14', '15', '16'):
        assert nid not in repair
    assert '22' in repair
    assert repair['90']['inputs']['vae_name'] == DEFAULT_VAE
    assert repair['21']['inputs']['vae'] == ['90', 0]

    vis_path = cfg.visual_workflows_dir / 'Emilia_09_Quality_Finish_2x.json'
    finish = builder.build_finish('in.png', seed=20261027)
    synced = builder.sync_visual_workflow(finish, vis_path)
    nodes_by_id = {str(n['id']): n for n in synced['nodes']}
    assert nodes_by_id['21']['widgets_values_named']['noise_mask_feather'] == 0
    assert nodes_by_id['28']['widgets_values_named']['noise_mask_feather'] == 8


def test_inspector_zero_face_does_not_run_duplicate_detect_anatomy(tmp_path, monkeypatch):
    from PIL import Image
    from emilia_studio.inspector import Detections, QualityInspector

    img_path = tmp_path / 'blank_face.png'
    im = Image.new('RGB', (1152, 1728), (120, 130, 140))
    im.putpixel((10, 10), (250, 250, 250))
    im.putpixel((20, 20), (10, 10, 10))
    im.save(img_path)

    inspector = QualityInspector(use_yolo=False)
    call_count = {'n': 0}

    def fake_detect(image, *, run_pose=True, image_path=None):
        call_count['n'] += 1
        return Detections()

    monkeypatch.setattr(inspector, 'detect_anatomy', fake_detect)
    rep = inspector.inspect_image(img_path, stage='native', framing='portrait')
    assert rep.face_count == 0
    assert rep.recommended_action == 'reject_seed'
    assert call_count['n'] == 1


def test_unclosed_think_tag_and_lora_hires_node_reuse_and_seed_validation():
    from emilia_studio.compiler import clean_generated_prompt

    cleaned = clean_generated_prompt('standing in snow, warm light <think>unclosed reasoning chain...')
    assert '<think>' not in cleaned
    assert cleaned == 'standing in snow, warm light'

    builder = EmiliaWorkflowBuilder(load_config())
    with pytest.raises(ValueError, match='seed'):
        builder.build_native(seed=-1)
    with pytest.raises(ValueError, match='seed'):
        builder.build_native(seed=True)

    g_same_lora = builder.build_native(lora_strength_base=0.25, lora_strength_hires=0.25)
    assert g_same_lora['61']['inputs']['clip'] == ['10', 1]
    assert g_same_lora['53']['inputs']['model'] == ['10', 0]

    g_portrait = builder.build_native(framing='portrait')
    assert 'boots' not in g_portrait['6']['inputs']['text']
    assert 'cropped feet' not in g_portrait['7']['inputs']['text']


def test_posture_bans_follow_the_requested_scene():
    compiler = OllamaPromptCompiler(load_config())
    standing = set(compiler.build_emilia_negative(scene_and_pose_tags='standing on a garden path').split(', '))
    seated = set(compiler.build_emilia_negative(scene_and_pose_tags='sitting on a bench, reading').split(', '))
    assert {'sitting', 'kneeling', 'lying', 'on back'} <= standing
    assert not {'sitting', 'kneeling', 'lying', 'on back'} & seated
    assert 'purple border' in standing and 'purple border' in seated
    builder = EmiliaWorkflowBuilder(load_config())
    custom = set(builder.build_native(positive_prompt='1girl, emilia, sitting on a bench')['7']['inputs']['text'].split(', '))
    default = set(builder.build_native()['7']['inputs']['text'].split(', '))
    assert 'sitting' not in custom and 'purple border' in custom
    assert {'sitting', 'kneeling', 'lying', 'on back'} <= default


def test_non_upright_ideas_and_creative_prompts_omit_standing_lead(tmp_path, monkeypatch):
    from emilia_studio import cli as cli_mod
    from emilia_studio import compiler as compiler_mod
    from emilia_studio.config import requests_upright_pose
    from emilia_studio.engine import EmiliaRenderEngine, RuntimeFlags

    assert requests_upright_pose(None) is True
    assert requests_upright_pose('standing on a balcony') is True
    assert requests_upright_pose('relying on magic while standing on a path') is True
    assert requests_upright_pose('understanding magic, reading book') is False
    assert requests_upright_pose('sitting on a bench near a standing lamp') is False

    cfg = load_config()
    cfg.temp_dir = tmp_path
    compiler = OllamaPromptCompiler(cfg)
    seated_full = compiler.build_emilia_prompt('reading book, sitting pose', 'full_body')
    assert 'standing' not in {t.strip().casefold() for t in seated_full.split(',')}
    assert 'boots' in seated_full
    standing_full = compiler.build_emilia_prompt('standing in garden', 'full_body')
    assert 'standing' in {t.strip().casefold() for t in standing_full.split(',')}

    monkeypatch.setattr(
        compiler_mod, 'http_json',
        lambda *a, **kw: {'message': {'content': 'reading book, sitting pose, holding book with both hands, cozy library'}},
    )
    spec = compiler.compile_idea('emilia看书', use_cache=False)
    assert 'standing' not in {t.strip().casefold() for t in spec.positive_prompt.split(',')}
    assert 'sitting' not in {t.strip().casefold() for t in spec.negative_prompt.split(',')}

    engine = EmiliaRenderEngine(config=cfg)
    plan = engine._plan(
        port=8199, pag=False,
        positive_prompt=spec.positive_prompt, negative_prompt=spec.negative_prompt,
        ipadapter_weight=0.0, user_idea='emilia看书', strict_seed_lock=False, auto_eye_repair=True,
        max_seed_retries=2, native_options={'framing': spec.framing}, finish_options=None,
        native_steps=None, face_steps=None, hand_steps=None, flags=RuntimeFlags(),
    )
    assert plan.require_pose is False

    captured: dict[str, object] = {}

    async def fake_render(self, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr('emilia_studio.engine.EmiliaRenderEngine.render_pipeline', fake_render)
    assert cli_mod.main(['render', '--prompt', 'sitting on a bench reading', '--outfit', 'royal', '--auto-gate']) == 0
    assert 'standing' not in {t.strip().casefold() for t in str(captured['positive_prompt']).split(',')}
    assert 'sitting' not in {t.strip().casefold() for t in str(captured['negative_prompt']).split(',')}

    captured.clear()
    assert cli_mod.main(['render', '--prompt', 'portrait, close-up, reading a book', '--outfit', 'royal']) == 0
    assert captured['native_options']['framing'] == 'portrait'


def test_pose_and_framing_intent_is_source_first_and_object_bounded(tmp_path, monkeypatch):
    from emilia_studio import cli as cli_mod
    from emilia_studio import compiler as compiler_mod
    from emilia_studio.config import pose_intent, requests_standing_pose, requests_upright_pose

    assert pose_intent("她坐在长椅上") == "non_upright"
    assert pose_intent("她行走在花园小径") == "walking"
    assert requests_upright_pose("standing-lamp, background") is False
    assert requests_upright_pose("walking path, stone bridge") is False
    assert requests_standing_pose("walking through a garden") is False
    assert requests_standing_pose("standing in a garden") is True
    assert requests_upright_pose("站立在花园") is True
    assert requests_upright_pose("坐着看书") is False

    cfg = load_config()
    cfg.temp_dir = tmp_path
    monkeypatch.setattr(
        compiler_mod,
        "http_json",
        lambda *a, **kw: {"message": {"content": "portrait, standing, reading book"}},
    )
    spec = OllamaPromptCompiler(cfg).compile_idea("爱蜜莉雅全身坐在长椅上", use_cache=False)
    assert spec.framing == "full_body"
    assert spec.pose_intent == "non_upright"
    tags = {tag.strip().casefold() for tag in spec.positive_prompt.split(",")}
    assert "standing" not in tags
    assert "sitting" in tags
    assert "sitting" not in {tag.strip().casefold() for tag in spec.negative_prompt.split(",")}

    captured: dict[str, object] = {}

    async def fake_render(self, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr("emilia_studio.engine.EmiliaRenderEngine.render_pipeline", fake_render)
    assert cli_mod.main(["render", "--prompt", "walking through a garden"]) == 0
    assert captured["native_options"]["framing"] == "full_body"
    assert "standing" not in {tag.strip().casefold() for tag in str(captured["positive_prompt"]).split(",")}

    async def fake_batch(self, *, seeds, **kwargs):
        captured.update(kwargs)
        return [
            {
                "requested_seed": seeds[0],
                "seed": seeds[0],
                "status": "completed",
                "generation": {},
                "finishing": {},
                "final": None,
                "selected_native": None,
            }
        ]

    monkeypatch.setattr("emilia_studio.engine.EmiliaRenderEngine.render_batch_pipeline", fake_batch)
    assert cli_mod.main(["batch", "--seeds", "11", "--prompt", "坐着读书"]) == 0
    assert captured["native_options"]["framing"] == "full_body"
    assert "standing" not in {tag.strip().casefold() for tag in str(captured["positive_prompt"]).split(",")}


def test_corrupt_ollama_cache_recovers_and_non_emilia_disables_ipa_and_url_scheme_guard(tmp_path, monkeypatch):
    import importlib
    import sys
    import types
    from emilia_studio import compiler as compiler_mod
    from emilia_studio.tui import download_file_with_progress

    cfg = load_config()
    cfg.temp_dir = tmp_path
    cache_file = tmp_path / 'ollama_prompt_cache.json'
    cache_file.write_text('{truncated', encoding='utf-8')
    monkeypatch.setattr(
        compiler_mod, 'http_json',
        lambda *a, **kw: {'message': {'content': 'landscape, snow mountains, clear sky'}},
    )
    comp = OllamaPromptCompiler(cfg)
    spec = comp.compile_idea('雪山风景画', use_cache=True)
    assert spec.is_emilia is False
    assert spec.recommended_ipadapter_weight == 0.0
    assert json.loads(cache_file.read_text(encoding='utf-8'))

    with pytest.raises(ValueError, match='scheme'):
        download_file_with_progress('file:///etc/passwd', tmp_path / 'x.bin')

    stub_pynvml = types.SimpleNamespace(nvmlDeviceGetName=lambda h: b'NVIDIA GeForce RTX 4090')
    monkeypatch.setitem(sys.modules, 'pynvml', stub_pynvml)
    monkeypatch.delitem(sys.modules, 'gpu_profile', raising=False)
    gpu_profile = importlib.import_module('gpu_profile')
    with pytest.raises(RuntimeError, match='CMP 40HX'):
        gpu_profile._apply(object(), object())


def test_gpu_profile_safe_stock_175w_apply(monkeypatch):
    import importlib
    import sys
    import types

    calls: list[tuple[str, tuple]] = []
    state = {'power_mw': 220_000, 'fans': [60, 60], 'offsets': (105_000, 500_000)}

    class FakeNvApi:
        def offsets_khz(self):
            return state['offsets']

        def set_offsets_khz(self, core, mem):
            calls.append(('set_offsets_khz', (core, mem)))
            state['offsets'] = (core, mem)

    stub_pynvml = types.SimpleNamespace(
        nvmlDeviceGetName=lambda h: b'NVIDIA CMP 40HX',
        nvmlDeviceGetPowerManagementLimit=lambda h: state['power_mw'],
        nvmlDeviceSetPowerManagementLimit=lambda h, mw: (calls.append(('set_power', (mw,))), state.__setitem__('power_mw', mw)),
        nvmlDeviceResetGpuLockedClocks=lambda h: calls.append(('reset_locked_clocks', ())),
        nvmlDeviceSetGpuLockedClocks=lambda h, lo, hi: calls.append(('set_locked_clocks', (lo, hi))),
        nvmlDeviceGetNumFans=lambda h: len(state['fans']),
        nvmlDeviceGetTargetFanSpeed=lambda h, i: state['fans'][i],
        nvmlDeviceSetFanSpeed_v2=lambda h, i, pct: (calls.append(('set_fan', (i, pct))), state['fans'].__setitem__(i, pct)),
    )
    monkeypatch.setitem(sys.modules, 'pynvml', stub_pynvml)
    monkeypatch.delitem(sys.modules, 'gpu_profile', raising=False)
    gpu_profile = importlib.import_module('gpu_profile')

    assert gpu_profile.POWER_LIMIT_MW == 175_000
    assert gpu_profile.LOCKED_CLOCKS_MHZ is None
    assert gpu_profile.CORE_OFFSET_KHZ == 0
    assert gpu_profile.MEMORY_OFFSET_KHZ == 0
    assert gpu_profile.FAN_PERCENT == 100

    changes = gpu_profile._apply(object(), FakeNvApi())
    assert 'power_limit=175W' in changes
    assert 'fan0=100%' in changes and 'fan1=100%' in changes
    assert 'offsets=core+0/mem+0MHz' in changes
    assert ('reset_locked_clocks', ()) in calls
    assert not any(name == 'set_locked_clocks' for name, _ in calls)
    assert state == {'power_mw': 175_000, 'fans': [100, 100], 'offsets': (0, 0)}


def test_proportion_angle_priority_and_no_green_color_bleed():
    from emilia_studio.config import DEFAULT_NEGATIVE_PROMPT

    neg_tags = {t.strip() for t in DEFAULT_NEGATIVE_PROMPT.split(',')}
    assert 'long legs' not in neg_tags
    assert {'short legs', 'thick thighs', 'stocky', 'chubby'} <= neg_tags

    compiler = OllamaPromptCompiler(load_config())
    angled = compiler.build_emilia_prompt('standing on a balcony', 'full_body', angle='three-quarter')
    assert angled.index('three-quarter view') < angled.index('white sweetheart bustier cups')
    assert 'slender' in angled

    frozen_pos = compiler.build_emilia_prompt('cathedral window', 'portrait', outfit='frozen-bond', companion='puck')
    frozen_neg = compiler.build_emilia_negative(outfit='frozen-bond', framing='portrait')
    assert 'forest' not in frozen_pos.casefold()
    assert 'green spirit aura' not in frozen_pos.casefold()
    assert 'green dress' in frozen_neg and 'green tint' in frozen_neg


def test_guidance_interval_wraps_every_sampler_model_without_touching_defaults():
    builder = EmiliaWorkflowBuilder(load_config())
    baseline = builder.build_native(seed=20261027)
    graph = builder.inject_guidance_interval(builder.build_native(seed=20261027), 0.35)
    samplers = [key for key, node in baseline.items() if node['class_type'] == 'KSampler']
    assert len(samplers) == 2
    for key in samplers:
        node_id, _ = graph[key]['inputs']['model']
        gate = graph[node_id]
        assert gate['class_type'] == 'EmiliaGuidanceInterval'
        assert gate['inputs'] == {'model': baseline[key]['inputs']['model'], 'sigma_low': 0.35}
    assert {k: v for k, v in graph.items() if k in baseline and k not in samplers} == {
        k: v for k, v in baseline.items() if k not in samplers
    }
    assert builder.build_native(seed=20261027) == baseline


def test_chunk_priority_top_face_crop_beta_scheduler_and_default_fp16_vae():
    from emilia_studio.compiler import outfit_stage_options
    from emilia_studio.config import DEFAULT_NEGATIVE_PROMPT, DEFAULT_POSITIVE_PROMPT

    builder = EmiliaWorkflowBuilder(load_config())
    graph = builder.build_native(seed=20261027)
    # Default Phase B native graph is pure checkpoint (no LoRA / IPAdapter nodes)
    assert '10' not in graph
    assert '40' not in graph
    assert '41' not in graph
    assert '42' not in graph
    assert graph['3']['inputs']['sampler_name'] == 'euler_ancestral'
    assert graph['3']['inputs']['scheduler'] == 'normal'
    assert graph['53']['inputs']['scheduler'] == 'beta'
    assert graph['90']['class_type'] == 'VAELoader'
    assert graph['90']['inputs']['vae_name'] == DEFAULT_VAE
    assert graph['50']['inputs']['vae'] == ['90', 0]
    assert graph['52']['inputs']['vae'] == ['90', 0]
    assert graph['8']['inputs']['vae'] == ['90', 0]
    # Opt-in IPAdapter mode still builds top-cropped face & feathered skirt mask cleanly
    graph_ipa = builder.build_native(seed=20261027, ipadapter_weight=0.18, skirt_ipadapter_weight=0.35)
    assert graph_ipa['101']['class_type'] == 'PrepImageForClipVision'
    assert graph_ipa['101']['inputs']['crop_position'] == 'top'
    assert graph_ipa['101']['inputs']['image'] == ['1', 0]
    assert graph_ipa['42']['inputs']['image'] == ['101', 0]
    assert graph_ipa['42']['inputs']['end_at'] == pytest.approx(0.50)
    assert graph_ipa['44']['inputs']['weight'] == pytest.approx(0.35)
    assert graph_ipa['44']['inputs']['end_at'] == pytest.approx(0.50)
    _, royal_native_opts, _ = outfit_stage_options('royal', 'full_body', 'auto')
    assert royal_native_opts['skirt_ipadapter_weight'] == pytest.approx(0.0)

    compiler = OllamaPromptCompiler(load_config())
    balcony = compiler.build_emilia_prompt('standing on a moonlit balcony, holding a glowing lantern', 'full_body')
    assert balcony.index('moonlit balcony') < balcony.index('white sweetheart bustier cups')
    assert DEFAULT_POSITIVE_PROMPT.index('stone garden path') < DEFAULT_POSITIVE_PROMPT.index('white sweetheart bustier cups')
    assert DEFAULT_NEGATIVE_PROMPT.index('purple border') < DEFAULT_NEGATIVE_PROMPT.index('bad anatomy')
    assert DEFAULT_NEGATIVE_PROMPT.index('sitting') < DEFAULT_NEGATIVE_PROMPT.index('bad anatomy')
