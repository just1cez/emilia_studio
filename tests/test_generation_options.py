"""Creative control boundaries rather than snapshots of incidental wording."""
import json
import pytest
from emilia_studio.compiler import OllamaPromptCompiler
from emilia_studio.config import load_config
from emilia_studio.workflows import EmiliaWorkflowBuilder


def test_portrait_removes_lower_body_competition():
    compiler = OllamaPromptCompiler(load_config())
    portrait = compiler.build_emilia_ultra_prompt('soft moonlight', 'portrait')
    full = compiler.build_emilia_ultra_prompt('soft moonlight', 'full_body')
    assert 'boots' not in portrait and 'stockings' not in portrait
    assert 'boots' in full
    assert 'cropped feet' not in compiler.build_emilia_ultra_negative(framing='portrait')


def test_cloak_does_not_negate_requested_clothing():
    compiler = OllamaPromptCompiler(load_config())
    positive = compiler.build_emilia_ultra_prompt('standing', outfit='cloak')
    negative = set(compiler.build_emilia_ultra_negative(outfit='cloak').split(', '))
    assert 'hooded cloak' in positive
    assert not {'hood', 'hooded cloak', 'white cloak'} & negative


def test_companion_removes_solo_constraint():
    compiler = OllamaPromptCompiler(load_config())
    prompt = compiler.build_emilia_ultra_prompt('garden', companion='puck')
    assert 'solo' not in set(prompt.split(', '))
    assert 'Puck' in prompt


@pytest.mark.parametrize('options', [{'framing':'invalid'}, {'camera_angle':'invalid'}, {'reference_mode':'invalid'}, {'hires_bridge':'invalid'}, {'checkpoint_name':'../outside.safetensors'}, {'hires_denoise':float('nan')}, {'ipadapter_start_at':0.9, 'ipadapter_end_at':0.1}])
def test_invalid_generation_settings_rejected_before_execution(options):
    with pytest.raises(ValueError):
        EmiliaWorkflowBuilder(load_config()).build_ultra_native(**options)

def test_outfit_mask_softens_internal_edges():
    import importlib.util
    import sys
    cfg = load_config()
    if not (cfg.app_dir / 'comfy_extras' / 'nodes_mask.py').is_file() or importlib.util.find_spec('torch') is None:
        pytest.skip('ComfyUI runtime or torch unavailable')
    sys.path.insert(0, str(cfg.app_dir))
    try:
        from comfy_extras.nodes_mask import SolidMask, FeatherMask, MaskComposite
        graph = EmiliaWorkflowBuilder(cfg).build_ultra_native()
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


def test_eye_repair_upscale_false_prunes_realesrgan_nodes_and_sync_visual_skips_links():
    cfg = load_config()
    builder = EmiliaWorkflowBuilder(cfg)
    full_repair = builder.build_eye_repair('in.png', seed=100, upscale=True)
    fast_repair = builder.build_eye_repair('in.png', seed=100, upscale=False)
    for nid in ('13', '14', '15', '16'):
        assert nid in full_repair
        assert nid not in fast_repair
    assert '22' in fast_repair

    vis_path = cfg.visual_workflows_dir / 'Emilia_08_HighRes_Quality_Base_8GB.json'
    api_pag = builder.build_highres_native(seed=20261027, pag=True)
    synced = builder.sync_visual_workflow(api_pag, vis_path)
    nodes_by_id = {str(n['id']): n for n in synced['nodes']}
    assert nodes_by_id['3']['widgets_values'][1] == 'fixed'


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
        builder.build_ultra_native(seed=-1)
    with pytest.raises(ValueError, match='seed'):
        builder.build_ultra_native(seed=True)

    g_same_lora = builder.build_ultra_native(lora_strength_base=0.25, lora_strength_hires=0.25)
    assert g_same_lora['61']['inputs']['clip'] == ['10', 1]
    assert g_same_lora['55']['inputs']['model'] == ['10', 0]

    g_portrait = builder.build_ultra_native(framing='portrait')
    assert 'boots' not in g_portrait['6']['inputs']['text']
    assert 'cropped feet' not in g_portrait['7']['inputs']['text']


def test_posture_bans_follow_the_requested_scene():
    compiler = OllamaPromptCompiler(load_config())
    standing = set(compiler.build_emilia_ultra_negative(scene_and_pose_tags='standing on a garden path').split(', '))
    seated = set(compiler.build_emilia_ultra_negative(scene_and_pose_tags='sitting on a bench, reading').split(', '))
    assert {'sitting', 'kneeling', 'lying', 'on back'} <= standing
    assert not {'sitting', 'kneeling', 'lying', 'on back'} & seated
    # Concept leaks that drew a frame border on unrelated scenes stay banned either way.
    assert 'purple border' in standing and 'purple border' in seated
    # A custom --prompt goes straight to the builder; a seated prompt must not be negated there either.
    builder = EmiliaWorkflowBuilder(load_config())
    custom = set(builder.build_ultra_native(positive_prompt='1girl, emilia, sitting on a bench')['7']['inputs']['text'].split(', '))
    default = set(builder.build_ultra_native()['7']['inputs']['text'].split(', '))
    assert 'sitting' not in custom and 'purple border' in custom
    assert {'sitting', 'kneeling', 'lying', 'on back'} <= default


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


def test_ultra_proportion_angle_priority_and_no_green_color_bleed():
    from emilia_studio.config import DEFAULT_ULTRA_NEGATIVE_PROMPT

    neg_tags = {t.strip() for t in DEFAULT_ULTRA_NEGATIVE_PROMPT.split(',')}
    assert 'long legs' not in neg_tags
    assert {'short legs', 'thick thighs', 'stocky', 'chubby'} <= neg_tags

    compiler = OllamaPromptCompiler(load_config())
    angled = compiler.build_emilia_ultra_prompt('standing on a balcony', 'full_body', angle='three-quarter')
    assert angled.index('three-quarter view') < angled.index('white sweetheart bustier cups')
    assert 'slender' in angled

    frozen_pos = compiler.build_emilia_ultra_prompt('cathedral window', 'portrait', outfit='frozen-bond', companion='puck')
    frozen_neg = compiler.build_emilia_ultra_negative(outfit='frozen-bond', framing='portrait')
    assert 'forest' not in frozen_pos.casefold()
    assert 'green spirit aura' not in frozen_pos.casefold()
    assert 'green dress' in frozen_neg and 'green tint' in frozen_neg


def test_guidance_interval_wraps_every_sampler_model_without_touching_defaults():
    builder = EmiliaWorkflowBuilder(load_config())
    baseline = builder.build_ultra_native(seed=20261027)
    graph = builder.inject_guidance_interval(builder.build_ultra_native(seed=20261027), 0.35)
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
    quality = builder.inject_guidance_interval(builder.build_highres_native(seed=20261027), 0.6)
    assert sum(node['class_type'] == 'EmiliaGuidanceInterval' for node in quality.values()) == 1
    assert builder.build_ultra_native(seed=20261027) == baseline


def test_phase26_ultra_chunk_priority_and_top_face_crop_defaults():
    from emilia_studio.compiler import outfit_stage_options
    from emilia_studio.config import DEFAULT_ULTRA_NEGATIVE_PROMPT, DEFAULT_ULTRA_POSITIVE_PROMPT

    builder = EmiliaWorkflowBuilder(load_config())
    graph = builder.build_ultra_native(seed=20261027)
    # Top-anchored face reference crop preserves crown braid and white rose ornament.
    assert graph['101']['class_type'] == 'PrepImageForClipVision'
    assert graph['101']['inputs']['crop_position'] == 'top'
    assert graph['101']['inputs']['image'] == ['1', 0]
    assert graph['42']['inputs']['image'] == ['101', 0]
    assert graph['42']['inputs']['end_at'] == pytest.approx(0.50)
    assert graph['44']['inputs']['weight'] == pytest.approx(0.35)
    assert graph['44']['inputs']['end_at'] == pytest.approx(0.50)
    assert graph['3']['inputs']['scheduler'] == 'beta'
    assert graph['53']['inputs']['scheduler'] == 'beta'
    _, royal_native_opts, _ = outfit_stage_options('royal', 'full_body', 'auto')
    assert royal_native_opts['skirt_ipadapter_weight'] == pytest.approx(0.35)

    # Scene & posture controls sit ahead of long outfit details (Chunk-1 CLIP priority).
    compiler = OllamaPromptCompiler(load_config())
    balcony = compiler.build_emilia_ultra_prompt('standing on a moonlit balcony, holding a glowing lantern', 'full_body')
    assert balcony.index('moonlit balcony') < balcony.index('white sweetheart bustier cups')
    assert DEFAULT_ULTRA_POSITIVE_PROMPT.index('stone garden path') < DEFAULT_ULTRA_POSITIVE_PROMPT.index('white sweetheart bustier cups')
    assert DEFAULT_ULTRA_NEGATIVE_PROMPT.index('purple border') < DEFAULT_ULTRA_NEGATIVE_PROMPT.index('bad anatomy')
    assert DEFAULT_ULTRA_NEGATIVE_PROMPT.index('sitting') < DEFAULT_ULTRA_NEGATIVE_PROMPT.index('bad anatomy')
