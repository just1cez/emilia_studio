import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import folder_paths  # noqa: E402


def _load_ipadapter_modules():
    cn_dir = Path(folder_paths.__file__).resolve().parent / "custom_nodes" / "comfyui-ipadapter-plus"
    init_file = cn_dir / "__init__.py"
    cap_file = cn_dir / "CrossAttentionPatch.py"
    ipa_file = cn_dir / "IPAdapterPlus.py"
    if not (init_file.is_file() and cap_file.is_file() and ipa_file.is_file()):
        pytest.skip("comfyui-ipadapter-plus not installed under app/custom_nodes")
    pkg_name = "comfyui_ipadapter_plus_testpkg"
    if pkg_name not in sys.modules:
        pkg_spec = importlib.util.spec_from_file_location(
            pkg_name, init_file, submodule_search_locations=[str(cn_dir)]
        )
        pkg_mod = importlib.util.module_from_spec(pkg_spec)
        sys.modules[pkg_name] = pkg_mod
    mods = {}
    for mod_short, path in (("CrossAttentionPatch", cap_file), ("IPAdapterPlus", ipa_file)):
        full = f"{pkg_name}.{mod_short}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, path)
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = pkg_name
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        mods[mod_short] = sys.modules[full]
    return mods["IPAdapterPlus"], mods["CrossAttentionPatch"]


def _make_fake_sdxl_ipadapter_weights(dim=64, cond_dim=32, num_modules=70):
    torch.manual_seed(42)
    ip_sd = {}
    for idx in range(num_modules):
        mk = str(idx * 2 + 1)
        ip_sd[f"{mk}.to_k_ip.weight"] = torch.randn(dim, cond_dim)
        ip_sd[f"{mk}.to_v_ip.weight"] = torch.randn(dim, cond_dim)
    # 1.to_k_ip.weight second dim is output_cross_attention_dim (2048 for real SDXL; use 2048 in execute test)
    return {
        "image_proj": {
            "latents": torch.zeros(1, 16, cond_dim),
            "proj_in.weight": torch.randn(cond_dim, 16),
            "proj_in.bias": torch.zeros(cond_dim),
            "proj_out.weight": torch.randn(cond_dim, cond_dim),
            "proj_out.bias": torch.zeros(cond_dim),
            "norm_out.weight": torch.ones(cond_dim),
            "norm_out.bias": torch.zeros(cond_dim),
            "layers.0.0.norm1.weight": torch.ones(cond_dim),
            "layers.0.0.norm1.bias": torch.zeros(cond_dim),
            "layers.0.0.norm2.weight": torch.ones(cond_dim),
            "layers.0.0.norm2.bias": torch.zeros(cond_dim),
            "layers.0.0.to_q.weight": torch.randn(cond_dim, cond_dim),
            "layers.0.0.to_kv.weight": torch.randn(cond_dim * 2, cond_dim),
            "layers.0.0.to_out.weight": torch.randn(cond_dim, cond_dim),
            "layers.0.1.0.weight": torch.ones(cond_dim),
            "layers.0.1.0.bias": torch.zeros(cond_dim),
            "layers.0.1.1.weight": torch.randn(cond_dim * 4, cond_dim),
            "layers.0.1.3.weight": torch.randn(cond_dim, cond_dim * 4),
        },
        "ip_adapter": ip_sd,
    }


@pytest.mark.parametrize("batch_prompt", [1, 2])
@pytest.mark.parametrize("cond_or_uncond", [[0, 1], [1, 0], [0, 1, 0]])
@pytest.mark.parametrize("embeds_scaling", ["V only", "K+V"])
@pytest.mark.parametrize("use_mask", [False, True])
def test_precomputed_ipadapter_matches_legacy_exact(
    batch_prompt, cond_or_uncond, embeds_scaling, use_mask
):
    ipa_mod, cap_mod = _load_ipadapter_modules()
    torch.manual_seed(1234)
    dim = 64
    cond_dim = 32
    num_modules = 70
    ip_sd = {
        f"{idx * 2 + 1}.to_{kv}_ip.weight": torch.randn(dim, cond_dim)
        for idx in range(num_modules)
        for kv in ("k", "v")
    }
    legacy_ipa = SimpleNamespace(
        ip_layers=ipa_mod.To_KV(ip_sd),
        get_multigpu_clone=lambda device: legacy_ipa,
    )
    cond = torch.randn(1, 16, cond_dim)
    uncond = torch.randn(1, 16, cond_dim)
    precomputed_kv = {}
    with torch.inference_mode():
        for idx in range(num_modules):
            mk = str(idx * 2 + 1)
            precomputed_kv[mk] = (
                legacy_ipa.ip_layers.to_kvs[f"{mk}_to_k_ip"](cond),
                legacy_ipa.ip_layers.to_kvs[f"{mk}_to_k_ip"](uncond),
                legacy_ipa.ip_layers.to_kvs[f"{mk}_to_v_ip"](cond),
                legacy_ipa.ip_layers.to_kvs[f"{mk}_to_v_ip"](uncond),
            )
    pre_ipa = ipa_mod.PrecomputedIPAdapter(precomputed_kv, layers=11)

    b = batch_prompt * len(cond_or_uncond)
    q = torch.randn(b, 48, dim)
    k = torch.randn(b, 77, dim)
    v = torch.randn(b, 77, dim)
    out = torch.randn(b, 48, dim)
    mask = torch.rand(1, 12, 8) if use_mask else None
    extra = {
        "cond_or_uncond": cond_or_uncond,
        "block": ("input", 4),
        "transformer_index": 3,
        "n_heads": 4,
        "original_shape": (b, 4, 12, 8),
    }

    cond_legacy = cond.clone()
    cond_pre = cond.clone()
    ref1 = cap_mod.ipadapter_attention(
        out, q, k, v, extra, module_key="101", ipadapter=legacy_ipa,
        weight=0.45, cond=cond_legacy, uncond=uncond,
        weight_type="ease in-out", mask=mask.clone() if mask is not None else None,
        embeds_scaling=embeds_scaling,
    )
    got1 = cap_mod.ipadapter_attention(
        out, q, k, v, extra, module_key="101", ipadapter=pre_ipa,
        weight=0.45, cond=cond_pre, uncond=uncond,
        weight_type="ease in-out", mask=mask.clone() if mask is not None else None,
        embeds_scaling=embeds_scaling,
    )
    assert torch.equal(got1, ref1)

    # Second call exercises _emilia_kv_cache and _emilia_attn_mask_cache reuse.
    got2 = cap_mod.ipadapter_attention(
        out, q, k, v, extra, module_key="101", ipadapter=pre_ipa,
        weight=0.45, cond=cond_pre, uncond=uncond,
        weight_type="ease in-out", mask=mask.clone() if mask is not None else None,
        embeds_scaling=embeds_scaling,
    )
    assert torch.equal(got2, ref1)


def test_precomputed_ipadapter_multigpu_clone_returns_distinct_container():
    ipa_mod, _ = _load_ipadapter_modules()
    kv = {"1": tuple(torch.randn(1, 4, 8) for _ in range(4))}
    pre = ipa_mod.PrecomputedIPAdapter(kv, layers=11)
    assert pre.get_multigpu_clone(torch.device("cpu")) is pre
    pre.create_multigpu_clone(torch.device("cpu"))
    cloned = pre.get_multigpu_clone(torch.device("cpu"))
    assert isinstance(cloned, ipa_mod.PrecomputedIPAdapter)
    assert cloned.layers == 11
    assert torch.equal(cloned.precomputed_kv["1"][0], kv["1"][0])


def test_ipadapter_execute_frees_module_and_falls_back_for_precise_or_unfold(monkeypatch):
    ipa_mod, _ = _load_ipadapter_modules()

    class DummyModel:
        def __init__(self):
            self.model_options = {"transformer_options": {}}

        def get_model_object(self, name):
            assert name == "model_sampling"
            return SimpleNamespace(percent_to_sigma=lambda p: 1.0 - p)

    class DummyIPAdapter:
        def __init__(self, *a, **kw):
            self.image_proj_model = torch.nn.Linear(4, 4)
            self.ip_layers = ipa_mod.To_KV(
                {f"{idx * 2 + 1}.to_{kv}_ip.weight": torch.randn(8, 4) for idx in range(70) for kv in ("k", "v")}
            )

        def to(self, *a, **kw):
            return self

        def get_image_embeds(self, cond_emb, uncond_emb, batch_size):
            return torch.randn(1, 16, 4), torch.randn(1, 16, 4)

    monkeypatch.setattr(ipa_mod, "IPAdapter", DummyIPAdapter)
    monkeypatch.setattr(ipa_mod.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(ipa_mod.model_management, "unet_dtype", lambda: torch.float32)
    monkeypatch.setattr(ipa_mod.model_management, "soft_empty_cache", lambda: None)
    monkeypatch.setattr(
        ipa_mod,
        "encode_image_masked",
        lambda *a, **kw: SimpleNamespace(penultimate_hidden_states=torch.randn(1, 257, 1280), image_embeds=torch.randn(1, 1024)),
    )

    dummy_weights = _make_fake_sdxl_ipadapter_weights(dim=8, cond_dim=4, num_modules=70)
    # Force is_sdxl=True via 2048 dim on 1.to_k_ip.weight shape check while DummyIPAdapter uses 4
    dummy_weights["ip_adapter"]["1.to_k_ip.weight"] = torch.randn(8, 2048)

    # Normal path uses PrecomputedIPAdapter and releases DummyIPAdapter.
    model_normal = DummyModel()
    out_model, _ = ipa_mod.ipadapter_execute(
        model_normal, dummy_weights, clipvision=SimpleNamespace(), image=torch.zeros(1, 64, 64, 3), weight_type="ease in-out"
    )
    patch = out_model.model_options["transformer_options"]["patches_replace"]["attn2"][("input", 4, 0)]
    assert isinstance(patch.kwargs[0]["ipadapter"], ipa_mod.PrecomputedIPAdapter)
    assert len(patch.kwargs[0]["ipadapter"].precomputed_kv) == 70

    # Fallback path (unfold_batch=True or precise weight_type) retains DummyIPAdapter with image_proj_model freed.
    for kw in ({"unfold_batch": True, "weight_type": "linear"}, {"unfold_batch": False, "weight_type": "style transfer precise"}):
        model_fb = DummyModel()
        out_fb, _ = ipa_mod.ipadapter_execute(
            model_fb, dummy_weights, clipvision=SimpleNamespace(), image=torch.zeros(1, 64, 64, 3), **kw
        )
        fb_patch = out_fb.model_options["transformer_options"]["patches_replace"]["attn2"][("input", 4, 0)]
        fb_ipa = fb_patch.kwargs[0]["ipadapter"]
        assert isinstance(fb_ipa, DummyIPAdapter)
        assert fb_ipa.image_proj_model is None
