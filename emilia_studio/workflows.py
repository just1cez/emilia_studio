"""Workflow construction and auditing for Emilia Studio."""

from __future__ import annotations

import json
from copy import deepcopy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .config import EMILIA_ANGLE_SPECS, ULTRA_FRAMING_LEADS, StudioConfig, drop_unrequested_posture_negatives, load_config

# Node ids of the image a stage hands to the next one; the engine never hard-codes graph layout.
NATIVE_OUTPUT_NODE = "9"
EYE_REPAIR_OUTPUT_NODE = "22"
FINAL_OUTPUT_NODE = "16"

# Official ByteDance full-UNet recipe: CFG 1, Euler + sgm_uniform,
# with the checkpoint matching the inference step count.
# https://huggingface.co/ByteDance/SDXL-Lightning
LIGHTNING_PREVIEW_UNET = "sdxl_lightning_8step_unet.safetensors"
LIGHTNING_PREVIEW_STEPS = 8


def _preview_sampling(pag: bool, steps: int) -> None:
    if pag:
        raise ValueError("SDXL-Lightning preview does not support PAG")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps != LIGHTNING_PREVIEW_STEPS:
        raise ValueError("SDXL-Lightning 8-step preview requires exactly 8 steps")


@dataclass
class WorkflowSpec:
    """Declarative specification for Emilia workflows."""
    graph: Dict[str, Any]
    visual_template: Optional[Path] = None

_PARSED_WORKFLOW_CACHE: dict[tuple[str, int, int], Dict[str, Any]] = {}



def _fast_clone_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _fast_clone_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fast_clone_json(v) for v in obj]
    return obj

def _choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}; got {value!r}")


def _range(name: str, value: float, lower: float, upper: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be finite and between {lower} and {upper}")


def _model_name(name: str, value: str) -> None:
    # ComfyUI resolves category-relative names, including configured extra model paths.
    # Keep an explicit selection intact: a missing model must fail, never substitute.
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty model filename")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or ":" in normalized or any(part in ("", ".", "..") for part in normalized.split("/")):
        raise ValueError(f"{name} must be a category-relative model filename")


class EmiliaWorkflowBuilder:
    """Builder for constructing standard Emilia API graphs."""
    
    def __init__(self, config: StudioConfig | None = None):
        self.config = config or load_config()

    def _load_api(self, name: str) -> Dict[str, Any]:
        path = self.config.workflows_dir / name
        resolved = path.resolve()
        st = resolved.stat()
        key = (str(resolved), st.st_mtime_ns, st.st_size)
        parsed = _PARSED_WORKFLOW_CACHE.get(key)
        if parsed is None:
            parsed = json.loads(resolved.read_text(encoding="utf-8"))
            _PARSED_WORKFLOW_CACHE[key] = parsed
        return _fast_clone_json(parsed)

    @staticmethod
    def inject_external_vae(
        graph: Dict[str, Any],
        vae_name: str = "sdxl-vae-fp16-fix.safetensors",
    ) -> Dict[str, Any]:
        """Rewire checkpoint VAE outputs, including the preview's CLIP/VAE-only loader."""
        _model_name("vae_name", vae_name)
        vae_output = 1 if graph.get("4", {}).get("class_type") == "EmiliaCheckpointConditioning" else 2
        rewired = False
        for node in graph.values():
            inputs = node.get("inputs")
            if isinstance(inputs, dict) and inputs.get("vae") == ["4", vae_output]:
                inputs["vae"] = ["90", 0]
                rewired = True
        if rewired:
            graph["90"] = {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
                "_meta": {"title": f"External VAE ({vae_name})"},
            }
        return graph

    @staticmethod
    def inject_guidance_interval(graph: Dict[str, Any], sigma_low: float) -> Dict[str, Any]:
        """Route every KSampler's model through EmiliaGuidanceInterval (cond only at sigma <= sigma_low)."""
        _range("sigma_low", sigma_low, 0.0, 100.0)
        next_id = max(int(key) for key in graph if key.isdigit()) + 1
        patched: dict[tuple[str, int], list[str | int]] = {}
        for node in list(graph.values()):
            if node.get("class_type") != "KSampler":
                continue
            source = tuple(node["inputs"]["model"])
            if source not in patched:
                patched[source] = [str(next_id), 0]
                graph[str(next_id)] = {
                    "class_type": "EmiliaGuidanceInterval",
                    "inputs": {"model": list(source), "sigma_low": float(sigma_low)},
                    "_meta": {"title": f"Guidance Interval (cond only at sigma <= {sigma_low:g})"},
                }
                next_id += 1
            node["inputs"]["model"] = list(patched[source])
        if not patched:
            raise ValueError("Guidance interval needs a graph with a KSampler")
        return graph

    def build_highres_native(
        self,
        seed: int = 20261027,
        pag: bool = False,
        pag_scale: float = 1.0,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
        width: int = 1152,
        height: int = 1728,
        steps: int = 36,
        cfg: float = 5.5,
        ipadapter_weight: float = 0.4,
        ipadapter_end_at: float = 0.75,
        filename_prefix: str | None = None
    ) -> Dict[str, Any]:
        graph = self._load_api("emilia_ipadapter_highres_production.api.json")
        graph["3"]["inputs"]["seed"] = seed
        graph["3"]["inputs"]["steps"] = steps
        graph["3"]["inputs"]["cfg"] = cfg
        graph["5"]["inputs"].update(width=width, height=height)
        graph["42"]["inputs"].update(weight=ipadapter_weight, end_at=ipadapter_end_at)
        if positive_prompt:
            graph["6"]["inputs"]["text"] = positive_prompt
        if negative_prompt:
            graph["7"]["inputs"]["text"] = negative_prompt
        if filename_prefix:
            graph["9"]["inputs"]["filename_prefix"] = filename_prefix
        
        if pag:
            graph["60"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {"model": graph["3"]["inputs"]["model"], "scale": pag_scale}
            }
            graph["3"]["inputs"]["model"] = ["60", 0]
            if not filename_prefix:
                graph["9"]["inputs"]["filename_prefix"] = "emilia/community/quality_pag_native"
        
        return graph

    def build_highres_finish(
        self,
        image_path: str,
        seed: int = 20261027,
        pag: bool = False,
        face_denoise: float = 0.22,
        hand_denoise: float = 0.24,
        face_steps: int = 20,
        hand_steps: int = 20,
        upscale_factor: float = 2.0
    ) -> Dict[str, Any]:
        graph = self._load_api("emilia_ipadapter_highres_upscale.api.json")
        graph["1"]["inputs"]["image"] = image_path
        graph["21"]["inputs"]["seed"] = (seed + 3) & 0xFFFFFFFFFFFFFFFF
        graph["21"]["inputs"]["denoise"] = face_denoise
        graph["21"]["inputs"]["steps"] = face_steps
        graph["28"]["inputs"]["seed"] = (seed + 4) & 0xFFFFFFFFFFFFFFFF
        graph["28"]["inputs"]["denoise"] = hand_denoise
        graph["28"]["inputs"]["steps"] = hand_steps
        if upscale_factor != 2.0 and "15" in graph and "inputs" in graph["15"]:
            graph["15"]["inputs"]["scale_by"] = round(float(upscale_factor) / 4.0, 4)
        if pag:
            graph["29"]["inputs"]["filename_prefix"] = "emilia/community/quality_pag_refined"
            graph["16"]["inputs"]["filename_prefix"] = "emilia/community/quality_pag_finished"
            
        return graph

    def build_eye_repair(
        self,
        image_path: str,
        seed: int = 20260936,
        denoise: float = 0.42,
        steps: int = 16,
        guide_size: int = 640,
        upscale: bool = True
    ) -> Dict[str, Any]:
        graph = self._load_api("emilia_eye_repair.api.json")
        graph["1"]["inputs"]["image"] = image_path
        graph["21"]["inputs"].update({
            "seed": seed,
            "denoise": denoise,
            "steps": steps,
            "guide_size": guide_size
        })
        if not upscale:
            for node_id in ("13", "14", "15", "16"):
                graph.pop(node_id, None)
        return graph

    def build_ultra_eye_repair(
        self,
        image_path: str,
        seed: int,
        *,
        native_graph: Dict[str, Any],
        lora_name: str | None = None,
        lora_strength: float | None = None,
    ) -> Dict[str, Any]:
        """Eye repair for an ultra native: same checkpoint and LoRA, ultra face prompts.

        The LoRA never drops below 0.25 here, so zero-LoRA alternate outfits still
        get identity guidance while the eyes are repainted.
        """
        if lora_name is not None:
            _model_name("lora_name", lora_name)
        if lora_strength is not None:
            _range("lora_strength", lora_strength, -100.0, 100.0)
        graph = self.build_eye_repair(image_path=image_path, seed=seed, upscale=False)
        native_lora = native_graph["10"]["inputs"]
        strength = max(0.25, float(native_lora["strength_model"] if lora_strength is None else lora_strength))
        graph["4"]["inputs"]["ckpt_name"] = native_graph["4"]["inputs"]["ckpt_name"]
        graph["10"]["inputs"].update(
            lora_name=lora_name or native_lora["lora_name"],
            strength_model=strength,
            strength_clip=strength,
        )
        graph["17"]["inputs"]["text"] = self.config.ultra_face_positive_prompt
        graph["18"]["inputs"]["text"] = self.config.ultra_face_negative_prompt
        graph["21"]["inputs"].update(feather=12, noise_mask_feather=0)
        return graph

    def build_lora_native(
        self,
        positive_prompt: str,
        seed: int,
        width: int = 832,
        height: int = 1216,
        steps: int = 24,
        cfg: float = 5.5,
        filename_prefix: str = "ollama_animagine"
    ) -> Dict[str, Any]:
        graph = self._load_api("emilia_lora_native.api.json")
        graph["3"]["inputs"].update(seed=seed, steps=steps, cfg=cfg)
        graph["5"]["inputs"].update(width=width, height=height)
        graph["6"]["inputs"]["text"] = positive_prompt
        graph["9"]["inputs"]["filename_prefix"] = filename_prefix
        return graph


    def build_ultra_native(
        self,
        seed: int = 20261027,
        pag: bool = False,
        pag_scale: float = 0.8,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
        base_width: int = 832,
        base_height: int = 1216,
        width: int = 1152,
        height: int = 1728,
        base_steps: int = 28,
        hires_steps: int = 18,
        cfg_base: float = 4.5,
        cfg_hires: float = 4.5,
        hires_denoise: float = 0.40,
        rescale_cfg_multiplier: float = 0.75,
        lora_name: str | None = None,
        lora_strength_base: float = 0.25,
        lora_strength_hires: float = 0.0,
        ipadapter_weight: float = 0.18,
        skirt_ipadapter_weight: float = 0.35,
        ipadapter_start_at: float = 0.15,
        ipadapter_end_at: float = 0.50,
        filename_prefix: str | None = None,
        framing: str = "full_body",
        camera_angle: str = "auto",
        reference_mode: str = "single",
        hires_bridge: str = "lanczos",
        checkpoint_name: str = "Illustrious-XL-v0.1.safetensors",
        downscale_factor: float | None = None,
    ) -> Dict[str, Any]:
        """Build ultra native; experimental references/bridge/downscale are opt-in.

        Only front and three-quarter face references are verified. Other angles
        affect text conditioning, not a promise of pose-matched face imagery.
        Portrait omits outfit IPA; upper-body moves its soft mask to the torso.
        ``downscale_factor`` enables Kohya Deep Shrink on the base pass only.
        The graph depends only on its arguments and configuration, never on which
        model files happen to be installed: a missing LoRA, adapter or reference
        image fails ComfyUI validation instead of silently changing the image.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("seed must be a non-negative 64-bit integer")
        _choice("framing", framing, ("full_body", "upper_body", "portrait"))
        _choice("camera_angle", camera_angle, ("auto", "front", "three-quarter", "side", "high-angle", "low-angle"))
        _choice("reference_mode", reference_mode, ("single", "paired"))
        _choice("hires_bridge", hires_bridge, ("lanczos", "anime"))
        _model_name("checkpoint_name", checkpoint_name)
        if lora_name is not None:
            _model_name("lora_name", lora_name)
        if downscale_factor is not None:
            _range("downscale_factor", downscale_factor, 1.0, 9.0)
            if downscale_factor == 1.0:
                raise ValueError("downscale_factor must be greater than 1, or None to disable")
        for name, value in (("base_width", base_width), ("base_height", base_height), ("width", width), ("height", height)):
            if isinstance(value, bool) or not isinstance(value, int) or not 64 <= value <= 16384 or value % 8:
                raise ValueError(f"{name} must be an integer multiple of 8 between 64 and 16384")
        for name, value in (("base_steps", base_steps), ("hires_steps", hires_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10000:
                raise ValueError(f"{name} must be an integer between 1 and 10000")
        for name, value in (("hires_denoise", hires_denoise), ("rescale_cfg_multiplier", rescale_cfg_multiplier), ("ipadapter_start_at", ipadapter_start_at), ("ipadapter_end_at", ipadapter_end_at)):
            _range(name, value, 0.0, 1.0)
        if ipadapter_start_at > ipadapter_end_at:
            raise ValueError("ipadapter_start_at must not exceed ipadapter_end_at")
        for name, value in (("ipadapter_weight", ipadapter_weight), ("skirt_ipadapter_weight", skirt_ipadapter_weight)):
            _range(name, value, 0.0, 3.0)
        if skirt_ipadapter_weight > 0 and framing != "portrait" and ipadapter_end_at < 0.10:
            raise ValueError("ipadapter_end_at must be at least 0.10 for outfit conditioning")
        for name, value in (("cfg_base", cfg_base), ("cfg_hires", cfg_hires), ("pag_scale", pag_scale)):
            _range(name, value, 0.0, 100.0)
        for name, value in (("lora_strength_base", lora_strength_base), ("lora_strength_hires", lora_strength_hires)):
            _range(name, value, -100.0, 100.0)
        pos = positive_prompt or self.config.ultra_positive_prompt
        # A custom positive prompt that does not ask for a standing figure must not have its pose negated.
        neg = negative_prompt or drop_unrequested_posture_negatives(self.config.ultra_negative_prompt, positive_prompt or None)
        if not positive_prompt and framing != "full_body":
            pos = pos.replace(ULTRA_FRAMING_LEADS["full_body"], ULTRA_FRAMING_LEADS[framing])
            if framing == "portrait":
                pos = ", ".join(
                    t.strip()
                    for t in pos.split(",")
                    if not any(w in t for w in ("skirt", "stockings", "boots", "thighs", "zettai", "coattails", "legs"))
                )
        if not negative_prompt and framing != "full_body":
            neg = ", ".join(
                t.strip()
                for t in neg.split(",")
                if t.strip() not in ("cropped feet", "feet out of frame")
            )
        if camera_angle == "auto":
            lowered = pos.casefold()
            for resolved, cues in (("high-angle", ("from above", "high-angle")), ("low-angle", ("from below", "low-angle")), ("side", ("from side", "side profile", "looking back")), ("three-quarter", ("three-quarter", "three quarter", "3/4"))):
                if any(cue in lowered for cue in cues):
                    camera_angle = resolved
                    break
        angle_spec = EMILIA_ANGLE_SPECS[camera_angle]
        if camera_angle != "auto" and angle_spec["tags"]:
            existing_tags = {t.strip().casefold() for t in pos.split(",") if t.strip()}
            missing_angle_tags = [
                t.strip()
                for t in angle_spec["tags"].split(",")
                if t.strip() and t.strip().casefold() not in existing_tags
            ]
            if missing_angle_tags:
                pos = f"{pos}, {', '.join(missing_angle_tags)}"
        verified_faces = ("official_face_center_clean.png", "emilia_official_face_3q.png")
        primary_ref = angle_spec["primary_ref"]
        if primary_ref not in verified_faces:
            raise ValueError(f"No verified face reference configured for {camera_angle!r}")
        # Never feed the registry's action/full-body or unverified angle images to face IPA.
        secondary_ref = next(ref for ref in verified_faces if ref != primary_ref)
        out_prefix = filename_prefix or (
            "emilia/ultra/01_pag_base" if pag else "emilia/ultra/01_base"
        )
        lora_name = lora_name or self.config.ultra_lora_name
        use_skirt_ipa = framing != "portrait" and skirt_ipadapter_weight > 0

        graph: Dict[str, Any] = {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": primary_ref},
                "_meta": {"title": "Official clean center face reference" if primary_ref == "official_face_center_clean.png" else "Verified three-quarter face identity reference (not exact camera-pose guidance)"},
            },
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": checkpoint_name},
                "_meta": {"title": "Illustrious XL v0.1" if checkpoint_name == "Illustrious-XL-v0.1.safetensors" else checkpoint_name},
            },
            "10": {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["4", 0],
                    "clip": ["4", 1],
                    "lora_name": lora_name,
                    "strength_model": lora_strength_base,
                    "strength_clip": lora_strength_base,
                },
                "_meta": {"title": "Emilia Canonical Outfit LoRA (Base Pass)"},
            },
            "11": {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["4", 0],
                    "clip": ["4", 1],
                    "lora_name": lora_name,
                    "strength_model": lora_strength_hires,
                    "strength_clip": lora_strength_hires,
                },
                "_meta": {"title": "Emilia LoRA (1152x1728 Hires Refinement Pass)"},
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": pos, "clip": ["10", 1]},
                "_meta": {"title": "Pass 1: Canonical outfit + scene conditioning"},
            },
            "61": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": pos,
                    "clip": ["4", 1] if lora_strength_hires == 0 else (["10", 1] if lora_strength_hires == lora_strength_base else ["11", 1]),
                },
                "_meta": {"title": "Pass 2: Painterly Illustrious lighting & detail conditioning"},
            },
            "7": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": neg, "clip": ["4", 1]},
                "_meta": {"title": "Anatomy, footwear, cloak & overexposure guardrails"},
            },
            "40": {
                "class_type": "IPAdapterModelLoader",
                "inputs": {"ipadapter_file": "ip-adapter-plus-face_sdxl_vit-h.safetensors"},
                "_meta": {"title": "IPAdapter Plus Face SDXL"},
            },
            "41": {
                "class_type": "CLIPVisionLoader",
                "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"},
                "_meta": {"title": "CLIP Vision ViT-H"},
            },
            "42": {
                "class_type": "IPAdapterAdvanced",
                "inputs": {
                    "model": ["10", 0],
                    "ipadapter": ["40", 0],
                    "image": ["1", 0],
                    "weight": ipadapter_weight,
                    "weight_type": "ease in-out",
                    "combine_embeds": "average",
                    "start_at": ipadapter_start_at,
                    "end_at": ipadapter_end_at,
                    "embeds_scaling": "V only",
                    "clip_vision": ["41", 0],
                },
                "_meta": {"title": "Gentle V-only ease in-out face anchor"},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": base_width, "height": base_height, "batch_size": 1},
                "_meta": {"title": "SDXL Native 832x1216 Proportion Canvas"},
            },
        }
        if reference_mode == "paired" and ipadapter_weight > 0:
            graph["100"] = {
                "class_type": "LoadImage",
                "inputs": {"image": secondary_ref},
                "_meta": {"title": "Complementary verified front/three-quarter face"},
            }
            for node_id, source in (("101", "1"), ("102", "100")):
                graph[node_id] = {
                    "class_type": "PrepImageForClipVision",
                    "inputs": {"image": [source, 0], "interpolation": "LANCZOS", "crop_position": "center", "sharpening": 0.0},
                }
            graph["104"] = {
                "class_type": "ImageBatch",
                "inputs": {"image1": ["101", 0], "image2": ["102", 0]},
            }
            graph["42"]["inputs"]["image"] = ["104", 0]
            graph["42"]["_meta"]["title"] = "Average verified face embeddings (one output image)"
        elif ipadapter_weight > 0:
            # Top-anchored 1:1 crop preserves Emilia's crown braid and white hair rose
            # from the 277x416 official clean reference (center crop clips y < 69).
            graph["101"] = {
                "class_type": "PrepImageForClipVision",
                "inputs": {"image": ["1", 0], "interpolation": "LANCZOS", "crop_position": "top", "sharpening": 0.0},
                "_meta": {"title": "Top-crop face reference to preserve crown braid and rose"},
            }
            graph["42"]["inputs"]["image"] = ["101", 0]
        base_model_ref: list[Any] = ["42", 0] if ipadapter_weight > 0 else ["10", 0]

        if use_skirt_ipa:
            graph["2"] = {
                "class_type": "LoadImage",
                "inputs": {"image": "emilia_official_skirt_and_bodice.png"},
                "_meta": {"title": "Official Emilia bodice, 3-tier scalloped peplum & pleated skirt sheet"},
            }
            graph["103"] = {
                "class_type": "PrepImageForClipVision",
                "inputs": {
                    "image": ["2", 0],
                    "interpolation": "LANCZOS",
                    "crop_position": "center",
                    "sharpening": 0.1,
                },
                "_meta": {"title": "Prepare official skirt reference for CLIP Vision"},
            }
            graph["200"] = {
                "class_type": "SolidMask",
                "inputs": {"value": 0.0, "width": base_width, "height": base_height},
            }
            graph["201"] = {
                "class_type": "SolidMask",
                "inputs": {
                    "value": 1.0,
                    "width": round(base_width * (0.60 if framing == "upper_body" else 0.42)),
                    "height": round(base_height * (0.44 if framing == "upper_body" else 0.34)),
                },
            }
            graph["202"] = {
                "class_type": "MaskComposite",
                "inputs": {
                    "destination": ["200", 0],
                    "source": ["203", 0],
                    "x": round(base_width * (0.20 if framing == "upper_body" else 0.29)),
                    "y": round(base_height * (0.45 if framing == "upper_body" else 0.25)),
                    "operation": "add",
                },
            }
            graph["203"] = {
                "class_type": "FeatherMask",
                "inputs": {
                    "mask": ["201", 0],
                    "left": min(96, graph["201"]["inputs"]["width"] // 2),
                    "top": min(96, graph["201"]["inputs"]["height"] // 2),
                    "right": min(96, graph["201"]["inputs"]["width"] // 2),
                    "bottom": min(96, graph["201"]["inputs"]["height"] // 2),
                },
                "_meta": {"title": "Spatial torso/skirt attention mask (protects background lighting)"},
            }
            graph["43"] = {
                "class_type": "IPAdapterModelLoader",
                "inputs": {"ipadapter_file": "ip-adapter-plus_sdxl_vit-h.safetensors"},
                "_meta": {"title": "General SDXL IPAdapter Plus (Outfit & Skirt Geometry)"},
            }
            graph["44"] = {
                "class_type": "IPAdapterAdvanced",
                "inputs": {
                    "model": base_model_ref,
                    "ipadapter": ["43", 0],
                    "image": ["103", 0],
                    "weight": skirt_ipadapter_weight,
                    "weight_type": "ease in-out",
                    "combine_embeds": "norm average",
                    "start_at": 0.10,
                    "end_at": ipadapter_end_at,
                    "embeds_scaling": "V only",
                    "attn_mask": ["202", 0],
                    "clip_vision": ["41", 0],
                },
                "_meta": {"title": "Spatial-masked official skirt & bodice conditioning"},
            }
            base_model_ref = ["44", 0]

        if pag:
            graph["60"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {"model": base_model_ref, "scale": pag_scale},
            }
            base_model_ref = ["60", 0]

        if rescale_cfg_multiplier > 0:
            graph["46"] = {
                "class_type": "RescaleCFG",
                "inputs": {"model": base_model_ref, "multiplier": rescale_cfg_multiplier},
                "_meta": {"title": "RescaleCFG (prevents highlight blowout & neon saturation)"},
            }
            base_model_ref = ["46", 0]

        if downscale_factor is not None:
            graph["47"] = {
                "class_type": "PatchModelAddDownscale",
                "inputs": {
                    "model": base_model_ref, "block_number": 3,
                    "downscale_factor": downscale_factor, "start_percent": 0.0,
                    "end_percent": 0.35, "downscale_after_skip": True,
                    "downscale_method": "bicubic", "upscale_method": "bicubic",
                },
                "_meta": {"title": "Experimental base-only Kohya Deep Shrink"},
            }
            base_model_ref = ["47", 0]

        graph["3"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": base_model_ref,
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
                "seed": seed,
                "steps": base_steps,
                "cfg": cfg_base,
                "sampler_name": "dpmpp_2m_sde",
                "scheduler": "beta",
                "denoise": 1.0,
            },
            "_meta": {"title": "Pass 1: 832x1216 Global Anatomy & Official Skirt Render"},
        }
        graph["50"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
            "_meta": {"title": "FP32 Tiled Decode 832x1216"},
        }
        graph["51"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["50", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                # 832x1216 is not exactly 2:3; "center" trims ~11 px per side of the
                # base instead of stretching the figure 2.6% taller to 1152x1728.
                "crop": "center",
            },
            "_meta": {"title": "Lanczos Pixel Upscale to 1152x1728 (aspect-preserving center crop)"},
        }
        if hires_bridge == "anime":
            graph["56"] = {
                "class_type": "UpscaleModelLoader",
                "inputs": {"model_name": "RealESRGAN_x4plus_anime_6B.pth"},
            }
            graph["57"] = {
                "class_type": "ImageUpscaleWithModel",
                "inputs": {"upscale_model": ["56", 0], "image": ["50", 0]},
            }
            graph["51"]["inputs"]["image"] = ["57", 0]
            graph["51"]["_meta"]["title"] = "Experimental Anime bridge, Lanczos resized to exact hires canvas"
        graph["52"] = {
            "class_type": "VAEEncodeTiled",
            "inputs": {
                "pixels": ["51", 0],
                "vae": ["4", 2],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
            "_meta": {"title": "FP32 Tiled Encode 1152x1728"},
        }
        hires_model_ref: list[Any] = (
            ["4", 0]
            if lora_strength_hires == 0
            else (["10", 0] if lora_strength_hires == lora_strength_base else ["11", 0])
        )
        if rescale_cfg_multiplier > 0:
            graph["55"] = {
                "class_type": "RescaleCFG",
                "inputs": {"model": hires_model_ref, "multiplier": rescale_cfg_multiplier},
                "_meta": {"title": "Pass 2 RescaleCFG for luminous painterly lighting"},
            }
            hires_model_ref = ["55", 0]

        graph["53"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": hires_model_ref,
                "positive": ["61", 0],
                "negative": ["7", 0],
                "latent_image": ["52", 0],
                "seed": (seed + 1) & 0xFFFFFFFFFFFFFFFF,
                "steps": hires_steps,
                "cfg": cfg_hires,
                "sampler_name": "dpmpp_2m",
                "scheduler": "beta",
                "denoise": hires_denoise,
            },
            "_meta": {"title": "Pass 2: Full-Canvas 1152x1728 Painterly Lighting & Skirt Hires.fix"},
        }
        graph["8"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["53", 0],
                "vae": ["4", 2],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
            "_meta": {"title": "FP32 Tiled Decode 1152x1728"},
        }
        graph["9"] = {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["8", 0],
                "filename_prefix": out_prefix,
            },
            "_meta": {"title": "Save 1152x1728 Multi-Scale Base"},
        }
        return graph

    def build_lightning_preview(
        self,
        seed: int = 20261027,
        pag: bool = False,
        steps: int = LIGHTNING_PREVIEW_STEPS,
        *,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
        width: int = 832,
        height: int = 1216,
        checkpoint_name: str = "Illustrious-XL-v0.1.safetensors",
        filename_prefix: str = "emilia/preview/01_lightning8_unet",
    ) -> Dict[str, Any]:
        """Official distilled UNet, text-only; checkpoint supplies CLIP/VAE only.

        No identity LoRA, image reference, IPA, PAG, hires or CFG override is
        accepted. Negative text is recorded but CFG 1 does not apply negative
        guidance. This is not a production identity/composition or timing promise.
        Requires the EmiliaCheckpointConditioning runtime node, which avoids
        loading the unused checkpoint UNet. External VAE selection is explicit.
        """
        _preview_sampling(pag, steps)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("seed must be a non-negative 64-bit integer")
        for name, value in (("width", width), ("height", height)):
            if isinstance(value, bool) or not isinstance(value, int) or not 64 <= value <= 16384 or value % 8:
                raise ValueError(f"{name} must be an integer multiple of 8 between 64 and 16384")
        _model_name("checkpoint_name", checkpoint_name)
        return {
            "4": {
                "class_type": "EmiliaCheckpointConditioning",
                "inputs": {"ckpt_name": checkpoint_name},
                "_meta": {"title": "Checkpoint CLIP/VAE only (UNet not loaded)"},
            },
            "91": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": LIGHTNING_PREVIEW_UNET, "weight_dtype": "default"},
                "_meta": {"title": "Official ByteDance SDXL-Lightning 8-step UNet"},
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["4", 0], "text": self.config.base_positive_prompt if positive_prompt is None else positive_prompt},
            },
            "7": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["4", 0], "text": self.config.base_negative_prompt if negative_prompt is None else negative_prompt},
                "_meta": {"title": "Negative text recorded; guidance inactive at CFG 1"},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["91", 0], "positive": ["6", 0], "negative": ["7", 0],
                    "latent_image": ["5", 0], "seed": seed, "steps": steps,
                    "cfg": 1.0, "sampler_name": "euler", "scheduler": "sgm_uniform", "denoise": 1.0,
                },
                "_meta": {"title": "Official UNet text-only preview / 8 steps / CFG 1"},
            },
            "8": {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": ["3", 0], "vae": ["4", 1], "tile_size": 512,
                    "overlap": 64, "temporal_size": 64, "temporal_overlap": 8,
                },
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix},
                "_meta": {"title": f"Save {width}x{height} text-only preview (not production)"},
            },
        }

    def build_highres_preview(
        self,
        seed: int = 20261027,
        pag: bool = False,
        steps: int = LIGHTNING_PREVIEW_STEPS,
        *,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
        width: int = 832,
        height: int = 1216,
        checkpoint_name: str = "Illustrious-XL-v0.1.safetensors",
        filename_prefix: str = "emilia/preview/01_quality_lightning8_unet",
    ) -> Dict[str, Any]:
        """Quality-profile text-only preview; see build_lightning_preview's contract."""
        return self.build_lightning_preview(
            seed=seed, pag=pag, steps=steps, positive_prompt=positive_prompt,
            negative_prompt=negative_prompt, width=width, height=height,
            checkpoint_name=checkpoint_name, filename_prefix=filename_prefix,
        )

    def build_ultra_preview(
        self,
        seed: int = 20261027,
        pag: bool = False,
        steps: int = LIGHTNING_PREVIEW_STEPS,
        *,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
        base_width: int = 832,
        base_height: int = 1216,
        framing: str = "full_body",
        camera_angle: str = "auto",
        checkpoint_name: str = "Illustrious-XL-v0.1.safetensors",
        filename_prefix: str = "emilia/preview/01_ultra_lightning8_unet",
    ) -> Dict[str, Any]:
        """Ultra text composition only: no production identity/model patch options.

        Framing/camera angle adjust default text, never select reference images.
        Explicit custom prompts are preserved except missing explicit angle tags.
        Other arguments obey build_lightning_preview's narrow sampling contract.
        """
        _choice("framing", framing, ("full_body", "upper_body", "portrait"))
        _choice("camera_angle", camera_angle, ("auto", "front", "three-quarter", "side", "high-angle", "low-angle"))
        pos = self.config.ultra_positive_prompt if positive_prompt is None else positive_prompt
        neg = self.config.ultra_negative_prompt if negative_prompt is None else negative_prompt
        if positive_prompt is None and framing != "full_body":
            pos = pos.replace(ULTRA_FRAMING_LEADS["full_body"], ULTRA_FRAMING_LEADS[framing])
            if framing == "portrait":
                pos = ", ".join(
                    t.strip() for t in pos.split(",")
                    if not any(w in t for w in ("skirt", "stockings", "boots", "thighs", "zettai", "coattails", "legs"))
                )
        if negative_prompt is None and framing != "full_body":
            neg = ", ".join(t.strip() for t in neg.split(",") if t.strip() not in ("cropped feet", "feet out of frame"))
        if camera_angle != "auto":
            existing = {t.strip().casefold() for t in pos.split(",")}
            missing = [t.strip() for t in EMILIA_ANGLE_SPECS[camera_angle]["tags"].split(",") if t.strip() and t.strip().casefold() not in existing]
            if missing:
                pos = f"{pos}, {', '.join(missing)}"
        return self.build_lightning_preview(
            seed=seed, pag=pag, steps=steps, positive_prompt=pos, negative_prompt=neg,
            width=base_width, height=base_height, checkpoint_name=checkpoint_name,
            filename_prefix=filename_prefix,
        )

    def build_ultra_finish(
        self,
        image_path: str,
        seed: int = 20261027,
        pag: bool = False,
        lora_name: str | None = None,
        lora_strength: float = 0.25,
        face_denoise: float = 0.28,
        hand_denoise: float = 0.40,
        face_steps: int = 20,
        hand_steps: int = 20,
        face_guide_size: int = 768,
        face_max_size: int = 1024,
        hand_guide_size: int = 512,
        hand_max_size: int = 1024,
        upscale_factor: float = 2.0,
        checkpoint_name: str = "Illustrious-XL-v0.1.safetensors",
        garment_region: str | None = None,
        garment_denoise: float = 0.18,
        garment_steps: int = 20,
        upscale_blend_strength: float = 0.0,
        upscaler_name: str = "RealESRGAN_x4plus_anime_6B.pth",
        secondary_upscaler_name: str | None = None,
    ) -> Dict[str, Any]:
        """Build ultra finishing on the shared finish template (face YOLO, hand YOLO + SAM).

        Crop context is sized so ``guide_size * crop_factor`` fits ``max_size``:
        the face (bbox crop 1.6) and hands (crop 2.0) get about 640/512 sampled
        pixels instead of being clamped to ~400/~250 inside the same 1024 canvas.
        The hand detailer samples through a feathered mask (``noise_mask_feather``
        8, which enables DifferentialDiffusion) dilated 12 px past the detector
        mask, so denoise 0.40 can redraw fingers without a hard latent seam.
        ``garment_region`` opts into a face-relative geometry prior, not garment
        detection. It reuses the face mask and hand detailer's sampling settings.
        ``upscale_blend_strength`` mixes Lanczos (or ``secondary_upscaler_name``)
        into the primary upscaler result. Zero keeps the existing one-model path
        and never loads the secondary model. Both branches use the exact target
        size, independent of the selected models' native scale factors.
        Explicit model selections are passed through without fallback.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("seed must be a non-negative 64-bit integer")
        _model_name("checkpoint_name", checkpoint_name)
        _model_name("upscaler_name", upscaler_name)
        if secondary_upscaler_name is not None:
            _model_name("secondary_upscaler_name", secondary_upscaler_name)
        if lora_name is not None:
            _model_name("lora_name", lora_name)
        if garment_region is not None:
            _choice("garment_region", garment_region, ("brooch_and_collar", "bodice_and_peplum", "full_garment"))
        for name, value in (("garment_denoise", garment_denoise), ("face_denoise", face_denoise), ("hand_denoise", hand_denoise), ("upscale_blend_strength", upscale_blend_strength)):
            _range(name, value, 0.0, 1.0)
        _range("lora_strength", lora_strength, -100.0, 100.0)
        _range("upscale_factor", upscale_factor, 0.04, 8.0)
        for name, value in (("face_steps", face_steps), ("hand_steps", hand_steps), ("garment_steps", garment_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10000:
                raise ValueError(f"{name} must be an integer between 1 and 10000")
        for name, value in (("face_guide_size", face_guide_size), ("face_max_size", face_max_size), ("hand_guide_size", hand_guide_size), ("hand_max_size", hand_max_size)):
            if isinstance(value, bool) or not isinstance(value, int) or not 64 <= value <= 16384:
                raise ValueError(f"{name} must be an integer between 64 and 16384")
        if face_guide_size > face_max_size or hand_guide_size > hand_max_size:
            raise ValueError("Detailer guide sizes must not exceed their max sizes")
        lora_name = lora_name or self.config.ultra_lora_name
        graph = self.build_highres_finish(
            image_path=image_path,
            seed=seed,
            pag=pag,
            face_denoise=face_denoise,
            hand_denoise=hand_denoise,
            face_steps=face_steps,
            hand_steps=hand_steps,
            upscale_factor=upscale_factor,
        )
        graph["4"]["inputs"]["ckpt_name"] = checkpoint_name
        if checkpoint_name != "Illustrious-XL-v0.1.safetensors":
            graph["4"]["_meta"]["title"] = checkpoint_name
        graph["13"]["inputs"]["model_name"] = upscaler_name
        if upscaler_name != "RealESRGAN_x4plus_anime_6B.pth":
            graph["13"]["_meta"]["title"] = upscaler_name
        graph["10"]["inputs"]["lora_name"] = lora_name
        graph["10"]["inputs"]["strength_model"] = lora_strength
        graph["10"]["inputs"]["strength_clip"] = lora_strength
        graph["17"]["inputs"]["text"] = self.config.ultra_face_positive_prompt
        graph["18"]["inputs"]["text"] = self.config.ultra_face_negative_prompt
        graph["21"]["inputs"]["guide_size"] = face_guide_size
        graph["21"]["inputs"]["max_size"] = face_max_size
        graph["21"]["inputs"]["bbox_crop_factor"] = 1.6
        graph["21"]["inputs"]["cfg"] = 5.0
        graph["25"]["inputs"]["crop_factor"] = 2.0
        graph["25"]["inputs"]["post_dilation"] = 12
        graph["26"]["inputs"]["text"] = self.config.ultra_hand_positive_prompt
        graph["27"]["inputs"]["text"] = self.config.ultra_hand_negative_prompt
        graph["28"]["inputs"]["guide_size"] = hand_guide_size
        graph["28"]["inputs"]["max_size"] = hand_max_size
        graph["28"]["inputs"]["cfg"] = 5.0
        graph["28"]["inputs"]["noise_mask_feather"] = 8
        refined_image: list[Any] = ["28", 0]
        if garment_region is not None:
            graph["70"] = {
                "class_type": "EmiliaRelativeGarmentSEGS",
                "inputs": {
                    "image": refined_image, "face_mask": ["21", 3],
                    "region": garment_region, "crop_factor": 1.6, "feather_px": 16,
                },
                "_meta": {"title": "Experimental face-relative garment geometry prior (not detection)"},
            }
            graph["71"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": self.config.ultra_brooch_positive_prompt if garment_region == "brooch_and_collar" else f"{self.config.ultra_outfit_canonical}, preserve original garment layout, preserve fabric colors and folds, delicate clean anime lineart",
                    "clip": deepcopy(graph["26"]["inputs"]["clip"]),
                },
            }
            graph["72"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": self.config.ultra_brooch_negative_prompt if garment_region == "brooch_and_collar" else self.config.ultra_negative_prompt, "clip": deepcopy(graph["27"]["inputs"]["clip"])},
            }
            garment_inputs = deepcopy(graph["28"]["inputs"])
            garment_inputs.update(
                image=refined_image, segs=["70", 0], positive=["71", 0],
                negative=["72", 0], seed=(seed + 5) & 0xFFFFFFFFFFFFFFFF,
                denoise=garment_denoise, steps=garment_steps,
            )
            graph["73"] = {
                "class_type": "DetailerForEach",
                "inputs": garment_inputs,
                "_meta": {"title": "Experimental local garment refinement"},
            }
            refined_image = ["73", 0]
            graph["14"]["inputs"]["image"] = refined_image
            graph["29"]["inputs"]["images"] = refined_image
        if upscaler_name != "RealESRGAN_x4plus_anime_6B.pth":
            # A selected model need not be 4x. Derive the final canvas from the
            # refined image instead of assuming its model's enlargement factor.
            graph["85"] = {
                "class_type": "ImageScaleBy",
                "inputs": {"image": refined_image, "upscale_method": "lanczos", "scale_by": upscale_factor},
            }
            graph["86"] = {"class_type": "GetImageSize", "inputs": {"image": ["85", 0]}}
            graph["15"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["14", 0], "upscale_method": "lanczos",
                    "width": ["86", 0], "height": ["86", 1], "crop": "disabled",
                },
            }
        if upscale_blend_strength > 0:
            # Read actual primary output dimensions: multiplying two scale factors
            # independently can round differently on arbitrary source dimensions.
            graph["80"] = {"class_type": "GetImageSize", "inputs": {"image": ["15", 0]}}
            blend_source = refined_image
            if secondary_upscaler_name is not None:
                graph["83"] = {
                    "class_type": "UpscaleModelLoader",
                    "inputs": {"model_name": secondary_upscaler_name},
                }
                graph["84"] = {
                    "class_type": "ImageUpscaleWithModel",
                    "inputs": {"upscale_model": ["83", 0], "image": refined_image},
                }
                blend_source = ["84", 0]
            graph["81"] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": blend_source, "upscale_method": "lanczos",
                    "width": ["80", 0], "height": ["80", 1], "crop": "disabled",
                },
            }
            graph["82"] = {
                "class_type": "ImageBlend",
                "inputs": {
                    "image1": ["15", 0], "image2": ["81", 0],
                    "blend_factor": upscale_blend_strength, "blend_mode": "normal",
                },
                "_meta": {"title": "Experimental dimension-matched upscaler blend"},
            }
            graph["16"]["inputs"]["images"] = ["82", 0]
        if not pag:
            graph["29"]["inputs"]["filename_prefix"] = "emilia/ultra/02_refined"
            graph["16"]["inputs"]["filename_prefix"] = "emilia/ultra/03_finished_2x"
        return graph
    def sync_visual_workflow(self, api_graph: Dict[str, Any], visual_template_path: Path) -> Dict[str, Any]:
        """Synchronizes API graph values into a visual template."""
        visual = json.loads(visual_template_path.read_text(encoding="utf-8"))
        for node in visual.get("nodes", []):
            node_id = str(node["id"])
            if node_id in api_graph:
                inputs = api_graph[node_id].get("inputs", {})
                wvn = node.get("widgets_values_named")
                if wvn is not None:
                    for key in wvn:
                        if key in inputs and not isinstance(inputs[key], list):
                            wvn[key] = inputs[key]
                    node["widgets_values"] = list(wvn.values())
        return visual

    def _canonical_builds(self) -> Dict[str, Any]:
        """Tracked canonical graph file -> the default builder call that must reproduce it exactly."""
        return {
            "emilia_ipadapter_highres_production.api.json": lambda: self.build_highres_native(seed=20261027, pag=False),
            "emilia_ipadapter_highres_upscale.api.json": lambda: self.build_highres_finish(
                image_path="emilia_quality_selected_native.png", seed=20261027, pag=False
            ),
            "emilia_eye_repair.api.json": lambda: self.build_eye_repair(
                image_path="emilia_eye_repair_source.png", seed=20260936
            ),
            "emilia_ultra_multiscale_native.api.json": lambda: self.build_ultra_native(seed=20261027, pag=False),
            "emilia_ultra_multiscale_finish.api.json": lambda: self.build_ultra_finish(
                image_path="emilia_ultra_selected_base.png", seed=20261027, pag=False
            ),
        }

    def canonical_parity(self) -> Dict[str, bool]:
        """Whether each default builder call is key-and-value identical to its tracked canonical graph."""
        parity: Dict[str, bool] = {}
        for name, build in self._canonical_builds().items():
            path = self.config.workflows_dir / name
            parity[name] = path.is_file() and build() == json.loads(path.read_text(encoding="utf-8"))
        return parity

    def audit_workflow_directory(self) -> Dict[str, list[str]]:
        """Classify the JSON files in workflows/api and workflows/reports.

        Canonical graphs are the ones a default builder call must reproduce; every
        other ``.api.json`` is a template input or a historical experiment.
        """
        canonical = set(self._canonical_builds())
        results: Dict[str, list[str]] = {
            "canonical_workflows": [],
            "historical_workflows": [],
            "experiment_reports": [],
        }
        search_dirs = [self.config.workflows_dir]
        reports_dir = self.config.root_dir / "workflows" / "reports"
        if reports_dir.is_dir() and reports_dir not in search_dirs:
            search_dirs.append(reports_dir)
        seen: set[str] = set()
        for d in search_dirs:
            if d is None or not d.is_dir():
                continue
            for p in sorted(d.glob("*.json")):
                name = p.name
                if name in seen:
                    continue
                seen.add(name)
                if name in canonical:
                    results["canonical_workflows"].append(name)
                elif name.endswith(".api.json"):
                    results["historical_workflows"].append(name)
                elif any(sub in name for sub in ["report", "test", "experiment", "evaluation", "run"]):
                    results["experiment_reports"].append(name)
                else:
                    results["historical_workflows"].append(name)
        return results
