"""Declarative single-profile workflow construction and auditing for Emilia Studio."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .config import (
    EMILIA_ANGLE_SPECS,
    FRAMING_LEADS,
    StudioConfig,
    drop_unrequested_posture_negatives,
    load_config,
)

# Node ids of the image a stage hands to the next one; the engine never hard-codes graph layout.
NATIVE_OUTPUT_NODE = "9"
PASS1_CANDIDATE_OUTPUT_NODE = "54"
EYE_REPAIR_OUTPUT_NODE = "22"
FINAL_OUTPUT_NODE = "16"

DEFAULT_CHECKPOINT = "waiIllustriousSDXL_v170.safetensors"
DEFAULT_VAE = "sdxl-vae-fp16-fix.safetensors"
DEFAULT_UPSCALER = "2xNomosUni_esrgan_multijpg.safetensors"
DEFAULT_FACE_DETECTOR = "segm/Anzhc Face seg 640 v2 y8n.pt"


def _upscaler_native_scale(upscaler_name: str) -> float:
    return 2.0 if Path(upscaler_name).name.lower().startswith("2x") else 4.0


@dataclass
class WorkflowSpec:
    """Declarative specification for Emilia workflows."""

    graph: Dict[str, Any]
    visual_template: Optional[Path] = None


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


def _seed(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError("seed must be a non-negative 64-bit integer")


class EmiliaWorkflowBuilder:
    """Builder for constructing Emilia Studio's single canonical multi-scale API graphs."""

    def __init__(self, config: StudioConfig | None = None):
        self.config = config or load_config()

    @staticmethod
    def inject_external_vae(
        graph: Dict[str, Any],
        vae_name: str = DEFAULT_VAE,
    ) -> Dict[str, Any]:
        """Rewire checkpoint VAE outputs (or existing node 90 VAELoader) to ``vae_name``."""
        _model_name("vae_name", vae_name)
        rewired = False
        for node in graph.values():
            inputs = node.get("inputs")
            if isinstance(inputs, dict) and inputs.get("vae") in (["4", 2], ["90", 0]):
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

    def build_native(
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
        cfg_base: float = 5.0,
        cfg_hires: float = 4.5,
        hires_denoise: float = 0.40,
        rescale_cfg_multiplier: float = 0.7,
        lora_name: str | None = None,
        lora_strength_base: float = 0.0,
        lora_strength_hires: float = 0.0,
        ipadapter_weight: float = 0.0,
        skirt_ipadapter_weight: float = 0.0,
        ipadapter_start_at: float = 0.15,
        ipadapter_end_at: float = 0.50,
        filename_prefix: str | None = None,
        framing: str = "full_body",
        camera_angle: str = "auto",
        reference_mode: str = "single",
        hires_bridge: str = "lanczos",
        checkpoint_name: str = DEFAULT_CHECKPOINT,
        vae_name: str | None = DEFAULT_VAE,
        downscale_factor: float | None = None,
    ) -> Dict[str, Any]:
        """Build Stage 1 multi-scale native graph (832x1216 -> 1152x1728 Hires.fix).

        The graph depends only on its arguments and configuration, never on which
        model files happen to be installed: a missing LoRA, adapter, VAE or reference
        image fails ComfyUI validation instead of silently changing the image.
        """
        _seed(seed)
        _choice("framing", framing, ("full_body", "upper_body", "portrait"))
        _choice("camera_angle", camera_angle, ("auto", "front", "three-quarter", "side", "high-angle", "low-angle"))
        _choice("reference_mode", reference_mode, ("single", "paired"))
        _choice("hires_bridge", hires_bridge, ("lanczos", "anime"))
        _model_name("checkpoint_name", checkpoint_name)
        if vae_name is not None:
            _model_name("vae_name", vae_name)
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

        pos = positive_prompt or self.config.positive_prompt
        # A custom positive prompt that does not ask for a standing figure must not have its pose negated.
        neg = negative_prompt or drop_unrequested_posture_negatives(self.config.negative_prompt, positive_prompt or None)
        if not positive_prompt and framing != "full_body":
            pos = pos.replace(FRAMING_LEADS["full_body"], FRAMING_LEADS[framing])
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
            for resolved, cues in (
                ("high-angle", ("from above", "high-angle")),
                ("low-angle", ("from below", "low-angle")),
                ("side", ("from side", "side profile", "looking back")),
                ("three-quarter", ("three-quarter", "three quarter", "3/4")),
            ):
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
        secondary_ref = next(ref for ref in verified_faces if ref != primary_ref)
        out_prefix = filename_prefix or ("emilia/default/01_pag_base" if pag else "emilia/default/01_base")
        lora_name = lora_name or self.config.lora_name
        use_face_ipa = ipadapter_weight > 0
        use_skirt_ipa = framing != "portrait" and skirt_ipadapter_weight > 0
        vae_ref: list[Any] = ["90", 0] if vae_name is not None else ["4", 2]

        graph: Dict[str, Any] = {
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": checkpoint_name},
                "_meta": {"title": "WAI Illustrious SDXL v17.0" if checkpoint_name == DEFAULT_CHECKPOINT else checkpoint_name},
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": base_width, "height": base_height, "batch_size": 1},
                "_meta": {"title": "SDXL Native 832x1216 Proportion Canvas"},
            },
        }
        if vae_name is not None:
            graph["90"] = {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
                "_meta": {"title": f"External VAE ({vae_name})"},
            }

        base_model_ref: list[Any] = ["4", 0]
        base_clip_ref: list[Any] = ["4", 1]
        if lora_strength_base != 0:
            graph["10"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["4", 0],
                    "clip": ["4", 1],
                    "lora_name": lora_name,
                    "strength_model": lora_strength_base,
                    "strength_clip": lora_strength_base,
                },
                "_meta": {"title": "Emilia Optional Outfit LoRA (Base Pass)"},
            }
            base_model_ref = ["10", 0]
            base_clip_ref = ["10", 1]

        if lora_strength_hires == 0:
            hires_model_ref: list[Any] = ["4", 0]
            hires_clip_ref: list[Any] = ["4", 1]
        elif lora_strength_hires == lora_strength_base:
            hires_model_ref = ["10", 0]
            hires_clip_ref = ["10", 1]
        else:
            graph["11"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["4", 0],
                    "clip": ["4", 1],
                    "lora_name": lora_name,
                    "strength_model": lora_strength_hires,
                    "strength_clip": lora_strength_hires,
                },
                "_meta": {"title": "Emilia Optional LoRA (1152x1728 Hires Pass)"},
            }
            hires_model_ref = ["11", 0]
            hires_clip_ref = ["11", 1]

        graph["6"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": pos, "clip": base_clip_ref},
            "_meta": {"title": "Pass 1: Canonical outfit + scene conditioning"},
        }
        graph["61"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": pos, "clip": hires_clip_ref},
            "_meta": {"title": "Pass 2: Hires lighting & detail conditioning"},
        }
        graph["7"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": neg, "clip": ["4", 1]},
            "_meta": {"title": "Anatomy, footwear, cloak & overexposure guardrails"},
        }

        if use_face_ipa or use_skirt_ipa:
            graph["41"] = {
                "class_type": "CLIPVisionLoader",
                "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"},
                "_meta": {"title": "CLIP Vision ViT-H"},
            }
        if use_face_ipa:
            graph["1"] = {
                "class_type": "LoadImage",
                "inputs": {"image": primary_ref},
                "_meta": {"title": "Official clean center face reference" if primary_ref == "official_face_center_clean.png" else "Verified three-quarter face identity reference"},
            }
            graph["40"] = {
                "class_type": "IPAdapterModelLoader",
                "inputs": {"ipadapter_file": "ip-adapter-plus-face_sdxl_vit-h.safetensors"},
                "_meta": {"title": "IPAdapter Plus Face SDXL"},
            }
            graph["42"] = {
                "class_type": "IPAdapterAdvanced",
                "inputs": {
                    "model": base_model_ref,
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
            }
            if reference_mode == "paired":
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
            else:
                graph["101"] = {
                    "class_type": "PrepImageForClipVision",
                    "inputs": {"image": ["1", 0], "interpolation": "LANCZOS", "crop_position": "top", "sharpening": 0.0},
                    "_meta": {"title": "Top-crop face reference to preserve crown braid and rose"},
                }
                graph["42"]["inputs"]["image"] = ["101", 0]
            base_model_ref = ["42", 0]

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
                "sampler_name": "euler_ancestral",
                "scheduler": "normal",
                "denoise": 1.0,
            },
            "_meta": {"title": "Pass 1: 832x1216 Global Anatomy & Canonical Dress Render"},
        }
        graph["50"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["3", 0],
                "vae": list(vae_ref),
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
            "_meta": {"title": "Tiled Decode 832x1216"},
        }
        graph["51"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["50", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
            "_meta": {"title": "Lanczos Pixel Upscale to 1152x1728 (aspect-preserving center crop)"},
        }
        if hires_bridge == "anime":
            graph["56"] = {
                "class_type": "UpscaleModelLoader",
                "inputs": {"model_name": DEFAULT_UPSCALER},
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
                "vae": list(vae_ref),
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
            "_meta": {"title": "Tiled Encode 1152x1728"},
        }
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
            "_meta": {"title": "Pass 2: Full-Canvas 1152x1728 Lighting & Detail Hires.fix"},
        }
        graph["8"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["53", 0],
                "vae": list(vae_ref),
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
            "_meta": {"title": "Tiled Decode 1152x1728"},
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

    def build_pass1_candidate(self, **kwargs: Any) -> Dict[str, Any]:
        """Build a lightweight Pass 1 (832x1216) preview graph for Best-of-N candidate selection.

        Derived directly from :meth:`build_native` so prompts, checkpoint, VAE, CFG,
        and Pass 1 sampling remain 100% identical while skipping Pass 2 Hires.fix.
        """
        prefix = kwargs.pop("filename_prefix", None) or "emilia/candidates/01_pass1"
        graph = self.build_native(filename_prefix=prefix, **kwargs)
        for node_id in ("11", "51", "52", "53", "56", "57", "61", "8", "9"):
            graph.pop(node_id, None)
        graph[PASS1_CANDIDATE_OUTPUT_NODE] = {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["50", 0],
                "filename_prefix": prefix,
            },
            "_meta": {"title": "Save 832x1216 Pass 1 Candidate"},
        }
        return graph

    def build_eye_repair(
        self,
        image_path: str,
        seed: int,
        *,
        native_graph: Dict[str, Any] | None = None,
        checkpoint_name: str = DEFAULT_CHECKPOINT,
        lora_name: str | None = None,
        lora_strength: float | None = None,
        vae_name: str | None = DEFAULT_VAE,
        filename_prefix: str | None = None,
        denoise: float = 0.42,
        steps: int = 16,
        guide_size: int = 640,
    ) -> Dict[str, Any]:
        """Targeted Stage 2 pre-finish face pass to repair iris color drift (no upscale).

        LoRA strength never drops below 0.25 so zero-LoRA alternate outfits still
        receive Emilia eye/face identity guidance during iris repair.
        """
        _seed(seed)
        if lora_name is not None:
            _model_name("lora_name", lora_name)
        if lora_strength is not None:
            _range("lora_strength", lora_strength, -100.0, 100.0)
        if vae_name is not None:
            _model_name("vae_name", vae_name)
        _range("denoise", denoise, 0.0, 1.0)
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 10000:
            raise ValueError("steps must be an integer between 1 and 10000")
        if isinstance(guide_size, bool) or not isinstance(guide_size, int) or not 64 <= guide_size <= 16384:
            raise ValueError("guide_size must be an integer between 64 and 16384")

        ckpt = checkpoint_name
        resolved_lora = lora_name or self.config.lora_name
        strength = 0.0 if lora_strength is None else float(lora_strength)
        if native_graph is not None:
            ckpt = native_graph["4"]["inputs"]["ckpt_name"]
            if "10" in native_graph:
                native_lora = native_graph["10"]["inputs"]
                resolved_lora = lora_name or native_lora["lora_name"]
                if lora_strength is None:
                    strength = float(native_lora["strength_model"])
        _model_name("checkpoint_name", ckpt)
        vae_ref: list[Any] = ["90", 0] if vae_name is not None else ["4", 2]

        graph: Dict[str, Any] = {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": image_path},
                "_meta": {"title": "Native candidate requiring iris repair"},
            },
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": ckpt},
                "_meta": {"title": "WAI Illustrious SDXL v17.0" if ckpt == DEFAULT_CHECKPOINT else ckpt},
            },
        }
        model_ref: list[Any] = ["4", 0]
        clip_ref: list[Any] = ["4", 1]
        if strength != 0.0:
            graph["10"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["4", 0],
                    "clip": ["4", 1],
                    "lora_name": resolved_lora,
                    "strength_model": strength,
                    "strength_clip": strength,
                },
                "_meta": {"title": "Emilia Identity LoRA (Eye Repair)"},
            }
            model_ref = ["10", 0]
            clip_ref = ["10", 1]

        out_prefix = filename_prefix or "emilia/default/eye_repair_native"
        graph.update(
            {
                "17": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": self.config.face_positive_prompt, "clip": clip_ref},
                    "_meta": {"title": "Eye repair positive prompt"},
                },
                "18": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": self.config.face_negative_prompt, "clip": clip_ref},
                    "_meta": {"title": "Eye repair negative prompt"},
                },
                "20": {
                    "class_type": "UltralyticsDetectorProvider",
                    "inputs": {"model_name": DEFAULT_FACE_DETECTOR},
                    "_meta": {"title": "Anime Face Segm Detector (Anzhc YOLOv8n v2)"},
                },
                "21": {
                    "class_type": "FaceDetailer",
                    "inputs": {
                        "image": ["1", 0],
                        "model": model_ref,
                        "clip": clip_ref,
                        "vae": list(vae_ref),
                        "guide_size": guide_size,
                        "guide_size_for": True,
                        "max_size": 1024,
                        "seed": seed,
                        "steps": steps,
                        "cfg": 5.0,
                        "sampler_name": "dpmpp_2m",
                        "scheduler": "karras",
                        "positive": ["17", 0],
                        "negative": ["18", 0],
                        "denoise": denoise,
                        "feather": 12,
                        "noise_mask": True,
                        "noise_mask_feather": 0,
                        "inpaint_model": False,
                        "tiled_encode": False,
                        "tiled_decode": False,
                        "force_inpaint": True,
                        "bbox_threshold": 0.45,
                        "bbox_dilation": 12,
                        "bbox_crop_factor": 2.5,
                        "sam_detection_hint": "none",
                        "sam_dilation": 0,
                        "sam_threshold": 0.93,
                        "sam_bbox_expansion": 0,
                        "sam_mask_hint_threshold": 0.7,
                        "sam_mask_hint_use_negative": "False",
                        "drop_size": 48,
                        "bbox_detector": ["20", 0],
                        "segm_detector_opt": ["20", 1],
                        "wildcard": "",
                        "cycle": 1,
                    },
                    "_meta": {"title": "Targeted iris-repair FaceDetailer"},
                },
                "22": {
                    "class_type": "SaveImage",
                    "inputs": {"images": ["21", 0], "filename_prefix": out_prefix},
                    "_meta": {"title": "Save eye-repaired 1152x1728 native"},
                },
            }
        )
        if vae_name is not None:
            graph["90"] = {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
                "_meta": {"title": f"External VAE ({vae_name})"},
            }
        return graph

    def build_finish(
        self,
        image_path: str,
        seed: int = 20261027,
        pag: bool = False,
        lora_name: str | None = None,
        lora_strength: float = 0.0,
        face_denoise: float = 0.28,
        hand_denoise: float = 0.40,
        face_steps: int = 20,
        hand_steps: int = 20,
        face_guide_size: int = 768,
        face_max_size: int = 1024,
        hand_guide_size: int = 512,
        hand_max_size: int = 1024,
        upscale_factor: float = 2.0,
        checkpoint_name: str = DEFAULT_CHECKPOINT,
        vae_name: str | None = DEFAULT_VAE,
        filename_prefix: str | None = None,
        garment_region: str | None = None,
        garment_denoise: float = 0.18,
        garment_steps: int = 20,
        upscale_blend_strength: float = 0.0,
        upscaler_name: str = DEFAULT_UPSCALER,
        secondary_upscaler_name: str | None = None,
        face_detector_name: str = DEFAULT_FACE_DETECTOR,
    ) -> Dict[str, Any]:
        """Build Stage 2 finishing graph: Anime Segm FaceDetailer, SAM Hand Detailer, and Native 2x Upscale."""
        _seed(seed)
        _model_name("checkpoint_name", checkpoint_name)
        _model_name("upscaler_name", upscaler_name)
        _model_name("face_detector_name", face_detector_name)
        if vae_name is not None:
            _model_name("vae_name", vae_name)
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

        resolved_lora = lora_name or self.config.lora_name
        vae_ref: list[Any] = ["90", 0] if vae_name is not None else ["4", 2]
        if filename_prefix:
            prefix = filename_prefix.rstrip("/")
            refined_prefix = f"{prefix}/refined"
            finished_prefix = f"{prefix}/finished"
        else:
            refined_prefix = "emilia/default/02_pag_refined" if pag else "emilia/default/02_refined"
            finished_prefix = "emilia/default/03_pag_finished_2x" if pag else "emilia/default/03_finished_2x"
        native_scale = _upscaler_native_scale(upscaler_name)
        scale_by = round(float(upscale_factor) / native_scale, 4)

        graph: Dict[str, Any] = {
            "1": {
                "class_type": "LoadImage",
                "inputs": {"image": image_path},
                "_meta": {"title": "Selected 1152x1728 native artwork"},
            },
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": checkpoint_name},
                "_meta": {"title": "WAI Illustrious SDXL v17.0" if checkpoint_name == DEFAULT_CHECKPOINT else checkpoint_name},
            },
        }
        model_ref: list[Any] = ["4", 0]
        clip_ref: list[Any] = ["4", 1]
        if lora_strength != 0.0:
            graph["10"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["4", 0],
                    "clip": ["4", 1],
                    "lora_name": resolved_lora,
                    "strength_model": lora_strength,
                    "strength_clip": lora_strength,
                },
                "_meta": {"title": "Emilia Optional LoRA (Stage 2 Detailers)"},
            }
            model_ref = ["10", 0]
            clip_ref = ["10", 1]

        face_detailer_inputs: Dict[str, Any] = {
            "image": ["1", 0],
            "model": model_ref,
            "clip": clip_ref,
            "vae": list(vae_ref),
            "guide_size": face_guide_size,
            "guide_size_for": True,
            "max_size": face_max_size,
            "seed": (seed + 3) & 0xFFFFFFFFFFFFFFFF,
            "steps": face_steps,
            "cfg": 5.0,
            "sampler_name": "dpmpp_2m",
            "scheduler": "karras",
            "positive": ["17", 0],
            "negative": ["18", 0],
            "denoise": face_denoise,
            "feather": 12,
            "noise_mask": True,
            "noise_mask_feather": 0,
            "inpaint_model": False,
            "tiled_encode": False,
            "tiled_decode": False,
            "force_inpaint": True,
            "bbox_threshold": 0.45,
            "bbox_dilation": 12,
            "bbox_crop_factor": 1.6,
            "sam_detection_hint": "none",
            "sam_dilation": 0,
            "sam_threshold": 0.93,
            "sam_bbox_expansion": 0,
            "sam_mask_hint_threshold": 0.7,
            "sam_mask_hint_use_negative": "False",
            "drop_size": 48,
            "bbox_detector": ["20", 0],
            "wildcard": "",
            "cycle": 1,
        }
        if face_detector_name.replace("\\", "/").startswith("segm/"):
            face_detailer_inputs["segm_detector_opt"] = ["20", 1]

        graph.update(
            {
                "13": {
                    "class_type": "UpscaleModelLoader",
                    "inputs": {"model_name": upscaler_name},
                    "_meta": {"title": "Native 2x Upscaler / 2xNomosUni ESRGAN" if upscaler_name == DEFAULT_UPSCALER else upscaler_name},
                },
                "14": {
                    "class_type": "ImageUpscaleWithModel",
                    "inputs": {"upscale_model": ["13", 0], "image": ["28", 0]},
                    "_meta": {"title": "Upscale post-detail image"},
                },
                "16": {
                    "class_type": "SaveImage",
                    "inputs": {"images": ["14", 0], "filename_prefix": finished_prefix},
                    "_meta": {"title": "Save complete 2304x3456 artwork"},
                },
                "17": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": self.config.face_positive_prompt, "clip": clip_ref},
                    "_meta": {"title": "FaceDetailer positive"},
                },
                "18": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": self.config.face_negative_prompt, "clip": clip_ref},
                    "_meta": {"title": "FaceDetailer negative"},
                },
                "20": {
                    "class_type": "UltralyticsDetectorProvider",
                    "inputs": {"model_name": face_detector_name},
                    "_meta": {"title": "Anime Face Segm Detector (Anzhc YOLOv8n v2)" if face_detector_name == DEFAULT_FACE_DETECTOR else face_detector_name},
                },
                "21": {
                    "class_type": "FaceDetailer",
                    "inputs": face_detailer_inputs,
                    "_meta": {"title": "FaceDetailer (768/1024, crop 1.6, denoise 0.28)"},
                },
                "24": {
                    "class_type": "UltralyticsDetectorProvider",
                    "inputs": {"model_name": "bbox/hand_yolov8n.pt"},
                    "_meta": {"title": "Hand detector / YOLOv8n"},
                },
                "25": {
                    "class_type": "ImpactSimpleDetectorSEGS",
                    "inputs": {
                        "bbox_detector": ["24", 0],
                        "image": ["21", 0],
                        "bbox_threshold": 0.4,
                        "post_dilation": 12,
                        "bbox_dilation": 8,
                        "crop_factor": 2.0,
                        "drop_size": 5,
                        "sub_threshold": 0.3,
                        "sub_dilation": 4,
                        "sub_bbox_expansion": 8,
                        "sam_mask_hint_threshold": 0.7,
                        "sam_model_opt": ["30", 0],
                    },
                    "_meta": {"title": "Detect visible hands with SAM mask refinement"},
                },
                "26": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": self.config.hand_positive_prompt, "clip": clip_ref},
                    "_meta": {"title": "HandDetailer positive"},
                },
                "27": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": self.config.hand_negative_prompt, "clip": clip_ref},
                    "_meta": {"title": "HandDetailer negative"},
                },
                "28": {
                    "class_type": "DetailerForEach",
                    "inputs": {
                        "image": ["21", 0],
                        "segs": ["25", 0],
                        "model": model_ref,
                        "clip": clip_ref,
                        "vae": list(vae_ref),
                        "guide_size": hand_guide_size,
                        "guide_size_for": True,
                        "max_size": hand_max_size,
                        "seed": (seed + 4) & 0xFFFFFFFFFFFFFFFF,
                        "steps": hand_steps,
                        "cfg": 5.0,
                        "sampler_name": "dpmpp_2m",
                        "scheduler": "karras",
                        "positive": ["26", 0],
                        "negative": ["27", 0],
                        "denoise": hand_denoise,
                        "feather": 12,
                        "noise_mask": True,
                        "noise_mask_feather": 8,
                        "inpaint_model": False,
                        "tiled_encode": False,
                        "tiled_decode": False,
                        "force_inpaint": True,
                        "wildcard": "",
                        "cycle": 1,
                    },
                    "_meta": {"title": "HandDetailer (SAM + DifferentialDiffusion soft mask, denoise 0.40)"},
                },
                "29": {
                    "class_type": "SaveImage",
                    "inputs": {"images": ["28", 0], "filename_prefix": refined_prefix},
                    "_meta": {"title": "Save face and hand refined 1152x1728"},
                },
                "30": {
                    "class_type": "SAMLoader",
                    "inputs": {"model_name": "sam_vit_b_01ec64.pth", "device_mode": "AUTO"},
                    "_meta": {"title": "SAM ViT-B hand-mask refinement"},
                },
            }
        )
        if vae_name is not None:
            graph["90"] = {
                "class_type": "VAELoader",
                "inputs": {"vae_name": vae_name},
                "_meta": {"title": f"External VAE ({vae_name})"},
            }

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
                    "text": self.config.brooch_positive_prompt if garment_region == "brooch_and_collar" else f"{self.config.outfit_canonical}, preserve original garment layout, preserve fabric colors and folds, delicate clean anime lineart",
                    "clip": deepcopy(graph["26"]["inputs"]["clip"]),
                },
            }
            graph["72"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": self.config.brooch_negative_prompt if garment_region == "brooch_and_collar" else self.config.negative_prompt,
                    "clip": deepcopy(graph["27"]["inputs"]["clip"]),
                },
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

        upscaled_image: list[Any] = ["14", 0]
        if upscaler_name != DEFAULT_UPSCALER:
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
            upscaled_image = ["15", 0]
        elif not math.isclose(scale_by, 1.0, abs_tol=1e-4):
            graph["15"] = {
                "class_type": "ImageScaleBy",
                "inputs": {"image": ["14", 0], "upscale_method": "lanczos", "scale_by": scale_by},
                "_meta": {"title": f"Resize native 2x output to {upscale_factor:g}x"},
            }
            upscaled_image = ["15", 0]
        graph["16"]["inputs"]["images"] = upscaled_image

        if upscale_blend_strength > 0:
            graph["80"] = {"class_type": "GetImageSize", "inputs": {"image": upscaled_image}}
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
                    "image1": upscaled_image, "image2": ["81", 0],
                    "blend_factor": upscale_blend_strength, "blend_mode": "normal",
                },
                "_meta": {"title": "Experimental dimension-matched upscaler blend"},
            }
            graph["16"]["inputs"]["images"] = ["82", 0]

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
            "emilia_native.api.json": lambda: self.build_native(seed=20261027, pag=False),
            "emilia_finish.api.json": lambda: self.build_finish(
                image_path="emilia_selected_native.png", seed=20261027, pag=False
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
        """Classify the JSON files in workflows/api (and archive/) plus workflows/reports."""
        canonical = set(self._canonical_builds())
        results: Dict[str, list[str]] = {
            "canonical_workflows": [],
            "historical_workflows": [],
            "experiment_reports": [],
        }
        search_dirs = [self.config.workflows_dir]
        archive_dir = self.config.workflows_dir / "archive"
        if archive_dir.is_dir():
            search_dirs.append(archive_dir)
        reports_dir = self.config.root_dir / "workflows" / "reports"
        if reports_dir.is_dir() and reports_dir not in search_dirs:
            search_dirs.append(reports_dir)
        seen: set[str] = set()
        for d in search_dirs:
            if d is None or not d.is_dir():
                continue
            for p in sorted(d.glob("*.json")):
                rel_key = f"archive/{p.name}" if d == archive_dir else p.name
                if rel_key in seen:
                    continue
                seen.add(rel_key)
                if d == self.config.workflows_dir and p.name in canonical:
                    results["canonical_workflows"].append(p.name)
                elif p.name.endswith(".api.json"):
                    results["historical_workflows"].append(rel_key)
                elif any(sub in p.name for sub in ["report", "test", "experiment", "evaluation", "run"]):
                    results["experiment_reports"].append(p.name)
                else:
                    results["historical_workflows"].append(rel_key)
        return results
