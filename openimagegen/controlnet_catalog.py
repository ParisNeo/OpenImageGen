
"""
@file        controlnet_catalog.py
@author      ParisNeo
@description Curated, directly downloadable ControlNet presets for the
             Stable Diffusion 1.5 and Stable Diffusion XL families.

ControlNet models are *conditioning* add-ons, not standalone pipelines: they
must be paired with a compatible base checkpoint (an SD1.5 ControlNet only
works with an ``stable_diffusion`` model and an SDXL ControlNet only with a
``stable_diffusion_xl`` model). Each entry here records the compatible
``family`` so the UI and the generation code can reject mismatched pairs
before a heavy load is attempted.
"""

from __future__ import annotations

from typing import Any, Dict, List

# A preset maps a stable short id to the Hugging Face repo that ships the
# ControlNet weights in diffusers format (``ControlNetModel.from_pretrained``).
CONTROLNET_PRESETS: Dict[str, Dict[str, Any]] = {
    # --- Stable Diffusion 1.5 family (lllyasviel ControlNet v1.1) ---
    "sd15-canny": {
        "id": "sd15-canny",
        "key": "controlnet_sd15_canny",
        "title": "SD1.5 ControlNet \u2014 Canny edges",
        "family": "stable_diffusion",
        "control_type": "canny",
        "repository": "lllyasviel/control_v11p_sd15_canny",
        "size_note": "~1.4 GB fp16",
        "recommended": True,
        "description": "Preserve hard edge structure (line art, architecture, logos).",
    },
    "sd15-depth": {
        "id": "sd15-depth",
        "key": "controlnet_sd15_depth",
        "title": "SD1.5 ControlNet \u2014 Depth",
        "family": "stable_diffusion",
        "control_type": "depth",
        "repository": "lllyasviel/control_v11f1p_sd15_depth",
        "size_note": "~1.4 GB fp16",
        "recommended": False,
        "description": "Condition on a depth map to keep scene depth and rough volume.",
    },
    "sd15-openpose": {
        "id": "sd15-openpose",
        "key": "controlnet_sd15_openpose",
        "title": "SD1.5 ControlNet \u2014 OpenPose",
        "family": "stable_diffusion",
        "control_type": "pose",
        "repository": "lllyasviel/control_v11p_sd15_openpose",
        "size_note": "~1.4 GB fp16",
        "recommended": False,
        "description": "Drive human/animal skeleton poses from an OpenPose image.",
    },
    "sd15-scribble": {
        "id": "sd15-scribble",
        "key": "controlnet_sd15_scribble",
        "title": "SD1.5 ControlNet \u2014 Scribble",
        "family": "stable_diffusion",
        "control_type": "scribble",
        "repository": "lllyasviel/control_v11p_sd15_scribble",
        "size_note": "~1.4 GB fp16",
        "recommended": False,
        "description": "Turn a rough sketch into a fully rendered image.",
    },
    "sd15-lineart": {
        "id": "sd15-lineart",
        "key": "controlnet_sd15_lineart",
        "title": "SD1.5 ControlNet \u2014 Lineart",
        "family": "stable_diffusion",
        "control_type": "lineart",
        "repository": "lllyasviel/control_v11p_sd15_lineart",
        "size_note": "~1.4 GB fp16",
        "recommended": False,
        "description": "Follow clean line drawings and manga/comic line art.",
    },
    "sd15-tile": {
        "id": "sd15-tile",
        "key": "controlnet_sd15_tile",
        "title": "SD1.5 ControlNet \u2014 Tile",
        "family": "stable_diffusion",
        "control_type": "tile",
        "repository": "lllyasviel/control_v11f1e_sd15_tile",
        "size_note": "~1.4 GB fp16",
        "recommended": False,
        "description": "Detail-preserving upscale / tiling conditioner.",
    },
    # --- Stable Diffusion XL family (xinsir SDXL ControlNets) ---
    "sdxl-canny": {
        "id": "sdxl-canny",
        "key": "controlnet_sdxl_canny",
        "title": "SDXL ControlNet \u2014 Canny edges",
        "family": "stable_diffusion_xl",
        "control_type": "canny",
        "repository": "xinsir/controlnet-canny-sdxl-1.0",
        "size_note": "~2.5 GB fp16",
        "recommended": True,
        "description": "Preserve hard edge structure at SDXL resolution.",
    },
    "sdxl-depth": {
        "id": "sdxl-depth",
        "key": "controlnet_sdxl_depth",
        "title": "SDXL ControlNet \u2014 Depth",
        "family": "stable_diffusion_xl",
        "control_type": "depth",
        "repository": "xinsir/controlnet-depth-sdxl-1.0",
        "size_note": "~2.5 GB fp16",
        "recommended": False,
        "description": "Condition on a depth map to keep scene depth and volume.",
    },
    "sdxl-openpose": {
        "id": "sdxl-openpose",
        "key": "controlnet_sdxl_openpose",
        "title": "SDXL ControlNet \u2014 OpenPose",
        "family": "stable_diffusion_xl",
        "control_type": "pose",
        "repository": "xinsir/controlnet-openpose-sdxl-1.0",
        "size_note": "~2.5 GB fp16",
        "recommended": False,
        "description": "Drive human skeleton poses from an OpenPose image.",
    },
    "sdxl-scribble": {
        "id": "sdxl-scribble",
        "key": "controlnet_sdxl_scribble",
        "title": "SDXL ControlNet \u2014 Scribble",
        "family": "stable_diffusion_xl",
        "control_type": "scribble",
        "repository": "xinsir/controlnet-scribble-sdxl-1.0",
        "size_note": "~2.5 GB fp16",
        "recommended": False,
        "description": "Turn a rough sketch into a fully rendered SDXL image.",
    },
    "sdxl-tile": {
        "id": "sdxl-tile",
        "key": "controlnet_sdxl_tile",
        "title": "SDXL ControlNet \u2014 Tile",
        "family": "stable_diffusion_xl",
        "control_type": "tile",
        "repository": "xinsir/controlnet-tile-sdxl-1.0",
        "size_note": "~2.5 GB fp16",
        "recommended": False,
        "description": "Detail-preserving upscale / tiling conditioner.",
    },
    "sdxl-union": {
        "id": "sdxl-union",
        "key": "controlnet_sdxl_union",
        "title": "SDXL ControlNet \u2014 Union (multi-type)",
        "family": "stable_diffusion_xl",
        "control_type": "union",
        "repository": "xinsir/controlnet-union-sdxl-1.0",
        "size_note": "~2.5 GB fp16",
        "recommended": False,
        "description": "One checkpoint for canny/depth/pose/scribble in a single load.",
    },
}


def build_controlnet_config(preset_id: str) -> Dict[str, Any]:
    """Translate a catalog preset into the persisted install configuration."""
    preset = CONTROLNET_PRESETS[preset_id]
    return {
        "name": preset["repository"],
        "label": preset["title"],
        "family": preset["family"],
        "control_type": preset["control_type"],
        "catalog_preset": preset_id,
    }


def installable_controlnets() -> List[Dict[str, Any]]:
    """Return the catalog as a fresh list of preset dicts (safe to mutate)."""
    return [dict(preset) for preset in CONTROLNET_PRESETS.values()]
