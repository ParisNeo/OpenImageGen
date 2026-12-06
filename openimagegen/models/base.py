"""
@file        base.py
@author      ParisNeo
@description Base adapter class for pluggable diffusion models.
Defines the abstract interface for model loading, generation, and weight downloading.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, cast

import torch
from PIL import Image

logger = logging.getLogger("OpenImageGen.models.base")

# Approximate fp16 resident footprint per adapter family (GB), used to decide
# full-GPU residency vs CPU offload *before* loading. Underestimating causes the
# Windows CUDA sysmem-fallback OOM seen with FLUX on a 12 GB card, so these are
# deliberately conservative. Unknown types return None and default to offload.
_FP16_RESIDENT_GB = {
    "stable_diffusion": 4.0,
    "stable_diffusion_xl": 8.0,
    "stable_diffusion_3": 18.0,
    "flux": 24.0,
    "flux_gguf": 20.0,
    "pixart_sigma": 8.0,
    "sana": 6.0,
    "kandinsky": 8.0,
    "qwen_image": 56.0,
    "qwen_image_edit": 56.0,
    "qwen_image_layered": 56.0,
}

# Headroom reserved above the resident estimate for activations/VAE decode.
_VRAM_HEADROOM_GB = 2.0


def _estimate_resident_gb(type_name: str, overrides: Dict[str, Any]) -> Optional[float]:
    """Return a conservative fp16 VRAM estimate for a model family, or None."""
    base = _FP16_RESIDENT_GB.get(type_name)
    if base is None:
        return None
    if type_name == "flux_gguf":
        quant = str(
            overrides.get("gguf_filename") or overrides.get("quantization") or ""
        ).upper()
        for marker, transformer_gb in (
            ("Q2_K", 4.0), ("Q4_K_S", 6.8), ("Q4_0", 6.8),
            ("Q5", 8.5), ("Q6", 10.5), ("Q8_0", 12.7),
        ):
            if marker in quant:
                # Quantization covers the transformer only; encoders + VAE remain.
                return transformer_gb + 12.0
    return base


def create_progress_tqdm(callback):
    if callback is None:
        return None
    try:
        from tqdm import tqdm
    except ImportError:
        return None

    class _ReportingTqdm(tqdm):
        def update(self, n=1):
            super().update(n)
            if self.total:
                pct = min(100, int(100 * self.n / self.total))
                callback(pct)
    return _ReportingTqdm


class BaseModelAdapter(ABC):
    """Abstract base for diffusion-model adapters."""

    type_name: str = ""

    def __init__(self, **config_overrides: Any) -> None:
        self.config_overrides = config_overrides

    @abstractmethod
    def load_pipeline(self, model_name: str, cache_dir: str, dtype: Any, device: Any) -> Any:
        ...

    @abstractmethod
    def generate(
        self,
        pipeline: Any,
        prompt: str,
        negative_prompt: Optional[str] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        generator: Optional[Any] = None,
        callback: Optional[Any] = None,
        callback_steps: int = 1,
        **extra: Any,
    ) -> List[Image.Image]:
        ...

    def download_weights(self, model_name: str, cache_dir: str, progress_callback=None) -> None:
        """Pre-download model weights without loading the pipeline into memory.

        By default, this attempts to use `diffusers` internal snapshot download
        mechanisms. Adapters can override this to fetch specific sub-components.
        """
        from huggingface_hub import snapshot_download
        logger.info(f"[{self.type_name}] Fetching weights for {model_name} via huggingface_hub...")
        snapshot_download(
            repo_id=model_name,
            cache_dir=cache_dir,
            tqdm_class=cast(Any, create_progress_tqdm(progress_callback)),
        )  # type: ignore[call-overload,arg-type]

    def apply_optimizations(self, pipeline: Any, device: Any) -> Any:
        """Place the pipeline on ``device``, offloading to CPU only if it must.

        Moving the full pipeline to the GPU is dramatically faster than CPU
        offload, which shuttles layers over PCIe on every denoising step (the
        difference between seconds and minutes per image for large models).
        We therefore try full-GPU residency first and only fall back to
        ``enable_model_cpu_offload`` when the model genuinely does not fit.
        """
        if device.type != "cuda":
            pipeline.to(device)
            return pipeline

        # Offload decision is made by size, not by catching a late OOM: on
        # Windows, ``.to('cuda')`` silently spills into shared system memory and
        # only fails much later inside a sub-module (e.g. the T5 encoder). An
        # explicit estimate avoids that trap entirely.
        total_gb = torch.cuda.get_device_properties(device).total_memory / 1024**3
        estimate = _estimate_resident_gb(
            getattr(self, "type_name", ""), getattr(self, "config_overrides", {}) or {}
        )
        fits = estimate is not None and estimate + _VRAM_HEADROOM_GB <= total_gb

        if fits:
            try:
                pipeline.to(device)
                logger.info(
                    f"[{self.type_name}] Pipeline resident on {device} "
                    f"(full GPU; ~{estimate:.1f} GB of {total_gb:.1f} GB)."
                )
                return pipeline
            except (RuntimeError, torch.cuda.OutOfMemoryError) as error:
                logger.warning(f"[{self.type_name}] Full-GPU placement failed: {error}")
                torch.cuda.empty_cache()

        if hasattr(pipeline, "enable_model_cpu_offload"):
            reason = (
                "model does not fit VRAM" if estimate is not None else "unknown model size"
            )
            logger.info(
                f"[{self.type_name}] Using CPU offload ({reason}; slow — layers "
                "stream over PCIe each step). A quantized/GGUF or smaller variant "
                "will run fully on GPU."
            )
            try:
                pipeline.enable_model_cpu_offload()
                return pipeline
            except Exception as error:
                logger.warning(f"[{self.type_name}] CPU offload failed: {error}")

        pipeline.to(device)
        return pipeline

    def supports_param(self, param_name: str) -> bool:
        return param_name in {
            "prompt", "negative_prompt", "height", "width",
            "num_inference_steps", "guidance_scale",
            "num_images_per_prompt", "generator", "callback", "callback_steps",
        }

    def get_default_params(self) -> Dict[str, Any]:
        return {"guidance_scale": 7.5, "num_inference_steps": 50, "num_images_per_prompt": 1}

    def supports_negative_prompt(self) -> bool:
        """Return True if this adapter's pipeline natively supports negative prompts."""
        return True

    def supports_img2img(self) -> bool:
        """Return True if this adapter supports image-to-image generation."""
        return False

    def supports_inpainting(self) -> bool:
        """Return True if this adapter supports mask-guided inpainting."""
        return False

    def supports_lora(self) -> bool:
        """Whether the underlying diffusers pipeline implements LoRA hooks."""
        return True

    def supports_controlnet(self) -> bool:
        """Whether the adapter can drive a ControlNet conditioning pipeline."""
        return False

    def generate_inpainting(
        self,
        pipeline: Any,
        prompt: str,
        init_image: Image.Image,
        mask_image: Image.Image,
        negative_prompt: Optional[str] = None,
        strength: float = 0.85,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        generator: Optional[Any] = None,
        callback: Optional[Any] = None,
        callback_steps: int = 1,
        **extra: Any,
    ) -> List[Image.Image]:
        """Generate images with a mask. Override in subclasses that support inpainting."""
        raise NotImplementedError(f"{self.type_name} does not support inpainting.")

    def generate_img2img(
        self,
        pipeline: Any,
        prompt: str,
        init_image: Image.Image,
        negative_prompt: Optional[str] = None,
        strength: float = 0.75,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        generator: Optional[Any] = None,
        callback: Optional[Any] = None,
        callback_steps: int = 1,
        **extra: Any,
    ) -> List[Image.Image]:
        """Generate images from an init image. Override in subclasses that support img2img."""
        raise NotImplementedError(f"{self.type_name} does not support img2img generation.")

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} type={self.type_name!r}>"