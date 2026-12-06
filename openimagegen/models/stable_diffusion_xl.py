
"""
@file        stable_diffusion_xl.py
@author      ParisNeo
@description Stable Diffusion XL adapter with ControlNet support.
             Implements the adapter interface for Stable Diffusion XL (SDXL) pipelines.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from PIL import Image

from .base import BaseModelAdapter
from .registry import get_registry

logger = logging.getLogger("OpenImageGen.models.stable_diffusion_xl")


@get_registry().register
class StableDiffusionXLAdapter(BaseModelAdapter):
    """Adapter for Stable Diffusion XL pipelines, including ControlNet variants."""

    type_name = "stable_diffusion_xl"

    def __init__(self, **config_overrides: Any) -> None:
        super().__init__(**config_overrides)
        # ControlNet pipelines are cached per ControlNet model id. Construction
        # re-uses the base pipeline's components (shared tensors), so the only
        # extra memory is the ControlNet weights themselves.
        self._controlnet_pipelines: Dict[str, Any] = {}
        self._cache_dir: Optional[str] = None

    def load_pipeline(self, model_name: str, cache_dir: str, dtype: Any, device: Any) -> Any:
        from diffusers import StableDiffusionXLPipeline
        logger.info(f"Loading SDXL pipeline: {model_name}")
        self._cache_dir = cache_dir
        load_kwargs: dict = {"torch_dtype": dtype, "cache_dir": cache_dir}
        if "variant" in self.config_overrides:
            load_kwargs["variant"] = self.config_overrides["variant"]
        pipeline = StableDiffusionXLPipeline.from_pretrained(model_name, **load_kwargs)
        return self.apply_optimizations(pipeline, device)

    def download_weights(self, model_name: str, cache_dir: str, progress_callback=None) -> None:
        from huggingface_hub import snapshot_download
        from .base import create_progress_tqdm
        logger.info(f"[{self.type_name}] Pre-fetching weights for {model_name}...")
        allow_patterns = [
            "*.json",
            "*.txt",
            "tokenizer/**",
            "tokenizer_2/**",
            "text_encoder/**",
            "text_encoder_2/**",
            "unet/**",
            "vae/**",
            "scheduler/**",
            "feature_extractor/**",
        ]
        if "variant" in self.config_overrides:
            variant = self.config_overrides["variant"]
            allow_patterns.extend([
                f"*{variant}*.safetensors",
                f"*{variant}*.bin",
            ])
        snapshot_download(
            repo_id=model_name,
            cache_dir=cache_dir,
            allow_patterns=allow_patterns,
            tqdm_class=create_progress_tqdm(progress_callback),
        )

    def supports_controlnet(self) -> bool:
        return True

    def supports_img2img(self) -> bool:
        return True

    def _get_controlnet_pipeline(
        self,
        base_pipeline: Any,
        controlnet_model: str,
        *,
        img2img: bool,
    ) -> Any:
        """Build (or reuse) a ControlNet pipeline sharing the base pipeline's weights.

        Components are reused by reference rather than reloaded, keeping the
        memory cost to the ControlNet weights alone. If the base pipeline uses
        CPU offload, the simple device placement here may pull shared modules
        back to the GPU and could OOM; unload the base model or use less
        aggressive offload in that scenario.
        """
        key = f"{controlnet_model}|{'img2img' if img2img else 'txt2img'}"
        cached = self._controlnet_pipelines.get(key)
        if cached is not None:
            return cached

        from diffusers import ControlNetModel
        if img2img:
            from diffusers import StableDiffusionXLControlNetImg2ImgPipeline as PipelineCls
        else:
            from diffusers import StableDiffusionXLControlNetPipeline as PipelineCls

        logger.info(
            "Loading ControlNet '%s' for SDXL %s pipeline.",
            controlnet_model,
            "img2img" if img2img else "txt2img",
        )
        controlnet = ControlNetModel.from_pretrained(
            controlnet_model,
            torch_dtype=base_pipeline.dtype,
            cache_dir=self._cache_dir,
        )
        pipe = PipelineCls(**base_pipeline.components, controlnet=controlnet)
        try:
            pipe.to(base_pipeline.device)
        except Exception as error:
            logger.warning("Could not move ControlNet pipeline to device: %s", error)
        self._controlnet_pipelines[key] = pipe
        return pipe

    @staticmethod
    def _controlnet_call_kwargs(extra: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Return shared ControlNet kwargs, or None if ControlNet is not requested."""
        image = extra.get("controlnet_image")
        model = extra.get("controlnet_model")
        if image is None or not model:
            return None
        return {
            "controlnet_image": image,
            "controlnet_model": model,
            "controlnet_conditioning_scale": float(
                extra.get("controlnet_conditioning_scale", 1.0)
            ),
            "control_guidance_start": float(
                extra.get("controlnet_guidance_start", 0.0)
            ),
            "control_guidance_end": float(
                extra.get("controlnet_guidance_end", 1.0)
            ),
        }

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
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "num_images_per_prompt": num_images_per_prompt,
            "generator": generator,
            "callback": callback,
            "callback_steps": callback_steps,
        }
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        controlnet_kwargs = self._controlnet_call_kwargs(extra)
        if controlnet_kwargs is not None:
            control_image = controlnet_kwargs.pop("controlnet_image")
            controlnet_model = controlnet_kwargs.pop("controlnet_model")
            active_pipeline = self._get_controlnet_pipeline(
                pipeline, controlnet_model, img2img=False,
            )
            # The text-to-image ControlNet pipeline expects the control image
            # under the ``image`` keyword (not ``control_image``).
            return active_pipeline(image=control_image, **kwargs, **controlnet_kwargs).images

        return pipeline(**kwargs).images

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
        controlnet_kwargs = self._controlnet_call_kwargs(extra)
        if controlnet_kwargs is not None:
            control_image = controlnet_kwargs.pop("controlnet_image")
            controlnet_model = controlnet_kwargs.pop("controlnet_model")
            active_pipeline = self._get_controlnet_pipeline(
                pipeline, controlnet_model, img2img=True,
            )
            kwargs = {
                "prompt": prompt,
                "image": init_image,
                "control_image": control_image,
                "negative_prompt": negative_prompt,
                "strength": strength,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "num_images_per_prompt": num_images_per_prompt,
                "generator": generator,
                "callback": callback,
                "callback_steps": callback_steps,
            }
            kwargs = {k: v for k, v in kwargs.items() if v is not None}
            return active_pipeline(**kwargs, **controlnet_kwargs).images

        from diffusers import StableDiffusionXLImg2ImgPipeline
        img2img_pipe = StableDiffusionXLImg2ImgPipeline(**pipeline.components)
        kwargs = {
            "prompt": prompt,
            "image": init_image,
            "negative_prompt": negative_prompt,
            "strength": strength,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "num_images_per_prompt": num_images_per_prompt,
            "generator": generator,
            "callback": callback,
            "callback_steps": callback_steps,
        }
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return img2img_pipe(**kwargs).images

    def get_default_params(self) -> dict:
        return {"guidance_scale": 7.0, "num_inference_steps": 40, "num_images_per_prompt": 1}
