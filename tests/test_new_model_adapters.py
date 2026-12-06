
"""Focused tests for the additional Diffusers model adapters."""

from unittest.mock import MagicMock

from openimagegen.models import get_registry
from openimagegen.models.pixart import PixArtSigmaAdapter
from openimagegen.models.sana import SanaAdapter
from openimagegen.models.stable_diffusion_3 import StableDiffusion3Adapter
from openimagegen.models.base import _estimate_resident_gb
from openimagegen.models.flux import _invoke_pipeline
from openimagegen.models.qwen_image import QwenImageEditAdapter, QwenImageLayeredAdapter


def test_service_metadata_is_not_forwarded_to_pipeline_constructors():
    for adapter in (
        StableDiffusion3Adapter(repository="example/model", variant="fp16"),
        PixArtSigmaAdapter(repository="example/model", weight_name=None),
        SanaAdapter(repository="example/model", variant="bf16"),
    ):
        assert adapter._load_kwargs() == {}


def test_additional_adapters_are_registered():
    registered = set(get_registry().list_types())
    assert {"stable_diffusion_3", "pixart_sigma", "sana"} <= registered


def test_sd35_recommended_defaults():
    adapter = StableDiffusion3Adapter()
    assert adapter.get_default_params() == {
        "guidance_scale": 4.5,
        "num_inference_steps": 28,
        "num_images_per_prompt": 1,
    }


def test_pixart_forwards_generation_parameters():
    pipeline = MagicMock()
    pipeline.return_value.images = ["image"]
    adapter = PixArtSigmaAdapter()

    result = adapter.generate(
        pipeline=pipeline,
        prompt="a mountain observatory",
        negative_prompt="blurred",
        width=1024,
        height=1024,
        generator="generator",
        callback="callback",
    )

    assert result == ["image"]
    kwargs = pipeline.call_args.kwargs
    assert kwargs["guidance_scale"] == 4.5
    assert kwargs["num_inference_steps"] == 20
    assert kwargs["negative_prompt"] == "blurred"
    assert kwargs["callback"] == "callback"


def test_sana_forwards_generation_parameters():
    pipeline = MagicMock()
    pipeline.return_value.images = ["image"]
    adapter = SanaAdapter()

    result = adapter.generate(pipeline=pipeline, prompt="a paper lantern")

    assert result == ["image"]
    kwargs = pipeline.call_args.kwargs
    assert kwargs["guidance_scale"] == 4.5
    assert kwargs["num_inference_steps"] == 20
    assert "negative_prompt" not in kwargs
    assert "height" not in kwargs
    assert "width" not in kwargs


class _ModernFluxPipeline:
    """Mimics current diffusers: no legacy ``callback``, only ``callback_on_step_end``."""

    def __init__(self) -> None:
        self.images = ["image"]
        self.callback_seen = False

    def __call__(
        self,
        prompt,
        num_inference_steps=4,
        guidance_scale=0.0,
        num_images_per_prompt=1,
        generator=None,
        height=None,
        width=None,
        callback_on_step_end=None,
    ):
        if callback_on_step_end is not None:
            self.callback_seen = True
            callback_on_step_end(self, 0, 0, {"latents": None})
        return self


def test_flux_translates_legacy_callback_and_drops_unexpected_kwargs():
    """Modern FluxPipeline rejects ``callback``; the helper must bridge it."""
    steps_seen: list[int] = []
    pipeline = _ModernFluxPipeline()

    result = _invoke_pipeline(
        pipeline,
        {
            "prompt": "a lighthouse",
            "num_inference_steps": 4,
            "callback": lambda step, ts, latents: steps_seen.append(step),
            "callback_steps": 1,
        },
        callback=lambda step, ts, latents: steps_seen.append(step),
    )

    assert result == ["image"]
    assert pipeline.callback_seen is True
    assert steps_seen == [0]


def test_vram_estimate_distinguishes_fitting_and_oversized_families():
    """12 GB card: SD/SDXL fit fully; FLUX and SD3 must offload."""
    headroom = 2.0
    assert _estimate_resident_gb("stable_diffusion", {}) + headroom <= 12
    assert _estimate_resident_gb("stable_diffusion_xl", {}) + headroom <= 12
    assert _estimate_resident_gb("flux", {}) + headroom > 12
    assert _estimate_resident_gb("stable_diffusion_3", {}) + headroom > 12


def test_vram_estimate_accounts_for_gguf_quantization():
    q4 = _estimate_resident_gb("flux_gguf", {"gguf_filename": "x-Q4_K_S.gguf"})
    q8 = _estimate_resident_gb("flux_gguf", {"gguf_filename": "x-Q8_0.gguf"})
    assert q4 < q8
