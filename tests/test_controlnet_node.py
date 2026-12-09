
"""Tests for the ControlNet node preset/model resolution and workflow wiring."""

import pytest

from openimagegen.nodes import NodeExecutionContext, get_node_registry
from openimagegen.workflow import WorkflowDefinition, compile_workflow


def _node():
    return get_node_registry().get("controlnet")


def _run(params, image="upload-123"):
    return _node().execute(params, {"params": {}, "image": image}, NodeExecutionContext())


def test_controlnet_exposes_control_type_presets():
    spec = _node().spec
    field = next(f for f in spec.fields if f.key == "control_type")
    values = {opt["value"] for opt in field.options}
    assert {"canny", "depth", "pose", "scribble", "tile", "union"} <= values


def test_controlnet_resolves_preset_model_when_no_override():
    out = _run({"control_type": "depth"})
    assert out["params"]["controlnet_model"] == "xinsir/controlnet-depth-sdxl-1.0"
    assert out["params"]["controlnet_image_id"] == "upload-123"


def test_controlnet_custom_model_overrides_preset():
    out = _run({"control_type": "canny", "controlnet_model": "org/own-controlnet"})
    assert out["params"]["controlnet_model"] == "org/own-controlnet"


def test_controlnet_rejects_invalid_guidance_window():
    with pytest.raises(ValueError):
        _run({"control_type": "canny", "guidance_start": 0.8, "guidance_end": 0.4})


def _controlnet_graph(with_preview=False):
    """Sampler -> ControlNet -> Output (+ optional Preview Image) graph."""
    nodes = [
        {"id": "loader", "type": "image_loader", "inputs": {}, "params": {"image_id": "upload-ctl"}},
        {"id": "prompt", "type": "text_prompt", "inputs": {}, "params": {"text": "a red fox"}},
        {"id": "sampler", "type": "sampler", "inputs": {"prompt": "prompt.text"}, "params": {}},
        {
            "id": "ctrl",
            "type": "controlnet",
            "inputs": {"params": "sampler.params", "image": "loader.image"},
            "params": {"control_type": "depth", "conditioning_scale": 0.8},
        },
        {"id": "output", "type": "output", "inputs": {"params": "ctrl.params"}, "params": {}},
    ]
    if with_preview:
        nodes.append(
            {"id": "preview", "type": "image_preview", "inputs": {"image": "output.image"}, "params": {}}
        )
    return WorkflowDefinition.model_validate({"nodes": nodes})


def test_controlnet_params_survive_compile_to_output():
    job_type, compiled = compile_workflow(_controlnet_graph())
    assert job_type == "text2img"
    assert compiled["controlnet_image_id"] == "upload-ctl"
    assert compiled["controlnet_model"] == "xinsir/controlnet-depth-sdxl-1.0"
    assert compiled["controlnet_conditioning_scale"] == 0.8


def test_controlnet_preview_chain_keeps_augmentation():
    """A Preview terminal must resolve the Sampler chain through Output, keeping ControlNet params."""
    job_type, compiled = compile_workflow(_controlnet_graph(with_preview=True))
    assert job_type == "text2img"
    assert str(compiled.get("prompt", "")).strip() == "a red fox"
    assert compiled["controlnet_image_id"] == "upload-ctl"
