
"""
@file        test_security_hardening.py
@author      ParisNeo
@description Regression tests locking in two security fixes:
             - CWE-22 path traversal through upload/mask identifiers.
             - CWE-918 SSRF via cloud-metadata URL bypasses.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from openimagegen.service import ImageGenService


def _make_service(tmp: Path) -> ImageGenService:
    config = {
        "models": {},
        "settings": {
            "default_model": None,
            "use_gpu": False,
            "force_gpu": False,
            "output_folder": str(tmp / "outputs"),
            "model_cache_dir": str(tmp / "models"),
            "asset_dir": str(tmp / "assets"),
            "file_retention_time": 3600,
            "cleanup_interval_seconds": 900,
        },
        "generation": {},
        "execution": {"max_workers": 1},
    }
    return ImageGenService(config=config)


@pytest.fixture
def service(tmp_path: Path):
    svc = _make_service(tmp_path)
    try:
        yield svc
    finally:
        svc.shutdown()


class TestUploadPathTraversal:
    def test_relative_traversal_is_blocked(self, service: ImageGenService):
        victim = service.output_folder / "secret_victim.png"
        victim.write_bytes(b"\x89PNG\r\n\x1a\nSECRET")
        traversal_id = os.path.relpath(victim, service.uploads_folder)[:-4]

        assert service.get_upload_path(traversal_id) is None

    def test_mask_relative_traversal_is_blocked(self, service: ImageGenService):
        victim = service.output_folder / "mask_secret_victim.png"
        victim.write_bytes(b"\x89PNG\r\n\x1a\nSECRET")
        traversal_id = os.path.relpath(victim, service.uploads_folder)
        traversal_id = traversal_id[len("mask_"):-4]

        assert service.get_mask_path(traversal_id) is None

    def test_absolute_path_is_blocked(self, service: ImageGenService):
        victim = service.output_folder / "secret_victim.png"
        victim.write_bytes(b"\x89PNG\r\n\x1a\nSECRET")

        assert service.get_upload_path(str(victim)) is None

    def test_dotdot_segments_are_blocked(self, service: ImageGenService):
        for bad_id in ("../../etc/passwd", "..\\..\\windows\\win", "a/b", "a\\b"):
            assert service.get_upload_path(bad_id) is None

    def test_valid_uuid_still_resolves(self, service: ImageGenService):
        image_id = "123e4567-e89b-12d3-a456-426614174000"
        (service.uploads_folder / f"{image_id}.png").write_bytes(b"\x89PNG\r\n\x1a\nOK")

        resolved = service.get_upload_path(image_id)
        assert resolved is not None
        assert resolved.name == f"{image_id}.png"

    def test_save_upload_rejects_unsafe_id(self, service: ImageGenService):
        from PIL import Image as PILImage

        image = PILImage.new("RGB", (4, 4))
        with pytest.raises(ValueError):
            service.save_upload(image, "../evil")


class TestPackNameTraversal:
    def test_dot_names_are_rejected(self):
        import pytest as _pytest
        from openimagegen.app import _validate_pack_name

        for bad in ("..", ".", "...", "…"):
            with _pytest.raises(Exception):
                _validate_pack_name(bad)

    def test_normal_name_allowed(self):
        from openimagegen.app import _validate_pack_name

        assert _validate_pack_name("my_pack-1.0") == "my_pack-1.0"


class TestUploadPixelCap:
    def test_oversized_dimensions_rejected(self):
        import io

        import pytest as _pytest
        from PIL import Image as PILImage

        from openimagegen.app import MAX_UPLOAD_PIXELS, _safe_open_image

        buf = io.BytesIO()
        PILImage.new("L", (4100, 4100), 0).save(buf, "PNG")
        assert 4100 * 4100 > MAX_UPLOAD_PIXELS
        with _pytest.raises(Exception):
            _safe_open_image(buf.getvalue())

    def test_normal_image_accepted(self):
        import io

        from PIL import Image as PILImage

        from openimagegen.app import _safe_open_image

        buf = io.BytesIO()
        PILImage.new("L", (64, 64), 0).save(buf, "PNG")
        assert _safe_open_image(buf.getvalue()).size == (64, 64)


class TestLlmEnvVarAllowlist:
    def test_default_allowed_var_resolves(self, monkeypatch):
        from openimagegen.nodes.openai_compatible import _resolve_api_key

        monkeypatch.setenv("OPENAI_API_KEY", "sk-ok")
        assert _resolve_api_key(
            {"auth_mode": "environment", "env_var": "OPENAI_API_KEY"}
        ) == "sk-ok"

    def test_arbitrary_secret_env_is_rejected(self, monkeypatch):
        import pytest as _pytest

        from openimagegen.nodes.openai_compatible import _resolve_api_key

        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "AKIA-SECRET")
        # Must reject BEFORE reading the value so it can never be exfiltrated.
        with _pytest.raises(ValueError):
            _resolve_api_key(
                {"auth_mode": "environment", "env_var": "AWS_SECRET_ACCESS_KEY"}
            )

    def test_operator_can_extend_allowlist(self, monkeypatch):
        from openimagegen.nodes.openai_compatible import _resolve_api_key

        monkeypatch.setenv("OPENIMAGE_ALLOWED_LLM_ENV_VARS", "MY_LLM_KEY")
        monkeypatch.setenv("MY_LLM_KEY", "custom")
        assert _resolve_api_key(
            {"auth_mode": "environment", "env_var": "MY_LLM_KEY"}
        ) == "custom"


class TestSubworkflowRecursionGuard:
    def test_recursive_subworkflow_is_bounded(self):
        import pytest as _pytest

        from openimagegen.nodes.base import (
            BaseWorkflowNode,
            NodeExecutionContext,
            NodeSpec,
        )
        from openimagegen.nodes.registry import get_node_registry
        from openimagegen.nodes.subworkflow import SubWorkflowNode, _MAX_NESTING_DEPTH

        registry = get_node_registry()
        node_type = "subworkflow_self_ref"

        # A sub-workflow whose inner graph references its OWN node type recurses
        # forever without the depth guard.
        definition = {
            "definition": {
                "nodes": [{"id": "n1", "type": node_type, "params": {}, "inputs": {}}]
            },
            "inputs": [],
            "outputs": [],
        }
        spec = NodeSpec(type=node_type, title="self", category="Sub-workflows",
                        inputs=[], outputs=[])
        node = SubWorkflowNode(spec, definition, origin="test")
        registry.register_instance(node, origin="test")
        try:
            context = NodeExecutionContext(
                report=lambda *a: None, is_cancelled=lambda: False
            )
            with _pytest.raises(ValueError):
                node.execute({}, {}, context)
        finally:
            registry.unregister_by_origin("test")

        assert _MAX_NESTING_DEPTH >= 1


class TestSsrfMetadataBlocking:
    @pytest.mark.parametrize(
        "url",
        [
            "http://169.254.169.254/latest/meta-data/",
            "http://169.254.169.254.nip.io/v1",
            "http://[::ffff:169.254.169.254]/v1",
            "http://[fd00:ec2::254]/v1",
            "http://metadata.google.internal/v1",
            "http://metadata/v1",
        ],
    )
    def test_metadata_endpoints_blocked(self, url: str):
        from openimagegen.nodes.openai_compatible import _validated_base_url

        with pytest.raises(ValueError):
            _validated_base_url(url)

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:11434/v1",
            "http://localhost:1234/v1",
            "https://api.openai.com/v1",
        ],
    )
    def test_local_and_public_endpoints_allowed(self, url: str):
        from openimagegen.nodes.openai_compatible import _validated_base_url

        value, parsed = _validated_base_url(url)
        assert value == url
        assert parsed.hostname
