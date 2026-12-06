
"""Tests for ``openimagegen.config.apply_hf_env``.

``apply_hf_env`` must redirect *every* Hugging Face cache variable at the
configured model directory so downloads never land on the OS drive. New-style
and legacy variable names are both asserted, since older ``huggingface_hub`` /
``diffusers`` releases only read the legacy ones.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from openimagegen.config import apply_hf_env

CACHE_VARS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "HF_XET_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "DIFFUSERS_CACHE",
)


@pytest.fixture(autouse=True)
def _restore_env():
    """Snapshot and restore HF_* env vars so tests never leak state."""
    saved = {name: os.environ.get(name) for name in CACHE_VARS}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_sets_every_cache_variable(tmp_path):
    target = tmp_path / "models"
    apply_hf_env(target)
    resolved = str(target.resolve())
    for name in CACHE_VARS:
        assert name in os.environ, f"{name} was not set"
    assert os.environ["HF_HOME"] == resolved
    assert os.environ["HF_HUB_CACHE"] == resolved
    assert os.environ["TRANSFORMERS_CACHE"] == resolved
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == resolved
    assert os.environ["DIFFUSERS_CACHE"] == resolved
    # Xet's cache lives in a dedicated subdirectory under the model dir.
    assert os.environ["HF_XET_CACHE"] == str(target.resolve() / ".xet")


def test_creates_target_directory(tmp_path):
    target = tmp_path / "nested" / "models"
    apply_hf_env(target)
    assert target.is_dir()


def test_is_idempotent(tmp_path):
    target = tmp_path / "models"
    apply_hf_env(target)
    first = dict(os.environ)
    apply_hf_env(target)
    for name in CACHE_VARS:
        assert os.environ[name] == first[name]


def test_invalid_path_does_not_raise():
    # A path that cannot be created (a file used as a directory component) must
    # not crash startup; huggingface_hub simply falls back to its default.
    apply_hf_env("\0invalid-path")
