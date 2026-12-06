
"""
@file        downloads.py
@author      ParisNeo
@description Model downloading utilities for OpenImageGen.
             Provides a standalone utility to pre-fetch and cache diffusion model checkpoints
             without instantiating the full generation pipeline in memory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .models import get_registry

logger = logging.getLogger("OpenImageGen.downloads")


def _friendly_download_error(model_name: str, error: Exception) -> str:
    """Translate low-level hub/library errors into an actionable user message.

    Hugging Face gated repositories raise a ``GatedRepoError`` (HTTP 401) that
    otherwise surfaces as a wall of traceback text. Users cannot act on that,
    so we detect the common failure classes here and return a short, specific
    remedy that names the model and the exact fix.
    """
    message = str(error)
    lowered = message.lower()

    is_gated = (
        "gatedrepo" in type(error).__name__.lower()
        or "gated" in lowered
        or "401" in lowered
        or "unauthorized" in lowered
        or "access to model" in lowered
        or "must be authenticated" in lowered
    )
    if is_gated:
        return (
            f"'{model_name}' is a gated Hugging Face repository. "
            "To download it: (1) create a free account at huggingface.co, "
            f"(2) accept the model license at huggingface.co/{model_name}, "
            "(3) create a read token under Settings > Access Tokens, then "
            "(4) set it via 'huggingface-cli login' or the HF_TOKEN environment "
            "variable and retry the download."
        )

    if "huggingface_hub" in type(error).__module__.lower() or "connection" in lowered or "timeout" in lowered:
        return (
            f"Network error while downloading '{model_name}': {message}. "
            "Check your internet connection and retry."
        )

    return f"Failed to download '{model_name}': {message}"


def download_model(
    model_name: str,
    model_type: str,
    cache_dir: str,
    config_overrides: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
    on_error: Optional[Callable[[str], None]] = None,
) -> bool:
    """Download a model checkpoint into the specified cache directory.

    Uses the registered adapter to determine the correct diffusers classes
    and fetches only the checkpoint files without loading them into memory.

    On failure the actionable error string is stored on the adapter's
    ``last_download_error`` and, if provided, reported to ``on_error`` so the
    caller (e.g. a download job) can surface it to the UI instead of a generic
    "download failed" message.

    Args:
        model_name: The HuggingFace repository ID (e.g., 'runwayml/stable-diffusion-v1-5').
        model_type: The adapter type name (e.g., 'stable_diffusion').
        cache_dir: Local filesystem path to store the model weights.
        config_overrides: Optional dictionary of adapter-level configuration overrides.
        progress_callback: Optional callback receiving download percentage.
        on_error: Optional callback receiving an actionable error message on failure.

    Returns:
        True if the download succeeded, False otherwise.
    """
    registry = get_registry()
    adapter_cls = registry.try_get(model_type)

    if adapter_cls is None:
        logger.error(f"No adapter registered for type {model_type!r}. Cannot download.")
        return False

    overrides = config_overrides or {}
    adapter = adapter_cls(**overrides)

    if Path(model_name).expanduser().is_file():
        logger.info(f"Local model file is ready: {model_name}")
        return True

    logger.info(f"Starting download for {model_name} (type: {model_type}) into {cache_dir}...")

    try:
        adapter.download_weights(
            model_name=model_name,
            cache_dir=cache_dir,
            progress_callback=progress_callback,
        )
        logger.info(f"Successfully downloaded {model_name}.")
        return True
    except Exception as e:
        friendly = _friendly_download_error(model_name, e)
        adapter.last_download_error = friendly
        if on_error is not None:
            on_error(friendly)
        logger.error(f"Failed to download {model_name}: {friendly}")
        return False
