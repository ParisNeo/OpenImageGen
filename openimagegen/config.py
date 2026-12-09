"""
@file        config.py
@author      ParisNeo
@description Configuration loading for OpenImageGen.
             Handles TOML config discovery across OS-specific paths, environment variables,
             CLI overrides, and fallback to a generated default file.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import toml

logger = logging.getLogger("OpenImageGen.config")

DEFAULT_CONFIG: Dict[str, Any] = {
    # The "zoo": a curated set of well-known Hugging Face checkpoints spanning
    # every registered adapter type. Each entry maps a stable short key to a
    # ``name`` (HF repo id) and a ``type`` (adapter type_name). Override or add
    # entries in your own config.toml; anything here can be swapped or removed.
    "models": {
        # --- Stable Diffusion 1.5 family (512px, ~0.5-1B, runs on 4 GB+ GPUs) ---
        "stable_diffusion_1_5": {
            "name": "runwayml/stable-diffusion-v1-5",
            "type": "stable_diffusion",
        },
        "dreamshaper_8": {
            "name": "Lykon/dreamshaper-8",
            "type": "stable_diffusion",
        },
        "realistic_vision_v6": {
            "name": "SG161222/Realistic_Vision_V6.0_B1_noVAE",
            "type": "stable_diffusion",
        },
        # --- Stable Diffusion XL family (1024px, ~2.6B-3.5B, runs on 8 GB+) ---
        "stable_diffusion_xl": {
            "name": "stabilityai/stable-diffusion-xl-base-1.0",
            "type": "stable_diffusion_xl",
        },
        "sdxl_turbo": {
            "name": "stabilityai/sdxl-turbo",
            "type": "stable_diffusion_xl",
        },
        "dreamshaper_xl": {
            "name": "Lykon/dreamshaper-xl-1-0",
            "type": "stable_diffusion_xl",
        },
        # --- Stable Diffusion 3 (1024px, ~2B, runs on 12 GB+ GPUs) ---
        "stable_diffusion_3_medium": {
            "name": "stabilityai/stable-diffusion-3-medium-diffusers",
            "type": "stable_diffusion_3",
        },
        # --- FLUX (1024px, ~12B, needs 16 GB+ or offload / GGUF) ---
        "flux_schnell": {
            "name": "black-forest-labs/FLUX.1-schnell",
            "type": "flux",
        },
        "flux_dev": {
            "name": "black-forest-labs/FLUX.1-dev",
            "type": "flux",
        },
        # Ungated FLUX-Schnell distilled drop-in (Apache-2.0) for users who
        # cannot authenticate to the gated black-forest-labs repos.
        "shuttle_3_diffusion": {
            "name": "shuttleai/shuttle-3-diffusion",
            "type": "flux",
        },
        # --- PixArt-Sigma (1024px, ~0.6B, lightweight, transformer-based) ---
        "pixart_sigma_1024": {
            "name": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
            "type": "pixart_sigma",
        },
        # --- Sana (efficient 0.6B @ 512px and 1.6B @ 1024px) ---
        "sana_600m_512": {
            "name": "Efficient-Large-Model/Sana_600M_512px_diffusers",
            "type": "sana",
        },
        "sana_1600m_1024": {
            "name": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
            "type": "sana",
        },
        # --- Qwen-Image (text rendering, ~20B, heavy; offload recommended) ---
        "qwen_image": {
            "name": "Qwen/Qwen-Image",
            "type": "qwen_image",
        },
        # --- Kandinsky 3 (1024px, ~4B) ---
        "kandinsky_3": {
            "name": "kandinsky-community/kandinsky-3",
            "type": "kandinsky",
        },
    },
    "settings": {
        "default_model": "stable_diffusion_1_5",
        "force_gpu": False,
        "use_gpu": True,
        "dtype": "float16",
        "auto_download_models": True,
        "output_folder": "./outputs",
        "model_cache_dir": "./models",
        "asset_dir": "./model_assets",
        "max_asset_upload_gb": 32,
        "port": 8089,
        "host": "0.0.0.0",
        "file_retention_time": 3600,
        "cleanup_interval_seconds": 900,
    },
    "generation": {
        "guidance_scale": 7.5,
        "num_inference_steps": 50,
        "num_images_per_prompt": 1,
    },
    "auth": {
        # Two supported modes:
        #   * Single-user / local (default): auth disabled, the local caller is a
        #     silent admin. No API key or connection is required - ideal for a
        #     personal desktop install.
        #   * Multi-user: set enabled = true to enforce X-API-Key / Bearer tokens,
        #     per-user quotas and optional SSO. Then anonymous_is_admin is ignored.
        "enabled": False,
        "allow_anonymous": True,
        # When auth is disabled, treat the local caller as admin so a single-user
        # install "just works" with no setup. Set to false to make a disabled-auth
        # server anonymous-but-unprivileged (e.g. exposed without a token).
        "anonymous_is_admin": True,
        # How long human login sessions (Studio cookies) stay valid. Sessions
        # persist to config and survive restarts, so pick a "very long" TTL for
        # day-to-day comfort (default: 90 days).
        "session_ttl_days": 90,
        # Opaque, hashed session tokens -> {user_id, expires_at}. Managed by the
        # AuthManager; do not edit by hand. Persisted so browsers stay signed in.
        "sessions": {},
        # Self-service registration policy chosen by the admin:
        #   "disabled"  - admins create all accounts (invite only)
        #   "approval"  - users may request an account; admin approves each one
        #   "open"      - instant self-service signup (rate-limited per IP)
        "registration_mode": "disabled",
        # Queued (approval-mode) registrations awaiting admin action. Managed by
        # the AuthManager; do not edit by hand.
        "pending_registrations": {},
        # Optional single sign-on. Only meaningful when enabled = true.
        # Example provider block (OAuth2/OIDC): fill in to activate.
        "sso": {
            "enabled": False,
            "provider": "",          # e.g. "oidc", "google", "github"
            "issuer": "",            # OIDC issuer URL
            "client_id": "",
            "client_secret_env": "", # env var holding the secret (never store here)
            "scopes": ["openid", "email", "profile"],
            "admin_group": "",       # IdP group/claim mapped to is_admin
        },
        # Example:
        # "users": {
        #     "alice": {"api_key": "change-me", "is_admin": True, "quota_per_hour": 200, "max_concurrent_jobs": 2},
        #     "bob":   {"api_key": "bob-secret", "quota_per_hour": 50, "max_concurrent_jobs": 1},
        # },
        "users": {},
    },
    "execution": {
        "max_workers": 2,
        "max_concurrent_jobs_per_user": 1,
    },
    "plugins": {
        # Python plugins are trusted server code. Never point this at user uploads.
        "enabled": False,
        "paths": ["./nodes"],
    },
    "llm": {
        # Optional OpenAI-compatible LLM powering prompt enhancement.
        "enabled": False,
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "",
        "api_key_env": "OPENAI_API_KEY",
        "system_prompt": "",
        "timeout_seconds": 60,
        "verify_ssl": True,
        "temperature": 0.7,
        "max_tokens": 512,
    },
}


def get_config_search_paths() -> List[Path]:
    """Return candidate config file locations based on the host OS."""
    system = platform.system()
    search_paths: List[Path] = []
    cwd = Path.cwd()
    home = Path.home()

    if system == "Linux":
        search_paths.extend([
            Path("/etc/openimagegen/config.toml"),
            Path("/usr/local/etc/openimagegen/config.toml"),
            home / ".config/openimagegen/config.toml",
        ])
    elif system == "Windows":
        appdata = os.getenv("APPDATA")
        if appdata:
            search_paths.append(Path(appdata) / "OpenImageGen/config.toml")
    elif system == "Darwin":
        search_paths.extend([
            home / "Library/Application Support/OpenImageGen/config.toml",
            Path("/usr/local/etc/openimagegen/config.toml"),
        ])

    search_paths.append(cwd / "config.toml")
    return search_paths


def _resolve_config_path(explicit: Optional[str] = None) -> Optional[Path]:
    """Resolve the config path with priority: explicit > env var > OS paths."""
    if explicit:
        path = Path(explicit).resolve()
        if path.exists():
            logger.info(f"Loading config from explicit path: {path}")
            return path
        logger.error(f"Config file specified but not found: {path}")

    env_path = os.getenv("OPENIMAGEGEN_CONFIG_OVERRIDE") or os.getenv("OPENIMAGEGEN_CONFIG")
    if env_path:
        path = Path(env_path).resolve()
        if path.exists():
            logger.info(f"Loading config from environment variable: {path}")
            return path
        logger.warning(f"Config file from env var not found: {path}")

    for path in get_config_search_paths():
        if path.exists():
            logger.info(f"Loading config from standard location: {path}")
            return path

    return None


def _merge_configs(default: Dict[str, Any], loaded: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively deep-merge `loaded` config on top of `default`.

    Nested dictionaries are merged key-by-key rather than replaced wholesale,
    so partial overrides at any depth preserve sibling keys from the default.
    """
    merged: Dict[str, Any] = {}
    for key, value in default.items():
        merged[key] = value.copy() if isinstance(value, dict) else value
    for key, value in loaded.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge_configs(merged[key], value)
        else:
            merged[key] = value.copy() if isinstance(value, dict) else value
    return merged


def apply_hf_env(model_cache_dir: Any) -> None:
    """Redirect every Hugging Face cache into ``model_cache_dir``.

    Without this, ``huggingface_hub`` / ``transformers`` / ``xet`` write into
    ``~/.cache/huggingface`` (the OS drive) which is often the small disk we
    are trying to protect. Setting the ``HF_*`` environment variables before
    ``huggingface_hub`` is imported forces *all* HF caches into the configured
    model directory. The call is idempotent and safe to repeat.
    """
    try:
        target = Path(str(model_cache_dir)).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
    except Exception as error:
        logger.warning(
            f"Could not prepare HF cache dir '{model_cache_dir}': {error}. "
            "Hugging Face will fall back to its default cache location."
        )
        return
    target_str = str(target)
    # New-style names (huggingface_hub >= 0.20, transformers >= 4.30).
    os.environ["HF_HOME"] = target_str
    os.environ["HF_HUB_CACHE"] = target_str
    os.environ["TRANSFORMERS_CACHE"] = target_str
    os.environ["HF_XET_CACHE"] = str(target / ".xet")
    # Legacy names still honored by older huggingface_hub / diffusers releases.
    # Setting them too closes the bloat hole on installs pinned to old versions
    # that never read HF_HOME/HF_HUB_CACHE.
    os.environ["HUGGINGFACE_HUB_CACHE"] = target_str
    os.environ["DIFFUSERS_CACHE"] = target_str






def migrate_model_cache(
    source: Any,
    destination: Any,
    move: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, int]:
    """Copy or move every entry from ``source`` into ``destination``.

    Hugging Face stores real bytes under ``blobs/`` and references them from
    ``snapshots/`` via symlinks (POSIX) or hardlinks (Windows). A naive copy
    dereferences those links and writes every weight twice, which can exceed the
    free space of the target disk mid-migration. This mirrors each blob exactly
    once, then rebuilds the snapshot references by inode-matching the source
    links back to their copied blob — hardlinking on the destination volume and
    falling back to a plain content copy only when the platform refuses to link.

    Existing files at the destination are skipped, so partial prior downloads
    are never clobbered. When ``move`` is True each copied source entry is
    removed after success.

    ``progress_callback``, when supplied, is invoked as
    ``(percent_complete, files_processed)`` where ``percent_complete`` is an
    integer in ``0..100``. It is called once at the start with ``(0, 0)`` and
    again after each file is processed, always terminating at ``(100, total)``.

    Returns a ``{"copied": n, "skipped": n, "failed": n}`` report.
    """
    src = Path(str(source)).expanduser().resolve()
    dst = Path(str(destination)).expanduser().resolve()
    if not src.is_dir():
        raise ValueError(f"Source model cache '{src}' does not exist.")
    if src == dst:
        raise ValueError("Source and destination directories are identical.")
    # Refuse nesting: migrating source/* into source/subdir would recursively
    # copy entries into themselves mid-iteration.
    if dst.is_relative_to(src) or src.is_relative_to(dst):
        raise ValueError(
            "Source and destination must not be nested (one inside the other)."
        )
    dst.mkdir(parents=True, exist_ok=True)

    total_files = 0
    if progress_callback is not None:
        try:
            total_files = sum(1 for p in src.rglob("*") if p.is_file())
        except OSError:
            total_files = 0

    stats = {"copied": 0, "skipped": 0, "failed": 0}
    processed = [0]

    def _emit() -> None:
        if progress_callback is None:
            return
        percent = int(100 * processed[0] / total_files) if total_files else 100
        progress_callback(percent, processed[0])

    def _record(kind: str) -> None:
        stats[kind] += 1
        processed[0] += 1
        _emit()

    _emit()  # seed (0, 0) so a UI can show 0% before the first file

    def _link_to_copied_blob(
        path: Path, dest: Path, inode_to_blob: Dict[tuple, Path]
    ) -> bool:
        """Rebuild a snapshot reference to a blob already copied to ``dest``."""
        try:
            info = path.stat()  # follows symlinks: identity of the underlying blob
        except OSError:
            return False
        blob = inode_to_blob.get((info.st_dev, info.st_ino))
        if blob is None or blob == path:
            return False
        try:
            os.link(blob, dest)
            return True
        except OSError:
            pass
        try:
            shutil.copy2(blob, dest)
            return True
        except OSError:
            return False

    def _mirror_entry(entry: Path, target: Path) -> None:
        """Copy one cache entry without duplicating the HF blob store."""
        target.mkdir(parents=True, exist_ok=True)
        inode_to_blob: Dict[tuple, Path] = {}

        blobs_src = entry / "blobs"
        if blobs_src.is_dir():
            blobs_dst = target / "blobs"
            blobs_dst.mkdir(parents=True, exist_ok=True)
            for blob in blobs_src.iterdir():
                if not blob.is_file():
                    continue
                dest_blob = blobs_dst / blob.name
                if dest_blob.exists():
                    _record("skipped")
                else:
                    shutil.copy2(blob, dest_blob)
                    _record("copied")
                try:
                    info = blob.stat()
                    inode_to_blob[(info.st_dev, info.st_ino)] = dest_blob
                except OSError:
                    pass

        for path in entry.rglob("*"):
            rel = path.relative_to(entry)
            if rel.parts and rel.parts[0] == "blobs":
                continue
            dest = target / rel
            if path.is_dir() and not path.is_symlink():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if not (path.is_file() or path.is_symlink()):
                continue
            if dest.exists():
                _record("skipped")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if _link_to_copied_blob(path, dest, inode_to_blob):
                _record("copied")
                continue
            try:
                shutil.copy2(path, dest)
                _record("copied")
            except OSError:
                _record("failed")
                logger.warning(f"Migration failed for '{path}'", exc_info=True)

    for entry in src.iterdir():
        target = dst / entry.name
        try:
            if entry.is_dir():
                _mirror_entry(entry, target)
                if move:
                    shutil.rmtree(entry)
            else:
                if target.exists():
                    _record("skipped")
                    continue
                shutil.copy2(entry, target)
                _record("copied")
                if move:
                    entry.unlink()
        except Exception:
            _record("failed")
            logger.warning(f"Migration failed for '{entry}'", exc_info=True)

    return stats






def resolve_config_path(explicit_path: Optional[str] = None) -> Path:
    """Return the active config path, or the default write target if none exists."""
    return _resolve_config_path(explicit_path) or (Path.cwd() / "config.toml")


def save_config(config: Dict[str, Any], explicit_path: Optional[str] = None) -> Path:
    """Persist a configuration and reject unsafe adapter pipeline overrides."""
    for key, model in config.get("models", {}).items():
        if model.get("custom_pipeline"):
            raise ValueError(
                f"Model '{key}' cannot use custom_pipeline through runtime configuration. "
                "Custom pipelines execute repository code and must be installed explicitly."
            )
    path = resolve_config_path(explicit_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        toml.dump(config, stream)
    temporary.replace(path)
    return path


def load_config(explicit_path: Optional[str] = None, suppress_logs: bool = False) -> Dict[str, Any]:
    """Load configuration from file or fall back to defaults (and create one if missing)."""
    original_level: Optional[int] = None
    if suppress_logs:
        original_level = logger.level
        logger.setLevel(logging.ERROR)

    try:
        config_path = _resolve_config_path(explicit_path)

        if config_path:
            try:
                loaded = toml.load(config_path)
                logger.info(f"Successfully parsed config from {config_path}")
                merged = _merge_configs(DEFAULT_CONFIG, loaded)
                apply_hf_env((merged.get("settings") or {}).get("model_cache_dir", "./models"))
                return merged
            except Exception as e:
                logger.error(f"Failed to parse config at {config_path}: {e}. Using defaults.")
                defaults = {k: (v.copy() if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
                apply_hf_env(defaults["settings"]["model_cache_dir"])
                return defaults

        default_path = Path.cwd() / "config.toml"
        try:
            with open(default_path, "w", encoding="utf-8") as f:
                toml.dump(DEFAULT_CONFIG, f)
            logger.info(f"No config found. Created default at: {default_path}")
        except Exception as e:
            logger.error(f"Failed to write default config to {default_path}: {e}")

        defaults = {k: (v.copy() if isinstance(v, dict) else v) for k, v in DEFAULT_CONFIG.items()}
        apply_hf_env(defaults["settings"]["model_cache_dir"])
        return defaults
    finally:
        if original_level is not None and original_level != logging.NOTSET:
            logger.setLevel(original_level)