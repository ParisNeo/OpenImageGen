
"""
@file        app.py
@author      ParisNeo
@description FastAPI application with multi-user API-key auth, bounded worker
pool execution, ComfyUI-style workflow compilation, WebSocket progress
streaming, static UI, image upload, and legacy routes.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from fastapi import (
    Cookie,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage

from .artifact_signing import ensure_secret, sign_url, verify_signed_url
from .auth import AuthManager, UserContext
from .config import migrate_model_cache, resolve_config_path, save_config
from .gguf_catalog import GGUF_PRESETS, build_gguf_model_config
from .controlnet_catalog import CONTROLNET_PRESETS
from .schemas import (
    ImageGenerationRequest,
    ImageToImageRequest,
    InpaintingRequest,
    JobStatus,
    JobSubmissionResponse,
    OutpaintingRequest,
    PreloadRequest,
    PromptEnhanceRequest,
    PromptEnhanceResponse,
    RemoteImageModelConfig,
)
from .models import get_registry
from .nodes import get_node_registry
from .models.presets import generation_profiles, generation_templates, recommended_generation_params
from .nodes.openai_compatible import chat_completion, list_remote_models
from .service import ImageGenService
from .workflow import (
    WorkflowDefinition,
    WorkflowValidationError,
    node_specs,
    redact_workflow,
    validate_workflow,
)

logger = logging.getLogger("OpenImageGen.app")

service: Optional[ImageGenService] = None
auth_manager: Optional[AuthManager] = None

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
# Cap decoded dimensions so a small, highly-compressed PNG cannot force a huge
# in-memory decode (decompression-bomb DoS). 4096x4096 = 16M px ~= 48 MB RGB,
# comfortably above real photo sizes while bounding worst-case memory.
MAX_UPLOAD_PIXELS = 4096 * 4096


def _safe_open_image(contents: bytes) -> "PILImage.Image":
    """Open an uploaded image, rejecting decompression bombs before decode.

    ``PILImage.open`` only reads the header, so ``.size`` is known without a
    full decode. We reject oversized dimensions BEFORE ``.load()``/``convert``,
    which is what actually allocates the pixel buffer.
    """
    image = PILImage.open(io.BytesIO(contents))
    width, height = image.size
    if width <= 0 or height <= 0 or width * height > MAX_UPLOAD_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image dimensions {width}x{height} exceed the {MAX_UPLOAD_PIXELS} "
                "pixel limit."
            ),
        )
    image.load()
    return image

_PROMPT_ENHANCE_SYSTEM = (
    "You are an expert prompt engineer for image-generation diffusion models "
    "(Stable Diffusion, SDXL, SD3, FLUX, Qwen Image). Rewrite the user's prompt "
    "so that it becomes a richer, more visually concrete generation prompt: keep "
    "the original subject and intent, add specific detail on composition, lighting, "
    "materials, camera or rendering style, and negative tokens where helpful. "
    "Do NOT invent a different subject, add people, or add brand names. "
    "Reply with a SINGLE JSON object only, no markdown, no comments, no other text. "
    "The JSON object MUST be an object with exactly these keys: "
    '"prompt" (string, the enhanced positive prompt) and '
    '"negative_prompt" (string, comma-separated negative tokens, or "" if not applicable).'
)

_PROMPT_ENHANCE_NEGATIVE_RULE = (
    " The target model family does NOT support negative prompts: set "
    '"negative_prompt" to an empty string in your JSON reply.'
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup/shutdown: service + auth bootstrap, cleanup task."""
    global service, auth_manager
    logger.info("OpenImageGen starting up...")
    try:
        service = ImageGenService()
        service.ws_manager.set_loop(asyncio.get_event_loop())
        auth_manager = AuthManager(service.config)
        if auth_manager.enabled:
            logger.info(f"Auth enabled: {len(auth_manager.list_users())} API key(s) registered.")
        else:
            logger.info("Auth disabled — all requests resolve to admin/anonymous.")
        try:
            if ensure_secret(service.config):
                save_config(service.config)
                logger.info("Generated a new artifact-signing secret and persisted it.")
        except Exception as error:
            logger.warning(f"Could not persist artifact signing secret: {error}")
        try:
            _reload_subworkflow_nodes()
        except Exception as error:
            logger.warning(f"Could not register saved sub-workflows: {error}")
    except Exception as e:
        logger.critical(f"Service initialization failed: {e}", exc_info=True)
        raise

    cleanup_task = asyncio.create_task(_periodic_cleanup())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        if service is not None:
            try:
                service.shutdown()
            except Exception as e:
                logger.debug(f"Executor shutdown warning: {e}")
        logger.info("OpenImageGen shut down.")


async def _periodic_cleanup() -> None:
    """Background task that runs cleanup_expired_files on a fixed interval."""
    while True:
        try:
            await asyncio.sleep(service.cleanup_interval_seconds if service else 900)
        except asyncio.CancelledError:
            raise
        try:
            if service is not None:
                cleaned = service.cleanup_expired_files()
                if cleaned:
                    logger.info(f"Periodic cleanup removed {cleaned} expired job(s).")
            if auth_manager is not None:
                pruned = auth_manager.cleanup_expired_sessions()
                if pruned:
                    logger.info(f"Periodic cleanup removed {pruned} expired session(s).")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Periodic cleanup error: {e}", exc_info=True)


app = FastAPI(
    title="OpenImageGen API",
    description="Open source image generation API with multi-user auth and workflow graphs.",
    version="0.3.0",
    lifespan=lifespan,
)

# API-key authentication travels in request headers, never cookies, so CORS
# credential sharing is unnecessary. Reflecting credentials to every origin
# would let any website ride an ambient session, so keep it disabled.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_service() -> ImageGenService:
    if service is None:
        raise HTTPException(status_code=503, detail="Service not initialized.")
    return service


def _model_supports_negative_prompt(svc: ImageGenService, model_name: Optional[str]) -> bool:
    """Return whether the selected model family accepts negative prompts."""
    key = model_name or svc.default_model
    info = svc.models_config.get(key) if key else None
    if not info:
        return True
    adapter_cls = svc.registry.try_get(info.get("type", ""))
    if adapter_cls is None:
        return True
    try:
        return bool(adapter_cls().supports_negative_prompt())
    except Exception:
        return True


def _build_enhance_user_message(request: PromptEnhanceRequest) -> str:
    """Compose the user turn sent to the enhancement LLM."""
    parts = [f"Original prompt:\n{request.prompt.strip()}"]
    negative = (request.negative_prompt or "").strip()
    if negative:
        parts.append(f"Original negative prompt:\n{negative}")
    parts.append("Return only the JSON object described in the system message.")
    return "\n\n".join(parts)


def _first_balanced_object(text: str) -> Optional[str]:
    """Return the first balanced ``{...}`` substring, respecting strings/escapes."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            character = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue
            if character == '"':
                in_string = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index + 1]
        start = text.find("{", start + 1)
    return None


def _parse_enhancement(text: str) -> tuple[str, Optional[str]]:
    """Parse an LLM reply into (prompt, negative_prompt-or-None)."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("The LLM returned an empty prompt.")

    candidate = raw
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        # Drop a leading language label such as "json" from a fenced block.
        newline = candidate.find("\n")
        if newline != -1 and not candidate[:newline].strip().startswith("{"):
            candidate = candidate[newline + 1:]
        candidate = candidate.strip()

    payload = None
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        block = _first_balanced_object(candidate)
        if block is not None:
            try:
                payload = json.loads(block)
            except json.JSONDecodeError:
                payload = None

    if not isinstance(payload, dict):
        return raw, None

    prompt_value = payload.get("prompt")
    if not isinstance(prompt_value, str) or not prompt_value.strip():
        raise ValueError("The LLM reply did not contain an enhanced prompt.")
    negative_value = payload.get("negative_prompt")
    if isinstance(negative_value, str) and negative_value.strip():
        negative: Optional[str] = negative_value.strip()
    else:
        negative = None
    return prompt_value.strip(), negative


def _extract_api_token(
    x_api_key: Optional[str],
    authorization: Optional[str],
) -> Optional[str]:
    """Return the caller's API key from X-API-Key or Authorization: Bearer.

    Shared by the HTTP dependency and the WebSocket upgrade handler so the
    accepted credential formats stay in sync.
    """
    if x_api_key:
        return x_api_key
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


# Name of the HttpOnly cookie that carries the long-lived Studio session token.
SESSION_COOKIE_NAME = "oig_session"


def get_current_user(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None),
    oig_session: Optional[str] = Cookie(None),
) -> UserContext:
    """Resolve a session cookie first, then X-API-Key / Authorization: Bearer.

    Session cookies come from the password login flow and are long-lived; API
    keys remain the credential for headless clients. When auth is disabled the
    session lookup is skipped so a local single-user install stays frictionless.
    """
    if auth_manager is None:
        # No auth manager (e.g. early startup / tests): single-user local callers
        # are administrators by default, matching [auth].anonymous_is_admin.
        anonymous_admin = bool(
            ((getattr(app.state, "config", None) or {}).get("auth", {}) or {}).get(
                "anonymous_is_admin", True
            )
        )
        return UserContext(user_id="anonymous", is_admin=anonymous_admin)
    if auth_manager.enabled:
        session_user = auth_manager.resolve_session(oig_session)
        if session_user is not None:
            return session_user
    token = _extract_api_token(x_api_key, authorization)
    return auth_manager.resolve(token)


def _require_admin(user: UserContext) -> None:
    # Gate strictly on the resolved admin flag. Previously this bypassed the
    # check whenever auth was disabled, so an unauthenticated anonymous caller
    # could drive admin-only endpoints. Set [auth].anonymous_is_admin = true to
    # intentionally restore trust-local behavior for a disabled-auth server.
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Administrator access required.")


def _check_job_access(user: UserContext, job: JobStatus) -> None:
    if auth_manager is None:
        return
    if not auth_manager.can_access(user, job.owner):
        raise HTTPException(status_code=403, detail="You do not have access to this job.")


def _sign_image_urls(svc: ImageGenService, urls) -> list:
    """Sign every internal artifact path with a fresh HMAC before exposing it."""
    if not urls:
        return []
    return [sign_url(svc.config, url) for url in urls if url]


def _sign_job_artifacts(svc: ImageGenService, job: JobStatus) -> JobStatus:
    """Return a copy of ``job`` carrying freshly signed artifact URLs.

    Signatures are re-issued on every read so they never age past their TTL
    while a client is actively polling; the on-disk job record still stores raw
    paths so nothing about persistence depends on time.
    """
    if not job.image_urls:
        return job
    return job.model_copy(update={"image_urls": _sign_image_urls(svc, job.image_urls)})


def _submit_generation(
    svc: ImageGenService,
    user: UserContext,
    request: ImageGenerationRequest | ImageToImageRequest,
    job_type: str,
) -> JobSubmissionResponse:
    """Shared job submission: validation, quota, ownership, bounded dispatch."""
    if auth_manager is not None and auth_manager.enabled:
        auth_manager.enforce_quota(user.user_id)

    requested_model = request.model_name or svc.default_model
    if not svc.is_model_available(requested_model):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{requested_model}' is not downloaded. "
                f"Download it first via POST /preload or the CLI: "
                f"openimagegen download --models {requested_model}"
            ),
        )

    job_id = str(uuid.uuid4())
    created_at = time.time()
    expires_at = created_at + svc.file_retention_time

    owner_id = user.user_id if (auth_manager is not None and auth_manager.enabled) else None

    svc.jobs.add(JobStatus(
        job_id=job_id,
        status="pending",
        created_at=created_at,
        expires_at=expires_at,
        request_details=request,
        job_type=job_type,
        owner=owner_id,
    ))

    accepted = svc.submit_generation(job_id, request, job_type, owner=owner_id)
    if not accepted:
        svc.jobs.delete(job_id)
        raise HTTPException(
            status_code=429,
            detail=(
                f"User '{user.user_id}' already has the maximum number of concurrent "
                f"jobs running "
                f"({svc.max_concurrent_jobs_per_user}). Try again shortly."
            ),
        )

    preview = getattr(request, "prompt", "") or ""
    logger.info(
        f"Submitted {job_type} job {job_id} for user '{user.user_id}' "
        f"(prompt: '{preview[:50]}...')"
    )
    return JobSubmissionResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# Utility endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root_redirect():
    return RedirectResponse(url="/webui")


@app.get("/health")
async def health_check(user: UserContext = Depends(get_current_user)) -> Dict:
    """Service health and configuration snapshot."""
    svc = _require_service()
    torch = __import__("torch")
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "default_model": svc.default_model,
        "loaded_models": list(svc.pipelines.keys()),
        "available_model_types": svc.registry.list_types(),
        "device": str(svc.device),
        "dtype": str(svc.dtype).split(".")[-1],
        "force_gpu": svc.force_gpu,
        "use_gpu": svc.use_gpu,
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "is_loading_models": svc.is_loading,
        "loading_model_key": svc.loading_model_key,
        "is_downloading_models": svc.is_downloading,
        "download_status": svc.download_status,
        "download_progress": svc.download_progress,
        "download_jobs": svc.download_jobs.list(),
        "active_jobs": svc.jobs.count(),
        "output_folder": str(svc.output_folder.resolve()),
        "model_cache_dir": str(svc.model_cache_dir.resolve()),
        "memory_info": svc.get_memory_info(),
        "hardware": svc.hardware,
        "auth_enabled": bool(auth_manager and auth_manager.enabled),
        "is_admin": bool(getattr(user, "is_admin", False)),
        "max_concurrent_jobs_per_user": svc.max_concurrent_jobs_per_user,
        "prompt_enhancement": {
            "enabled": bool(svc.config.get("llm", {}).get("enabled", False)),
            "model": str(svc.config.get("llm", {}).get("model") or ""),
        },
    }


@app.get("/models")
async def get_models() -> Dict:
    """List configured model keys with their adapter types and capabilities."""
    svc = _require_service()
    models = []
    for key, info in svc.models_config.items():
        model_type = info.get("type", "unknown")
        adapter_cls = svc.registry.try_get(model_type)
        supports_neg = True
        supports_i2i = False
        supports_inpaint = False
        if adapter_cls is not None:
            try:
                tmp_adapter = adapter_cls()
                supports_neg = tmp_adapter.supports_negative_prompt()
                supports_i2i = tmp_adapter.supports_img2img()
                supports_inpaint = tmp_adapter.supports_inpainting()
            except Exception:
                pass
        models.append({
            "key": key,
            "type": model_type,
            "name": info.get("name", ""),
            "label": info.get("label", ""),
            "loaded": key in svc.pipelines,
            "downloaded": svc._is_model_downloaded(key),
            "supports_negative_prompt": supports_neg,
            "supports_img2img": supports_i2i,
            "supports_inpainting": supports_inpaint,
            "generation_defaults": recommended_generation_params(key, info),
            "generation_profiles": generation_profiles(key, info),
            "execution_hint": svc.execution_hint(key, info),
        })
    return {"available_models": models}


@app.get("/v1/api-models")
async def list_api_models(user: UserContext = Depends(get_current_user)) -> Dict:
    """List hosted image-provider configurations without exposing credentials."""
    _require_admin(user)
    svc = _require_service()
    models = [
        {"key": key, **info}
        for key, info in svc.models_config.items()
        if info.get("type") == "openai_image"
    ]
    return {"models": models}


@app.put("/v1/api-models/{model_key}")
async def configure_api_model(
    model_key: str,
    request: RemoteImageModelConfig,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Create or replace a hosted image model and persist it immediately."""
    _require_admin(user)
    svc = _require_service()
    if not 2 <= len(model_key) <= 64 or not model_key.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Model key must be 2–64 letters, digits, underscores, or hyphens.",
        )

    model_config = request.to_model_config()
    previous = svc.models_config.get(model_key)
    svc.models_config[model_key] = model_config
    svc.config.setdefault("models", {})[model_key] = model_config
    try:
        save_config(svc.config)
    except Exception as error:
        if previous is None:
            svc.models_config.pop(model_key, None)
            svc.config.get("models", {}).pop(model_key, None)
        else:
            svc.models_config[model_key] = previous
            svc.config["models"][model_key] = previous
        raise HTTPException(status_code=500, detail=f"Could not save configuration: {error}") from error

    if previous != model_config and model_key in svc.pipelines:
        svc.unload_model(model_key)
    return {"key": model_key, **model_config}


@app.delete("/v1/api-models/{model_key}")
async def delete_api_model(
    model_key: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Remove a hosted model configuration and unload any stale pipeline."""
    _require_admin(user)
    svc = _require_service()
    previous = svc.models_config.get(model_key)
    if previous is None or previous.get("type") != "openai_image":
        raise HTTPException(status_code=404, detail="Hosted image model not found.")

    del svc.models_config[model_key]
    svc.config.get("models", {}).pop(model_key, None)
    try:
        save_config(svc.config)
    except Exception as error:
        svc.models_config[model_key] = previous
        svc.config.setdefault("models", {})[model_key] = previous
        raise HTTPException(status_code=500, detail=f"Could not save configuration: {error}") from error
    svc.unload_model(model_key)
    return {"status": "deleted", "key": model_key}


@app.get("/v1/generation/templates")
async def get_generation_templates() -> Dict:
    """Return shared prompt ideas; family-aware settings are resolved by each client."""
    return {"templates": generation_templates()}


@app.post("/v1/prompt/enhance", response_model=PromptEnhanceResponse)
async def enhance_prompt(
    request: PromptEnhanceRequest,
    user: UserContext = Depends(get_current_user),
) -> PromptEnhanceResponse:
    """Rewrite a prompt using the configured OpenAI-compatible LLM."""
    svc = _require_service()
    llm_cfg = svc.config.get("llm") or {}
    if not llm_cfg.get("enabled", False):
        raise HTTPException(
            status_code=400,
            detail=(
                "Prompt enhancement is disabled. Enable [llm].enabled in the configuration "
                "and set the matching API key environment variable."
            ),
        )

    model_id = str(llm_cfg.get("model") or "").strip()
    if not model_id:
        raise HTTPException(
            status_code=400,
            detail="Prompt enhancement requires [llm].model to be configured.",
        )

    if auth_manager is not None and auth_manager.enabled:
        auth_manager.enforce_quota(user.user_id)

    supports_negative = _model_supports_negative_prompt(svc, request.model_name)
    system_prompt = _PROMPT_ENHANCE_SYSTEM
    custom_system = str(llm_cfg.get("system_prompt") or "").strip()
    if custom_system:
        system_prompt = f"{system_prompt}\n\nAdditional instructions:\n{custom_system}"
    if not supports_negative:
        system_prompt = f"{system_prompt}{_PROMPT_ENHANCE_NEGATIVE_RULE}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _build_enhance_user_message(request)},
    ]

    # Malformed JSON from instruction-following LLMs is not rare, and a single
    # bad reply should not surface as a hard failure. Retry once with the same
    # (already strict) system prompt before reporting an error.
    last_error: Optional[Exception] = None
    enhanced_prompt = ""
    enhanced_negative: Optional[str] = None
    for attempt in range(2):
        try:
            reply = await asyncio.to_thread(
                chat_completion,
                str(llm_cfg.get("base_url") or "http://127.0.0.1:11434/v1"),
                model_id,
                messages,
                api_key_env=str(llm_cfg.get("api_key_env") or "OPENAI_API_KEY"),
                timeout_seconds=int(llm_cfg.get("timeout_seconds", 60)),
                verify_ssl=bool(llm_cfg.get("verify_ssl", True)),
                temperature=float(llm_cfg.get("temperature", 0.7)),
                max_tokens=int(llm_cfg.get("max_tokens", 512)),
            )
            enhanced_prompt, enhanced_negative = _parse_enhancement(reply)
            last_error = None
            break
        except (ValueError, RuntimeError) as error:
            last_error = error
            logger.warning(
                f"Prompt enhancement attempt {attempt + 1}/2 failed: {error}"
            )

    if last_error is not None:
        raise HTTPException(
            status_code=502, detail=f"Prompt enhancement failed: {last_error}"
        ) from last_error

    if not supports_negative:
        enhanced_negative = None

    return PromptEnhanceResponse(prompt=enhanced_prompt, negative_prompt=enhanced_negative)


@app.post("/preload")
async def preload_models(
    request: PreloadRequest,
    user: UserContext = Depends(get_current_user),
):
    """Trigger background download of model weights. Admin-only when auth is enabled."""
    svc = _require_service()
    if auth_manager is not None and auth_manager.enabled and not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required for model preloading.")
    if svc.is_downloading:
        raise HTTPException(status_code=409, detail="A download operation is already in progress.")

    target_keys = request.model_keys or list(svc.models_config.keys())
    invalid_keys = [k for k in target_keys if k not in svc.models_config]
    if invalid_keys:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model key(s): {', '.join(invalid_keys)}. "
                   f"Available: {', '.join(svc.models_config.keys())}",
        )

    download_job = svc.start_download(target_keys)
    return {"status": "preloading_started", "models": target_keys, "download_job": download_job}


@app.post("/models/{model_key}/load")
async def load_model_endpoint(
    model_key: str,
    user: UserContext = Depends(get_current_user),
):
    """Explicitly load a model pipeline into memory."""
    svc = _require_service()
    if auth_manager is not None and auth_manager.enabled and not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required.")
    if model_key not in svc.models_config:
        raise HTTPException(status_code=404, detail=f"Model '{model_key}' is not configured.")
    if model_key in svc.pipelines:
        return {"status": "already_loaded", "model": model_key}
    loop = asyncio.get_event_loop()
    success = await loop.run_in_executor(None, svc.load_model, model_key)
    if not success:
        raise HTTPException(status_code=500, detail=f"Failed to load model '{model_key}'.")
    return {"status": "loaded", "model": model_key}


@app.post("/models/{model_key}/unload")
async def unload_model_endpoint(
    model_key: str,
    user: UserContext = Depends(get_current_user),
):
    """Unload a model pipeline from memory to free resources."""
    svc = _require_service()
    if auth_manager is not None and auth_manager.enabled and not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required.")
    loop = asyncio.get_event_loop()
    unloaded = await loop.run_in_executor(None, svc.unload_model, model_key)
    if not unloaded:
        raise HTTPException(status_code=404, detail=f"Model '{model_key}' is not loaded.")
    return {"status": "unloaded", "model": model_key}


@app.get("/gguf/presets")
async def list_gguf_presets() -> Dict:
    """Return curated GGUF presets and their complete installation state."""
    svc = _require_service()
    presets = []
    for preset in GGUF_PRESETS.values():
        model_key = preset["model_key"]
        presets.append({
            **preset,
            "installed": model_key in svc.models_config,
            "downloaded": svc._is_model_downloaded(model_key),
            "loaded": model_key in svc.pipelines,
            "execution_hint": svc.execution_hint(
                model_key,
                svc.models_config.get(model_key) or build_gguf_model_config(preset["id"]),
            ),
            "total_size_note": (
                "Transformer size only. FLUX text encoders, VAE, tokenizer, and scheduler "
                "are downloaded separately."
            ),
        })
    return {"presets": presets}


@app.post("/gguf/presets/{preset_id}/install")
async def install_gguf_preset(
    preset_id: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Persist a preset and start downloading its base components and GGUF file."""
    _require_admin(user)
    svc = _require_service()
    if preset_id not in GGUF_PRESETS:
        raise HTTPException(status_code=404, detail="Unknown GGUF preset.")

    preset = GGUF_PRESETS[preset_id]
    model_key = preset["model_key"]
    newly_installed = model_key not in svc.models_config
    if newly_installed:
        model_config = build_gguf_model_config(preset_id)
        svc.models_config[model_key] = model_config
        svc.config.setdefault("models", {})[model_key] = model_config
        try:
            save_config(svc.config)
        except Exception as error:
            svc.models_config.pop(model_key, None)
            svc.config.get("models", {}).pop(model_key, None)
            raise HTTPException(status_code=500, detail=f"Could not save configuration: {error}")

    download_job = None
    if not svc._is_model_downloaded(model_key):
        download_job = svc.start_download([model_key])

    return {
        "model_key": model_key,
        "installed": True,
        "newly_installed": newly_installed,
        "download_started": bool(download_job and download_job.get("status") in {"pending", "running"}),
        "download_job": download_job,
        "downloaded": svc._is_model_downloaded(model_key),
    }


@app.get("/controlnet/presets")
async def list_controlnet_presets() -> Dict:
    """Return curated ControlNet presets and their installation state."""
    svc = _require_service()
    presets = []
    for preset in CONTROLNET_PRESETS.values():
        key = preset["key"]
        installed_entry = svc.controlnets_config.get(key)
        repo = (installed_entry or {}).get("name") or preset["repository"]
        presets.append({
            **preset,
            "installed": installed_entry is not None,
            "downloaded": svc._is_controlnet_downloaded(repo),
        })
    return {"presets": presets}


@app.get("/controlnet/installed")
async def list_installed_controlnets() -> Dict:
    """Return only the ControlNets the user has installed."""
    svc = _require_service()
    return {"controlnets": svc.list_controlnets()}


@app.post("/controlnet/presets/{preset_id}/install")
async def install_controlnet_preset(
    preset_id: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Persist a ControlNet preset and start downloading its weights."""
    _require_admin(user)
    svc = _require_service()
    if preset_id not in CONTROLNET_PRESETS:
        raise HTTPException(status_code=404, detail="Unknown ControlNet preset.")
    try:
        return svc.install_controlnet(preset_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not install ControlNet: {error}"
        ) from error


@app.post("/v1/runtime/migrate-models")
async def migrate_models(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: copy every cached model file to a new folder and repoint the cache.

    Runs as a background job so a multi-GB move does not block the HTTP
    response. On success the runtime ``model_cache_dir``, the persisted
    ``config.toml``, and every ``HF_*`` cache env var point at the destination.
    On any failure nothing changes, so the caller can safely retry. Poll the
    returned ``job_id`` via ``GET /v1/downloads/{download_id}`` for progress.
    """
    _require_admin(user)
    svc = _require_service()

    destination = str(payload.get("destination", "") or "").strip()
    if not destination:
        raise HTTPException(status_code=400, detail="'destination' is required.")
    move = bool(payload.get("move", True))

    try:
        job = svc.start_model_migration(destination, move=move)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not start migration: {error}"
        ) from error

    return {"status": "migration_started", "job_id": job.get("job_id"), "job": job}


@app.get("/v1/downloads")
async def list_downloads(user: UserContext = Depends(get_current_user)) -> Dict:
    """List observable model downloads, including queued and completed jobs."""
    _require_admin(user)
    jobs = _require_service().download_jobs.list()
    return {"jobs": jobs, "count": len(jobs)}


@app.get("/v1/downloads/{download_id}")
async def get_download(download_id: str, user: UserContext = Depends(get_current_user)) -> Dict:
    _require_admin(user)
    job = _require_service().download_jobs.get(download_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Download job not found.")
    return job


@app.get("/memory")
async def get_memory_info():
    svc = _require_service()
    return svc.get_memory_info()


# ---------------------------------------------------------------------------
# Settings (admin only)
# ---------------------------------------------------------------------------

def _sanitized_settings(svc: ImageGenService) -> Dict[str, Any]:
    """Return the current editable configuration (never secrets)."""
    llm_cfg = svc.config.get("llm", {}) or {}
    server_cfg = svc.config.get("server", {}) or {}
    auth_cfg = svc.config.get("auth", {}) or {}
    return {
        "server": {
            "host": str(server_cfg.get("host", "127.0.0.1")),
            "port": int(server_cfg.get("port", 9630)),
            "enable_https": bool(server_cfg.get("enable_https", False)),
            "https_port": int(server_cfg.get("https_port", 9631)),
            "ssl_certfile": str(server_cfg.get("ssl_certfile", "")),
            "ssl_keyfile": str(server_cfg.get("ssl_keyfile", "")),
            "ssl_ca_file": str(server_cfg.get("ssl_ca_file", "")),
            "cors_origins": list(server_cfg.get("cors_origins") or ["*"]),
        },
        "llm": {
            "enabled": bool(llm_cfg.get("enabled", False)),
            "base_url": str(llm_cfg.get("base_url") or "http://127.0.0.1:11434/v1"),
            "model": str(llm_cfg.get("model") or ""),
            "api_key_env": str(llm_cfg.get("api_key_env") or "OPENAI_API_KEY"),
            "timeout_seconds": int(llm_cfg.get("timeout_seconds", 60)),
            "verify_ssl": bool(llm_cfg.get("verify_ssl", True)),
            "temperature": float(llm_cfg.get("temperature", 0.7)),
            "max_tokens": int(llm_cfg.get("max_tokens", 512)),
            "system_prompt": str(llm_cfg.get("system_prompt") or ""),
        },
        "auth": {
            "enabled": bool(auth_cfg.get("enabled", False)),
            "allow_anonymous": bool(auth_cfg.get("allow_anonymous", True)),
            "anonymous_is_admin": bool(auth_cfg.get("anonymous_is_admin", True)),
            "session_ttl_days": int(auth_cfg.get("session_ttl_days", 90)),
            "registration_mode": str(auth_cfg.get("registration_mode", "disabled") or "disabled"),
            "pending_registrations": auth_manager.list_pending_registrations() if auth_manager else [],
            "bootstrap_required": auth_manager.bootstrap_required() if auth_manager else False,
            "users": auth_manager.public_users() if auth_manager else [],
            "sso": {
                "enabled": bool((auth_cfg.get("sso") or {}).get("enabled", False)),
                "provider": str((auth_cfg.get("sso") or {}).get("provider", "") or ""),
                "issuer": str((auth_cfg.get("sso") or {}).get("issuer", "") or ""),
                "client_id": str((auth_cfg.get("sso") or {}).get("client_id", "") or ""),
                "client_secret_env": str((auth_cfg.get("sso") or {}).get("client_secret_env", "") or ""),
                "admin_group": str((auth_cfg.get("sso") or {}).get("admin_group", "") or ""),
                "scopes": list((auth_cfg.get("sso") or {}).get("scopes") or ["openid", "email", "profile"]),
            },
        },
        "runtime": {
            "default_model": svc.default_model,
            "file_retention_time": int(svc.file_retention_time),
            "cleanup_interval_seconds": int(svc.cleanup_interval_seconds),
            "model_cache_dir": str(svc.model_cache_dir.resolve()),
            "output_folder": str(svc.output_folder.resolve()),
            "available_models": list(svc.models_config.keys()),
        },
        "execution": dict(svc.config.get("execution", {}) or {}),
        "generation": dict(svc.config.get("generation", {}) or {}),
        "plugins": {
            "enabled": bool((svc.config.get("plugins") or {}).get("enabled", False)),
            "paths": [str(path) for path in ((svc.config.get("plugins") or {}).get("paths") or [])],
            "install_dir": str(
                (svc.config.get("plugins") or {}).get("install_dir") or "./nodes/installed"
            ),
        },
        "models": {key: dict(info) for key, info in svc.models_config.items()},
        "adapters": svc.registry.list_types(),
        "config_path": str(resolve_config_path()),
    }


def _is_within_directory(path: Path, root: Path) -> bool:
    """Return True if ``path`` resolves to a location inside ``root``."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _validate_plugin_paths(raw_paths: list) -> list:
    """Constrain plugin search paths to the workspace root.

    Plugin directories are imported and executed, so accepting arbitrary
    filesystem paths from the settings UI would let an operator (or a stolen
    admin key) load code from anywhere on the host. Requiring every path to live
    inside the workspace keeps installed packs and the bundled ``nodes/`` folder
    usable while blocking ``/etc``-style escapes.
    """
    workspace_root = Path.cwd()
    validated = []
    for raw in raw_paths:
        candidate = Path(str(raw)).expanduser()
        if not _is_within_directory(candidate, workspace_root):
            raise HTTPException(
                status_code=400,
                detail=f"Plugin path '{raw}' must be inside the workspace directory.",
            )
        validated.append(str(raw).strip())
    return validated


# ---------------------------------------------------------------------------
# Authentication: first-run bootstrap, password login, long-lived sessions
# ---------------------------------------------------------------------------

def _cookie_secure() -> bool:
    """Whether the session cookie should carry the ``Secure`` attribute.

    Defaults to the operator's ``[server].enable_https`` flag so a TLS deployment
    never ships the long-lived session over plain HTTP; the ``secure`` parameter
    on :func:`_set_session_cookie` lets callers/tests override the decision.
    """
    svc = service
    if svc is None:
        return False
    try:
        return bool((svc.config.get("server") or {}).get("enable_https", False))
    except Exception:
        return False


def _set_session_cookie(
    response: Response,
    token: str,
    max_age: int,
    secure: Optional[bool] = None,
) -> None:
    """Attach the long-lived session cookie with safe defaults.

    ``httponly`` keeps the token away from JavaScript (XSS hardening);
    ``samesite=lax`` blocks cross-site POSTs while still allowing normal
    navigation; ``secure`` is added automatically on an HTTPS deployment so the
    token is never sent over cleartext (overridable for tests).
    """
    if secure is None:
        secure = _cookie_secure()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=secure,
        path="/",
    )


@app.post("/v1/auth/bootstrap")
async def auth_bootstrap(payload: Dict[str, Any]) -> Dict:
    """First run: create the initial admin (or set its password).

    Only succeeds while no admin password exists, so an already-initialised
    deployment cannot be hijacked. Also enables auth so the deployment becomes
    multi-user, then hands back a session cookie so the admin stays logged in.
    """
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    if not auth_manager.bootstrap_required():
        raise HTTPException(status_code=409, detail="Bootstrap already completed.")
    user_id = str(payload.get("user_id", "admin") or "admin").strip() or "admin"
    password = str(payload.get("password", "") or "")
    response = Response()
    try:
        auth_manager.bootstrap_admin(user_id=user_id, password=password)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    try:
        save_config(auth_manager.config)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Admin created but config save failed: {error}") from error
    token = auth_manager.create_session(user_id)
    try:
        save_config(auth_manager.config)
    except Exception:  # noqa: BLE001 - session persistence is best-effort
        logger.warning("Could not persist bootstrap session to config.", exc_info=True)
    _set_session_cookie(response, token, auth_manager.session_ttl_seconds)
    response.body = json.dumps({"user_id": user_id, "is_admin": True, "bootstrapped": True}).encode("utf-8")
    response.headers["content-type"] = "application/json"
    return response


@app.post("/v1/auth/login")
async def auth_login(payload: Dict[str, Any]) -> Response:
    """Password login: exchange credentials for a long-lived session cookie."""
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    user_id = str(payload.get("user_id", "") or "").strip()
    password = str(payload.get("password", "") or "")
    if not user_id or not password:
        raise HTTPException(status_code=400, detail="user_id and password are required.")
    try:
        token = auth_manager.login(user_id, password)
    except HTTPException:
        raise
    except KeyError as error:
        raise HTTPException(status_code=401, detail="Invalid username or password.") from error
    try:
        save_config(auth_manager.config)
    except Exception:  # noqa: BLE001 - persistence is best-effort
        logger.warning("Could not persist session to config.", exc_info=True)
    user_ctx = auth_manager.resolve_session(token)
    response = Response()
    _set_session_cookie(response, token, auth_manager.session_ttl_seconds)
    response.body = json.dumps({
        "user_id": user_id,
        "is_admin": bool(user_ctx.is_admin) if user_ctx else False,
    }).encode("utf-8")
    response.headers["content-type"] = "application/json"
    return response


@app.post("/v1/auth/logout")
async def auth_logout(oig_session: Optional[str] = Cookie(None)) -> Response:
    """Clear the session cookie and revoke the token server-side."""
    if auth_manager is not None and oig_session:
        auth_manager.revoke_session(oig_session)
        try:
            save_config(auth_manager.config)
        except Exception:  # noqa: BLE001
            logger.warning("Could not persist session revocation.", exc_info=True)
    response = Response()
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    response.body = json.dumps({"logged_out": True}).encode("utf-8")
    response.headers["content-type"] = "application/json"
    return response


@app.get("/v1/auth/me")
async def auth_me(user: UserContext = Depends(get_current_user)) -> Dict:
    """Return the resolved caller identity (used by the Studio to gate the UI)."""
    bootstrap_required = (
        auth_manager.bootstrap_required() if auth_manager else False
    )
    registration_mode = "disabled"
    if auth_manager is not None:
        registration_mode = auth_manager.registration_mode
    return {
        "user_id": user.user_id,
        "is_admin": user.is_admin,
        "auth_enabled": bool(auth_manager and auth_manager.enabled),
        "bootstrap_required": bootstrap_required,
        "registration_mode": registration_mode,
        "allow_registration": registration_mode != "disabled"
        and user.user_id == "anonymous",
    }


@app.post("/v1/auth/password")
async def auth_set_password(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Change a password. A user may set their own; an admin may set anyone's."""
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    target = str(payload.get("user_id", user.user_id) or user.user_id)
    if target != user.user_id:
        _require_admin(user)
    password = str(payload.get("password", "") or "")
    try:
        auth_manager.set_password(target, password)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="User not found.") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    try:
        save_config(auth_manager.config)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Password set but config save failed: {error}") from error
    return {"user_id": target, "password_updated": True}


@app.post("/v1/auth/register")
async def auth_register(payload: Dict[str, Any], request: Request) -> Dict:
    """Self-service registration, honouring the admin's registration mode.

    Returns ``{"status": "created"|"pending"}``. In ``open`` mode the account is
    active immediately (the caller is returned a session cookie so they land
    signed-in). In ``approval`` mode the request is queued for an admin.
    """
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    user_id = str(payload.get("user_id", "") or "").strip()
    password = str(payload.get("password", "") or "")
    if not user_id or not password:
        raise HTTPException(status_code=400, detail="user_id and password are required.")
    client_ip = ""
    if request.client is not None:
        client_ip = request.client.host or ""
    try:
        result = auth_manager.register(user_id, password, request_ip=client_ip)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    try:
        save_config(auth_manager.config)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Registration saved but config write failed: {error}") from error
    if result.get("status") == "created":
        token = auth_manager.create_session(user_id)
        try:
            save_config(auth_manager.config)
        except Exception:  # noqa: BLE001 - best effort
            logger.warning("Could not persist registration session.", exc_info=True)
        response = Response()
        _set_session_cookie(response, token, auth_manager.session_ttl_seconds)
        response.body = json.dumps(
            {"status": "created", "user_id": user_id, "is_admin": False}
        ).encode("utf-8")
        response.headers["content-type"] = "application/json"
        return response
    return result


@app.get("/v1/auth/pending")
async def auth_pending(user: UserContext = Depends(get_current_user)) -> Dict:
    """Admin: list queued (approval-mode) registration requests."""
    _require_admin(user)
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    return {"pending": auth_manager.list_pending_registrations()}


@app.post("/v1/auth/approve")
async def auth_approve(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: approve a queued registration, activating the account."""
    _require_admin(user)
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    request_id = str(payload.get("request_id", "") or "").strip()
    if not request_id:
        raise HTTPException(status_code=400, detail="request_id is required.")
    try:
        user_id = auth_manager.approve_registration(request_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Registration request not found.") from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    try:
        save_config(auth_manager.config)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Approved but config save failed: {error}") from error
    return {"approved": True, "user_id": user_id}


@app.post("/v1/auth/reject")
async def auth_reject(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: reject a queued registration request."""
    _require_admin(user)
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    request_id = str(payload.get("request_id", "") or "").strip()
    if not request_id:
        raise HTTPException(status_code=400, detail="request_id is required.")
    try:
        auth_manager.reject_registration(request_id)
    except KeyError as error:
        raise HTTPException(status_code=404, detail="Registration request not found.") from error
    try:
        save_config(auth_manager.config)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Rejected but config save failed: {error}") from error
    return {"rejected": True}


@app.get("/v1/settings")
async def get_settings(user: UserContext = Depends(get_current_user)) -> Dict:
    """Admin: return current editable configuration without secrets."""
    _require_admin(user)
    return _sanitized_settings(_require_service())


@app.post("/v1/users")
async def create_user(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: create an API user; returns the plaintext key exactly once."""
    _require_admin(user)
    if auth_manager is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured.")
    user_id = str(payload.get("user_id", "") or "").strip()
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required.")
    password = payload.get("password")
    if password is not None and (not isinstance(password, str) or len(password) < 8):
        raise HTTPException(
            status_code=400, detail="password must be at least 8 characters when provided."
        )
    try:
        api_key = auth_manager.create_user(
            user_id=user_id,
            is_admin=bool(payload.get("is_admin", False)),
            max_concurrent_jobs=max(1, int(payload.get("max_concurrent_jobs", 2))),
            quota_per_hour=max(1, int(payload.get("quota_per_hour", 200))),
            password=password or None,
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:  # noqa: BLE001 - surface a clean 400 to the UI
        raise HTTPException(status_code=400, detail=f"Could not create user: {error}") from error
    try:
        save_config(auth_manager.config)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"User created but config save failed: {error}") from error
    return {"user_id": user_id, "api_key": api_key, "created": True}


@app.put("/v1/settings")
async def update_settings(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: persist selected settings. Server/HTTPS changes need a restart."""
    _require_admin(user)
    svc = _require_service()
    original = copy.deepcopy(svc.config)

    def _rollback() -> None:
        svc.config.clear()
        svc.config.update(original)

    try:
        server_update = payload.get("server")
        if isinstance(server_update, dict):
            section = svc.config.setdefault("server", {}) or {}
            for key in ("host", "ssl_certfile", "ssl_keyfile", "ssl_ca_file"):
                value = server_update.get(key)
                if isinstance(value, str):
                    section[key] = value.strip()
            for key in ("port", "https_port"):
                if key in server_update:
                    try:
                        port = int(server_update[key])
                    except (TypeError, ValueError):
                        raise HTTPException(status_code=400, detail=f"server.{key} must be an integer.")
                    if not 1 <= port <= 65535:
                        raise HTTPException(status_code=400, detail=f"server.{key} must be 1-65535.")
                    section[key] = port
            if "enable_https" in server_update:
                section["enable_https"] = bool(server_update["enable_https"])
            if isinstance(server_update.get("cors_origins"), list):
                section["cors_origins"] = [
                    str(origin).strip()
                    for origin in server_update["cors_origins"]
                    if str(origin).strip()
                ]

        llm_update = payload.get("llm")
        if isinstance(llm_update, dict):
            section = svc.config.setdefault("llm", {}) or {}
            for key in ("base_url", "model", "api_key_env", "system_prompt"):
                value = llm_update.get(key)
                if isinstance(value, str):
                    section[key] = value.strip()
            if "enabled" in llm_update:
                section["enabled"] = bool(llm_update["enabled"])
            if "verify_ssl" in llm_update:
                section["verify_ssl"] = bool(llm_update["verify_ssl"])
            for key, low, high, cast in (
                ("timeout_seconds", 1, 3600, int),
                ("temperature", 0.0, 5.0, float),
                ("max_tokens", 1, 32768, int),
            ):
                if key in llm_update:
                    try:
                        value = cast(llm_update[key])
                    except (TypeError, ValueError):
                        raise HTTPException(status_code=400, detail=f"llm.{key} is not valid.")
                    if not low <= value <= high:
                        raise HTTPException(
                            status_code=400,
                            detail=f"llm.{key} must be between {low} and {high}.",
                        )
                    section[key] = value

        auth_update = payload.get("auth")
        if isinstance(auth_update, dict):
            section = svc.config.setdefault("auth", {}) or {}
            if "enabled" in auth_update:
                section["enabled"] = bool(auth_update["enabled"])
            if "allow_anonymous" in auth_update:
                section["allow_anonymous"] = bool(auth_update["allow_anonymous"])
            if "anonymous_is_admin" in auth_update:
                section["anonymous_is_admin"] = bool(auth_update["anonymous_is_admin"])
            if "registration_mode" in auth_update:
                mode = str(auth_update["registration_mode"] or "").lower()
                if mode not in ("disabled", "approval", "open"):
                    raise HTTPException(
                        status_code=400,
                        detail="auth.registration_mode must be 'disabled', 'approval', or 'open'.",
                    )
                section["registration_mode"] = mode
            if "session_ttl_days" in auth_update:
                try:
                    ttl_days = float(auth_update["session_ttl_days"])
                except (TypeError, ValueError):
                    raise HTTPException(status_code=400, detail="auth.session_ttl_days must be a number.")
                if not 1 <= ttl_days <= 3650:
                    raise HTTPException(
                        status_code=400, detail="auth.session_ttl_days must be between 1 and 3650."
                    )
                section["session_ttl_days"] = ttl_days
            sso_update = auth_update.get("sso")
            if isinstance(sso_update, dict):
                sso_section = section.setdefault("sso", {}) or {}
                if "enabled" in sso_update:
                    sso_section["enabled"] = bool(sso_update["enabled"])
                for key in ("provider", "issuer", "client_id", "client_secret_env", "admin_group"):
                    if isinstance(sso_update.get(key), str):
                        sso_section[key] = sso_update[key].strip()
                if isinstance(sso_update.get("scopes"), list):
                    sso_section["scopes"] = [
                        str(scope).strip() for scope in sso_update["scopes"] if str(scope).strip()
                    ]

        runtime_update = payload.get("runtime")
        if isinstance(runtime_update, dict):
            key = str(runtime_update.get("default_model", "") or "").strip()
            if key:
                if key not in svc.models_config:
                    raise HTTPException(status_code=400, detail=f"Unknown model '{key}'.")
                svc.default_model = key
                svc.config["default_model"] = key
            if "file_retention_time" in runtime_update:
                try:
                    retention = int(runtime_update["file_retention_time"])
                except (TypeError, ValueError):
                    raise HTTPException(status_code=400, detail="file_retention_time must be an integer.")
                if retention < 60:
                    raise HTTPException(status_code=400, detail="file_retention_time must be >= 60.")
                svc.file_retention_time = retention
                svc.config["file_retention_time"] = retention
            if "cleanup_interval_seconds" in runtime_update:
                try:
                    interval = int(runtime_update["cleanup_interval_seconds"])
                except (TypeError, ValueError):
                    raise HTTPException(status_code=400, detail="cleanup_interval_seconds must be an integer.")
                if interval < 30:
                    raise HTTPException(status_code=400, detail="cleanup_interval_seconds must be >= 30.")
                svc.cleanup_interval_seconds = interval
                svc.config["cleanup_interval_seconds"] = interval
            if isinstance(runtime_update.get("model_cache_dir"), str):
                raw_cache = runtime_update["model_cache_dir"].strip()
                if not raw_cache:
                    raise HTTPException(status_code=400, detail="model_cache_dir must not be empty.")
                try:
                    svc.set_model_cache_dir(raw_cache)
                except Exception as error:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Could not set model_cache_dir '{raw_cache}': {error}",
                    ) from error
            if isinstance(runtime_update.get("output_folder"), str):
                raw_output = runtime_update["output_folder"].strip()
                if not raw_output:
                    raise HTTPException(status_code=400, detail="output_folder must not be empty.")
                try:
                    svc.set_output_folder(raw_output)
                except Exception as error:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Could not set output_folder '{raw_output}': {error}",
                    ) from error

        for key in ("execution", "generation"):
            if isinstance(payload.get(key), dict):
                svc.config[key] = copy.deepcopy(payload[key])

        plugins_update = payload.get("plugins")
        if isinstance(plugins_update, dict):
            section = svc.config.setdefault("plugins", {}) or {}
            if "enabled" in plugins_update:
                section["enabled"] = bool(plugins_update["enabled"])
            if isinstance(plugins_update.get("install_dir"), str) and plugins_update["install_dir"].strip():
                new_install_dir = plugins_update["install_dir"].strip()
                if not _is_within_directory(Path(new_install_dir).expanduser(), Path.cwd()):
                    raise HTTPException(
                        status_code=400,
                        detail="Plugin install_dir must be inside the workspace directory.",
                    )
                section["install_dir"] = new_install_dir
            if isinstance(plugins_update.get("paths"), list):
                cleaned_paths = [
                    str(path).strip() for path in plugins_update["paths"] if str(path).strip()
                ]
                section["paths"] = _validate_plugin_paths(cleaned_paths)

        try:
            save_config(svc.config)

        except Exception as error:
            _rollback()
            raise HTTPException(status_code=500, detail=f"Could not save settings: {error}") from error

        if auth_manager is not None:
            try:
                auth_manager.reload(svc.config)
            except Exception:
                logger.warning("Auth reload failed after settings update", exc_info=True)

        if "plugins" in payload and (svc.config.get("plugins") or {}).get("enabled"):
            try:
                errors = get_node_registry().reload_plugins(
                    (svc.config.get("plugins") or {}).get("paths", ["./nodes"])
                )
                if errors:
                    logger.warning(f"Plugin reload issues after settings update: {errors}")
            except Exception:
                logger.warning("Plugin reload failed after settings update", exc_info=True)

        return _sanitized_settings(svc)

    except HTTPException:
        _rollback()
        raise
    except Exception as error:
        _rollback()
        logger.error(f"Settings update failed: {error}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Settings update failed: {error}") from error


# ---------------------------------------------------------------------------
# Job endpoints
# ---------------------------------------------------------------------------

@app.post("/cancel/{job_id}")
async def cancel_job(job_id: str, user: UserContext = Depends(get_current_user)):
    """Cancel a pending or processing job (owner or admin only)."""
    svc = _require_service()
    job = svc.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    _check_job_access(user, job)
    if not svc.cancel_job(job_id):
        raise HTTPException(status_code=409, detail=f"Job '{job_id}' cannot be cancelled.")
    return {"status": "cancelled", "job_id": job_id}


@app.get("/v1/jobs")
async def list_my_jobs(user: UserContext = Depends(get_current_user)):
    """List the current user's jobs, newest first (admins see everything)."""
    svc = _require_service()
    result = []
    for jid in svc.jobs.list_ids():
        job = svc.jobs.get(jid)
        if job is None:
            continue
        if auth_manager is not None and auth_manager.enabled and not auth_manager.can_access(user, job.owner):
            continue
        result.append({
            "job_id": job.job_id,
            "status": job.status,
            "job_type": job.job_type,
            "owner": job.owner,
            "progress": job.progress,
            "created_at": job.created_at,
            "image_urls": _sign_image_urls(svc, job.image_urls),
        })
    result.sort(key=lambda x: x["created_at"], reverse=True)
    return {"jobs": result, "count": len(result)}


@app.get("/status/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str, user: UserContext = Depends(get_current_user)):
    """Retrieve the current status of a job with freshly signed artifact URLs."""
    svc = _require_service()
    job = svc.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    _check_job_access(user, job)
    return _sign_job_artifacts(svc, job)


@app.post("/submit", response_model=JobSubmissionResponse)
async def submit_job(
    request: ImageGenerationRequest,
    user: UserContext = Depends(get_current_user),
):
    """Submit a text-to-image generation job."""
    return _submit_generation(_require_service(), user, request, "text2img")


@app.post("/submit_img2img", response_model=JobSubmissionResponse)
async def submit_img2img_job(
    request: ImageToImageRequest,
    user: UserContext = Depends(get_current_user),
):
    """Submit an image-to-image generation job."""
    svc = _require_service()
    if svc.get_upload_path(request.init_image_id) is None:
        raise HTTPException(
            status_code=400,
            detail=f"Init image '{request.init_image_id}' not found. Upload first.",
        )
    return _submit_generation(svc, user, request, "img2img")


@app.post("/submit_inpainting", response_model=JobSubmissionResponse)
async def submit_inpainting_job(
    request: InpaintingRequest,
    user: UserContext = Depends(get_current_user),
):
    """Submit a mask-guided inpainting job."""
    svc = _require_service()
    if svc.get_upload_path(request.init_image_id) is None:
        raise HTTPException(
            status_code=400,
            detail=f"Init image '{request.init_image_id}' not found. Upload first.",
        )
    if svc.get_mask_path(request.mask_image_id) is None:
        raise HTTPException(
            status_code=400,
            detail=f"Mask '{request.mask_image_id}' not found. Upload first.",
        )
    return _submit_generation(svc, user, request, "inpainting")


@app.post("/submit_outpainting", response_model=JobSubmissionResponse)
async def submit_outpainting_job(
    request: OutpaintingRequest,
    user: UserContext = Depends(get_current_user),
):
    """Submit an outpainting job that expands an existing image outward."""
    svc = _require_service()
    if svc.get_upload_path(request.init_image_id) is None:
        raise HTTPException(
            status_code=400,
            detail=f"Init image '{request.init_image_id}' not found. Upload first.",
        )
    return _submit_generation(svc, user, request, "outpainting")


@app.post("/upload_mask")
async def upload_mask(
    file: UploadFile = File(...),
    user: UserContext = Depends(get_current_user),
):
    """Upload a mask image (any type). Returns ``mask_id`` for inpainting requests."""
    svc = _require_service()
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Mask must be an image.")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Maximum 10 MB.")

    try:
        img = _safe_open_image(contents)
        mask = img.convert("L")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid mask image.")

    mask_id = str(uuid.uuid4())
    svc.save_mask(mask, mask_id)
    return {
        "mask_id": mask_id,
        "url": sign_url(svc.config, f"/uploads/mask_{mask_id}"),
    }


@app.get("/v1/nodes")
async def list_workflow_nodes() -> Dict:
    """Declarative schemas used by workflow UIs to render built-in and community nodes."""
    return {"nodes": node_specs(), "api_version": 1}


@app.post("/v1/nodes/openai_compatible/models")
async def discover_openai_compatible_models(
    request: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Discover remote models without persisting credentials in the workflow."""
    try:
        return {"models": list_remote_models(request)}
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/v1/nodes/reload")
async def reload_workflow_nodes(user: UserContext = Depends(get_current_user)) -> Dict:
    """Reload trusted Python community plugins after an administrator changes them."""
    _require_admin(user)
    svc = _require_service()
    plugin_config = svc.config.get("plugins", {})
    if not plugin_config.get("enabled", False):
        raise HTTPException(status_code=400, detail="Enable plugins.enabled before reloading plugins.")
    errors = get_node_registry().reload_plugins(plugin_config.get("paths", ["./nodes"]))
    return {"nodes": node_specs(), "errors": errors}


# ---------------------------------------------------------------------------
# Model configuration administration (used by the /settings UI)
# ---------------------------------------------------------------------------

def _validate_model_key(model_key: str) -> str:
    if not 1 <= len(model_key) <= 64 or not re.match(r"^[A-Za-z0-9_.-]+$", model_key):
        raise HTTPException(
            status_code=400,
            detail="Model key must be 1-64 letters, digits, underscores, dots, or hyphens.",
        )
    return model_key


@app.get("/v1/model-configs")
async def list_model_configs(user: UserContext = Depends(get_current_user)) -> Dict:
    """Admin: return raw model configuration entries plus available adapter types."""
    _require_admin(user)
    svc = _require_service()
    return {
        "models": {key: dict(info) for key, info in svc.models_config.items()},
        "adapters": svc.registry.list_types(),
        "default_model": svc.default_model,
    }


@app.put("/v1/model-configs/{model_key}")
async def upsert_model_config(
    model_key: str,
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: create or replace one model configuration entry."""
    _require_admin(user)
    svc = _require_service()
    _validate_model_key(model_key)

    name = str(payload.get("name", "")).strip()
    model_type = str(payload.get("type", "")).strip()
    if not name:
        raise HTTPException(status_code=400, detail="Model 'name' (repository or path) is required.")
    if not model_type:
        raise HTTPException(status_code=400, detail="Model 'type' is required.")
    if svc.registry.try_get(model_type) is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown adapter type '{model_type}'. "
                f"Available: {', '.join(svc.registry.list_types())}"
            ),
        )

    config: Dict[str, Any] = {
        str(key): value for key, value in payload.items() if key not in ("name", "type")
    }
    config["name"] = name
    config["type"] = model_type

    if config.get("custom_pipeline"):
        raise HTTPException(
            status_code=400,
            detail="custom_pipeline is not allowed through the settings UI.",
        )

    if model_type == "openai_image":
        base_url = str(config.get("base_url", "") or "").strip()
        if base_url:
            parsed = urlparse(base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise HTTPException(
                    status_code=400,
                    detail="base_url must be an absolute HTTP or HTTPS URL.",
                )
        api_key_env = str(config.get("api_key_env", "") or "").strip()
        if api_key_env and (
            not api_key_env.replace("_", "").isalnum() or api_key_env[0].isdigit()
        ):
            raise HTTPException(
                status_code=400, detail="api_key_env is not a valid environment variable name."
            )

    previous = svc.models_config.get(model_key)
    svc.models_config[model_key] = config
    svc.config.setdefault("models", {})[model_key] = config
    try:
        save_config(svc.config)
    except Exception as error:
        if previous is None:
            svc.models_config.pop(model_key, None)
            svc.config.get("models", {}).pop(model_key, None)
        else:
            svc.models_config[model_key] = previous
            svc.config["models"][model_key] = previous
        raise HTTPException(
            status_code=500, detail=f"Could not save configuration: {error}"
        ) from error

    if previous != config and model_key in svc.pipelines:
        svc.unload_model(model_key)
    return {"key": model_key, **config}


@app.delete("/v1/model-configs/{model_key}")
async def delete_model_config(
    model_key: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: remove a model configuration and unload any stale pipeline."""
    _require_admin(user)
    svc = _require_service()
    _validate_model_key(model_key)
    if model_key not in svc.models_config:
        raise HTTPException(status_code=404, detail=f"Model '{model_key}' is not configured.")

    previous = svc.models_config.pop(model_key)
    had_default = svc.default_model == model_key
    new_default: Optional[str] = svc.default_model
    if had_default:
        new_default = next(iter(svc.models_config), None)
        svc.default_model = new_default
        if new_default:
            svc.config["default_model"] = new_default
        else:
            svc.config.pop("default_model", None)
    svc.config.get("models", {}).pop(model_key, None)
    try:
        save_config(svc.config)
    except Exception as error:
        svc.models_config[model_key] = previous
        svc.config.setdefault("models", {})[model_key] = previous
        raise HTTPException(
            status_code=500, detail=f"Could not save configuration: {error}"
        ) from error
    svc.unload_model(model_key)
    return {"status": "deleted", "key": model_key, "default_model": svc.default_model}


@app.post("/v1/model-configs/{model_key}/download")
async def download_model_config(
    model_key: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: enqueue a background download for a configured model."""
    _require_admin(user)
    svc = _require_service()
    if model_key not in svc.models_config:
        raise HTTPException(status_code=404, detail=f"Model '{model_key}' is not configured.")
    job = svc.start_download([model_key])
    return {"download_job": job}


# ---------------------------------------------------------------------------
# Node pack installation from git repositories
# ---------------------------------------------------------------------------

def _resolve_install_dir(svc: ImageGenService) -> Path:
    plugins_cfg = svc.config.get("plugins") or {}
    install_dir = Path(plugins_cfg.get("install_dir") or "./nodes/installed").expanduser()
    return install_dir.resolve()


_DEFAULT_GIT_HOSTS = ("github.com", "gitlab.com", "bitbucket.org", "codeberg.org")

def _allowed_git_hosts(svc: ImageGenService) -> tuple[str, ...]:
    """Resolve the repository hosts node packs may be cloned from.

    ``git clone`` executes code at install time, so the admin-gated install
    endpoint is hardened by only accepting repositories on an allowlist of
    well-known forges. Operators can extend the list via
    ``plugins.allowed_git_hosts`` when they run a private mirror.
    """
    plugins_cfg = svc.config.get("plugins") or {}
    hosts = plugins_cfg.get("allowed_git_hosts")
    if isinstance(hosts, list) and hosts:
        cleaned = tuple(str(host).strip().lower() for host in hosts if str(host).strip())
        if cleaned:
            return cleaned
    return _DEFAULT_GIT_HOSTS

def _validate_pack_name(name: str) -> str:
    # Reject any name that could resolve outside the install directory: the
    # regex alone would accept "." and "..", and ``install_dir / ".."`` resolves
    # to the parent. Uninstall then calls ``shutil.rmtree`` on that path, so a
    # ".." name would delete the directory ABOVE the install dir (CWE-22).
    if (
        not re.match(r"^[A-Za-z0-9_.-]{1,64}$", name)
        or name in {".", ".."}
        or name.strip(".") == ""
    ):
        raise HTTPException(
            status_code=400,
            detail="Pack name must be 1-64 letters, digits, underscores, dots, or hyphens "
            "and cannot be '.' or '..'.",
        )
    return name


@app.get("/v1/nodes/packs")
async def list_node_packs(user: UserContext = Depends(get_current_user)) -> Dict:
    """Admin: enumerate installed node pack directories."""
    _require_admin(user)
    svc = _require_service()
    plugins_cfg = svc.config.get("plugins") or {}
    install_dir = _resolve_install_dir(svc)
    configured_paths = {str(Path(path).expanduser().resolve()) for path in (plugins_cfg.get("paths") or [])}

    packs = []
    if install_dir.is_dir():
        for entry in sorted(install_dir.iterdir(), key=lambda item: item.name.lower()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            packs.append({
                "name": entry.name,
                "path": str(entry),
                "in_paths": str(entry) in configured_paths,
            })
    return {"packs": packs, "install_dir": str(install_dir)}


@app.post("/v1/nodes/install")
async def install_node_pack(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: shallow-clone a trusted Python node pack from an https git repository."""
    _require_admin(user)
    svc = _require_service()

    url = str(payload.get("url", "")).strip()
    if not url:
        raise HTTPException(status_code=400, detail="Repository URL is required.")
    if not url.startswith("https://"):
        raise HTTPException(
            status_code=400, detail="Only https:// repository URLs are supported."
        )

    repository_host = (urlparse(url).hostname or "").lower()
    allowed_hosts = _allowed_git_hosts(svc)
    if repository_host not in allowed_hosts:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Repository host '{repository_host or url}' is not allowed. "
                f"Allowed hosts: {', '.join(allowed_hosts)}. "
                "Extend via plugins.allowed_git_hosts in settings."
            ),
        )

    raw_name = str(payload.get("name", "")).strip()
    if not raw_name:
        raw_name = url.rstrip("/").rsplit("/", 1)[-1]
        if raw_name.endswith(".git"):
            raw_name = raw_name[:-4]
    name = _validate_pack_name(raw_name)

    install_dir = _resolve_install_dir(svc)
    install_dir.mkdir(parents=True, exist_ok=True)
    target = install_dir / name
    if target.exists():
        raise HTTPException(
            status_code=409,
            detail=f"A pack directory already exists at {target}. Choose another name or uninstall first.",
        )

    def _clone() -> None:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(target)],
            capture_output=True, timeout=300, text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "git clone failed").strip()
            raise RuntimeError(detail[:800])

    try:
        await asyncio.to_thread(_clone)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail="git is not available on the server; install git to use node-pack installation.",
        ) from error
    except RuntimeError as error:
        raise HTTPException(status_code=400, detail=f"Clone failed: {error}") from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Install failed: {error}") from error

    plugins_cfg = svc.config.setdefault("plugins", {})
    paths = plugins_cfg.setdefault("paths", ["./nodes"])
    target_str = str(target)
    if target_str not in paths:
        paths.append(target_str)
    try:
        save_config(svc.config)
    except Exception as error:
        logger.warning(f"Node pack installed but paths could not be persisted: {error}")

    errors: list = []
    if plugins_cfg.get("enabled"):
        errors = get_node_registry().reload_plugins(paths)

    return {
        "installed_path": target_str,
        "name": name,
        "errors": errors,
        "nodes": node_specs() if plugins_cfg.get("enabled") else [],
    }


@app.delete("/v1/nodes/install/{name}")
async def uninstall_node_pack(
    name: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: remove an installed node pack directory and detach its path."""
    _require_admin(user)
    svc = _require_service()
    _validate_pack_name(name)

    install_dir = _resolve_install_dir(svc)
    target = (install_dir / name).resolve()
    # Belt-and-suspenders: even with the name validated above, never rmtree a
    # path that is not a direct child of the install dir.
    if target.parent != install_dir.resolve():
        raise HTTPException(status_code=400, detail="Refusing to remove a pack outside the install directory.")
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"No installed pack named '{name}'.")

    try:
        shutil.rmtree(target)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not remove pack: {error}"
        ) from error

    plugins_cfg = svc.config.setdefault("plugins", {})
    paths = plugins_cfg.setdefault("paths", ["./nodes"])
    target_str = str(target)
    if target_str in paths:
        paths.remove(target_str)
        try:
            save_config(svc.config)
        except Exception as error:
            logger.warning(f"Pack removed but paths could not be persisted: {error}")

    errors: list = []
    if plugins_cfg.get("enabled"):
        errors = get_node_registry().reload_plugins(paths)

    return {"status": "removed", "name": name, "errors": errors}


# ---------------------------------------------------------------------------
# Sub-workflow storage: save a workflow, expose it as a reusable node, and
# optionally make it callable from the Studio editor's generation panel.
# ---------------------------------------------------------------------------

_SUBWORKFLOW_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_VALID_PORT_KINDS = {"text", "model", "image", "params", "number", "boolean", "json", "any"}
_EDITOR_INPUT_ALIASES = (
    "prompt", "negative_prompt", "init_image_id", "mask_image_id", "seed",
    "width", "height", "num_inference_steps", "guidance_scale",
    "strength", "sampler", "num_images_per_prompt",
)


def _subworkflow_dir() -> Path:
    svc = _require_service()
    configured = (svc.config.get("subworkflows") or {}).get("dir")
    if configured:
        return Path(str(configured)).expanduser().resolve()
    return (Path.cwd() / "workflows").resolve()


def _sanitize_subworkflow_id(value: Any) -> str:
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail="Sub-workflow id must be a string.")
    value = value.strip()
    if not _SUBWORKFLOW_ID_PATTERN.match(value):
        raise HTTPException(
            status_code=400,
            detail="Sub-workflow id must be 1-64 characters using A-Z, a-z, 0-9, '_' or '-'.",
        )
    return value


def _subworkflow_path(sub_id: str) -> Path:
    return _subworkflow_dir() / f"{sub_id}.json"


def _subworkflow_node_type(sub_id: str) -> str:
    base = re.sub(r"[^a-z0-9_]", "_", sub_id.lower())
    name = f"subworkflow_{base}"[:64]
    if not re.match(r"^[a-z][a-z0-9_]{1,63}$", name):
        raise ValueError(f"Sub-workflow id '{sub_id}' does not produce a valid node type.")
    return name


def _iter_subworkflows() -> list:
    directory = _subworkflow_dir()
    if not directory.is_dir():
        return []
    result = []
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        except Exception:
            logger.warning(f"Could not parse sub-workflow file {path}", exc_info=True)
            continue
        if isinstance(data, dict) and data.get("id"):
            result.append(data)
    return result


def _write_subworkflow(data: Dict[str, Any]) -> None:
    directory = _subworkflow_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = _subworkflow_path(data["id"])
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    temporary.replace(path)


def _register_subworkflow_node(data: Dict[str, Any]) -> None:
    """Turn a saved sub-workflow record into a live registry node."""
    from .nodes.base import NodePort, NodeSpec
    from .nodes.registry import get_node_registry
    from .nodes.subworkflow import SubWorkflowNode

    sub_id = _sanitize_subworkflow_id(data.get("id", ""))
    type_name = _subworkflow_node_type(sub_id)

    inputs = []
    for mapping in data.get("inputs") or []:
        slot = mapping.get("slot") or ""
        if not re.match(r"^[A-Za-z][A-Za-z0-9_]{0,63}$", str(slot)):
            continue
        kind = mapping.get("kind", "text")
        if kind not in _VALID_PORT_KINDS:
            kind = "text"
        try:
            inputs.append(NodePort(
                slot=slot,
                label=str(mapping.get("label") or slot),
                kind=kind,
                required=bool(mapping.get("required", False)),
            ))
        except Exception:
            logger.warning(
                f"Skipping invalid input port on sub-workflow '{sub_id}': {mapping!r}"
            )

    outputs = []
    for mapping in data.get("outputs") or []:
        slot = mapping.get("slot") or ""
        if not re.match(r"^[A-Za-z][A-Za-z0-9_]{0,63}$", str(slot)):
            continue
        kind = mapping.get("kind", "text")
        if kind not in _VALID_PORT_KINDS:
            kind = "text"
        try:
            outputs.append(NodePort(
                slot=slot,
                label=str(mapping.get("label") or slot),
                kind=kind,
            ))
        except Exception:
            logger.warning(
                f"Skipping invalid output port on sub-workflow '{sub_id}': {mapping!r}"
            )

    spec = NodeSpec(
        type=type_name,
        title=str(data.get("name") or sub_id),
        category="Sub-workflows",
        icon="📦",
        color="#0ea5e9",
        description=str(data.get("description") or "Composite workflow node."),
        inputs=inputs,
        outputs=outputs,
        fields=[],
        origin="subworkflow",
    )
    handler = SubWorkflowNode(spec, data, origin="subworkflow")
    get_node_registry().register_instance(handler, origin="subworkflow")


def _reload_subworkflow_nodes() -> int:
    """Register every saved sub-workflow as a node, replacing prior registrations."""
    from .nodes.registry import get_node_registry

    registry = get_node_registry()
    registry.unregister_by_origin("subworkflow")
    count = 0
    for data in _iter_subworkflows():
        try:
            _register_subworkflow_node(data)
            count += 1
        except Exception as error:
            logger.warning(f"Could not register sub-workflow '{data.get('id')}': {error}")
    return count


def _normalize_subworkflow(sub_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize an incoming sub-workflow payload."""
    definition = payload.get("definition")
    if not isinstance(definition, dict) or not isinstance(definition.get("nodes"), list):
        raise HTTPException(
            status_code=400,
            detail="Sub-workflow 'definition' must be an object with a 'nodes' array.",
        )
    if not definition["nodes"]:
        raise HTTPException(status_code=400, detail="Sub-workflow definition has no nodes.")
    try:
        workflow = WorkflowDefinition(**definition)
    except Exception as error:
        raise HTTPException(
            status_code=400, detail=f"Workflow definition is invalid: {error}"
        ) from error

    node_ids = {node.id for node in workflow.nodes}
    inputs_raw = payload.get("inputs") or []
    outputs_raw = payload.get("outputs") or []
    if not isinstance(inputs_raw, list) or not isinstance(outputs_raw, list):
        raise HTTPException(status_code=400, detail="'inputs' and 'outputs' must be arrays.")

    validated_inputs = []
    for index, mapping in enumerate(inputs_raw):
        if not isinstance(mapping, dict):
            raise HTTPException(status_code=400, detail=f"inputs[{index}] must be an object.")
        node_id = mapping.get("node_id")
        if node_id not in node_ids:
            raise HTTPException(
                status_code=400,
                detail=f"inputs[{index}] references unknown node '{node_id}'.",
            )
        slot = mapping.get("slot") or mapping.get("field")
        if not isinstance(slot, str) or not re.match(r"^[A-Za-z][A-Za-z0-9_]{0,63}$", slot):
            raise HTTPException(
                status_code=400,
                detail=f"inputs[{index}] slot '{slot}' is invalid.",
            )
        kind = mapping.get("kind", "text")
        if kind not in _VALID_PORT_KINDS:
            raise HTTPException(
                status_code=400,
                detail=f"inputs[{index}] kind '{kind}' is not supported.",
            )
        alias = mapping.get("map_editor_input")
        if alias is not None and alias not in _EDITOR_INPUT_ALIASES:
            raise HTTPException(
                status_code=400,
                detail=f"inputs[{index}] map_editor_input '{alias}' is not a known editor input.",
            )
        validated_inputs.append({
            "slot": slot,
            "label": str(mapping.get("label") or slot),
            "kind": kind,
            "node_id": node_id,
            "field": str(mapping.get("field") or "text"),
            "required": bool(mapping.get("required", False)),
            "default": mapping.get("default"),
            "map_editor_input": alias,
        })

    validated_outputs = []
    for index, mapping in enumerate(outputs_raw):
        if not isinstance(mapping, dict):
            raise HTTPException(status_code=400, detail=f"outputs[{index}] must be an object.")
        node_id = mapping.get("node_id")
        if node_id not in node_ids:
            raise HTTPException(
                status_code=400,
                detail=f"outputs[{index}] references unknown node '{node_id}'.",
            )
        slot = mapping.get("slot") or mapping.get("port")
        if not isinstance(slot, str) or not re.match(r"^[A-Za-z][A-Za-z0-9_]{0,63}$", slot):
            raise HTTPException(
                status_code=400,
                detail=f"outputs[{index}] slot '{slot}' is invalid.",
            )
        kind = mapping.get("kind", "text")
        if kind not in _VALID_PORT_KINDS:
            raise HTTPException(
                status_code=400,
                detail=f"outputs[{index}] kind '{kind}' is not supported.",
            )
        validated_outputs.append({
            "slot": slot,
            "label": str(mapping.get("label") or slot),
            "kind": kind,
            "node_id": node_id,
            "port": str(mapping.get("port") or "result"),
        })

    editor_cfg = payload.get("editor") or {}
    if not isinstance(editor_cfg, dict):
        editor_cfg = {}

    editor_enabled = bool(editor_cfg.get("enabled", False))
    if editor_enabled:
        terminal_types = {"output", "text_output", "image_preview"}
        if not any(node.type in terminal_types for node in workflow.nodes):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Editor-callable sub-workflows must contain at least one of: "
                    "Output, Text Output, or Image Preview node."
                ),
            )

    return {
        "id": sub_id,
        "name": str(payload.get("name") or sub_id).strip()[:64] or sub_id,
        "description": str(payload.get("description") or "").strip()[:512],
        "definition": definition,
        "inputs": validated_inputs,
        "outputs": validated_outputs,
        "editor": {
            "enabled": bool(editor_cfg.get("enabled", False)),
            "prompt_slot": str(editor_cfg.get("prompt_slot") or ""),
            "image_slot": str(editor_cfg.get("image_slot") or ""),
        },
        "updated_at": time.time(),
        "created_at": payload.get("created_at") or time.time(),
    }


def _apply_subworkflow_inputs(
    workflow: WorkflowDefinition,
    mappings: list,
    payload: Dict[str, Any],
) -> None:
    """Override node param fields from an incoming payload using the mapping."""
    for node in workflow.nodes:
        for mapping in mappings:
            if mapping.get("node_id") != node.id:
                continue
            slot = mapping.get("slot")
            field_key = mapping.get("field", "text")
            value = None
            alias = mapping.get("map_editor_input")
            if alias and payload.get(alias) is not None:
                value = payload[alias]
            elif slot in payload and payload.get(slot) is not None:
                value = payload[slot]
            elif mapping.get("default") is not None:
                value = mapping["default"]
            if value is None:
                continue
            node.params[field_key] = value


@app.get("/v1/subworkflows")
async def list_subworkflows() -> Dict:
    """List saved sub-workflows (definitions omitted to keep responses small)."""
    directory = _subworkflow_dir()
    entries = [
        {key: value for key, value in data.items() if key != "definition"}
        for data in _iter_subworkflows()
    ]
    return {"subworkflows": entries, "directory": str(directory)}


@app.get("/v1/subworkflows/{sub_id}")
async def get_subworkflow(
    sub_id: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: fetch a single saved sub-workflow including its full definition.

    Definitions may embed per-node secrets (for example an API key env name), so
    the raw JSON is restricted to administrators. The editor only needs the
    ``/v1/subworkflows`` list endpoint, which omits the definition.
    """
    _require_admin(user)
    sub_id = _sanitize_subworkflow_id(sub_id)
    path = _subworkflow_path(sub_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sub-workflow '{sub_id}' not found.")
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not read sub-workflow: {error}"
        ) from error


@app.post("/v1/subworkflows")
async def create_subworkflow(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: save a new sub-workflow and register it as a workflow node."""
    _require_admin(user)
    _require_service()
    raw_id = payload.get("id") or uuid.uuid4().hex[:12]
    sub_id = _sanitize_subworkflow_id(raw_id)
    if _subworkflow_path(sub_id).exists():
        raise HTTPException(
            status_code=409,
            detail=f"Sub-workflow '{sub_id}' already exists. Use PUT to update it.",
        )
    data = _normalize_subworkflow(sub_id, payload)
    try:
        _write_subworkflow(data)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not save sub-workflow: {error}"
        ) from error
    try:
        _register_subworkflow_node(data)
    except Exception as error:
        logger.warning(f"Sub-workflow saved but node registration failed: {error}")
    return data


@app.put("/v1/subworkflows/{sub_id}")
async def update_subworkflow(
    sub_id: str,
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: replace an existing sub-workflow and re-register its node."""
    _require_admin(user)
    _require_service()
    sub_id = _sanitize_subworkflow_id(sub_id)
    path = _subworkflow_path(sub_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sub-workflow '{sub_id}' not found.")
    previous: Optional[Dict[str, Any]] = None
    try:
        with path.open("r", encoding="utf-8") as stream:
            previous = json.load(stream)
    except Exception:
        previous = None
    data = _normalize_subworkflow(sub_id, payload)
    if previous and previous.get("created_at"):
        data["created_at"] = previous["created_at"]
    try:
        _write_subworkflow(data)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not save sub-workflow: {error}"
        ) from error
    try:
        _register_subworkflow_node(data)
    except Exception as error:
        logger.warning(f"Sub-workflow updated but node registration failed: {error}")
    return data


@app.delete("/v1/subworkflows/{sub_id}")
async def delete_subworkflow(
    sub_id: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: remove a sub-workflow and unregister its node."""
    _require_admin(user)
    _require_service()
    sub_id = _sanitize_subworkflow_id(sub_id)
    path = _subworkflow_path(sub_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Sub-workflow '{sub_id}' not found.")
    try:
        path.unlink()
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not delete sub-workflow: {error}"
        ) from error
    _reload_subworkflow_nodes()
    return {"status": "deleted", "id": sub_id}


@app.post("/v1/subworkflows/{sub_id}/run", response_model=JobSubmissionResponse)
async def run_subworkflow(
    sub_id: str,
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> JobSubmissionResponse:
    """Execute an editor-enabled sub-workflow and return a standard job id.

    The Studio editor calls this to run a saved workflow (with its own prompt,
    image, and generation params) exactly like a regular generation. Payload
    keys are matched to declared input slots either by name or by the mapping's
    ``map_editor_input`` alias.
    """
    svc = _require_service()
    sub_id = _sanitize_subworkflow_id(sub_id)
    path = _subworkflow_path(sub_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Sub-workflow '{sub_id}' not found.")
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not read sub-workflow: {error}"
        ) from error

    if not (data.get("editor") or {}).get("enabled"):
        raise HTTPException(
            status_code=400,
            detail="This sub-workflow is not marked editor-callable.",
        )

    try:
        workflow = WorkflowDefinition(**(data.get("definition") or {}))
    except Exception as error:
        raise HTTPException(
            status_code=400, detail=f"Sub-workflow definition is invalid: {error}"
        ) from error

    _apply_subworkflow_inputs(workflow, data.get("inputs") or [], payload or {})

    try:
        validate_workflow(workflow)
    except WorkflowValidationError as error:
        raise HTTPException(status_code=400, detail=f"Sub-workflow invalid: {error}") from error

    if auth_manager is not None and auth_manager.enabled:
        auth_manager.enforce_quota(user.user_id)
    job_id = str(uuid.uuid4())
    created_at = time.time()
    owner_id = user.user_id if (auth_manager is not None and auth_manager.enabled) else None
    svc.jobs.add(JobStatus(
        job_id=job_id,
        status="pending",
        created_at=created_at,
        expires_at=created_at + svc.file_retention_time,
        request_details=redact_workflow(workflow),
        owner=owner_id,
    ))
    if not svc.submit_workflow(job_id, workflow, owner=owner_id):
        svc.jobs.delete(job_id)
        raise HTTPException(status_code=429, detail="Per-user concurrent job limit reached.")
    return JobSubmissionResponse(job_id=job_id)


@app.post("/v1/workflows/submit", response_model=JobSubmissionResponse)
async def submit_workflow(
    workflow: WorkflowDefinition,
    user: UserContext = Depends(get_current_user),
):
    """Validate, enqueue, execute, and generate a registry-driven workflow."""
    svc = _require_service()
    try:
        validate_workflow(workflow)
    except WorkflowValidationError as error:
        raise HTTPException(status_code=400, detail=f"Workflow invalid: {error}")

    if auth_manager is not None and auth_manager.enabled:
        auth_manager.enforce_quota(user.user_id)
    job_id = str(uuid.uuid4())
    created_at = time.time()
    owner_id = user.user_id if (auth_manager is not None and auth_manager.enabled) else None
    svc.jobs.add(JobStatus(
        job_id=job_id, status="pending", created_at=created_at,
        expires_at=created_at + svc.file_retention_time,
        request_details=redact_workflow(workflow), owner=owner_id,
    ))
    if not svc.submit_workflow(job_id, workflow, owner=owner_id):
        svc.jobs.delete(job_id)
        raise HTTPException(status_code=429, detail="Per-user concurrent job limit reached.")
    return JobSubmissionResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# Workflow projects: server-persisted workflow documents with card CRUD.
# Each project stores a full workflow document (nodes + viewport) so the
# editor can save/restore named projects instead of a single local draft.
# ---------------------------------------------------------------------------

_PROJECT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _project_dir() -> Path:
    svc = _require_service()
    configured = (svc.config.get("projects") or {}).get("dir")
    if configured:
        return Path(str(configured)).expanduser().resolve()
    return (Path.cwd() / "projects").resolve()


def _sanitize_project_id(value: Any) -> str:
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail="Project id must be a string.")
    value = value.strip()
    if not _PROJECT_ID_PATTERN.match(value):
        raise HTTPException(
            status_code=400,
            detail="Project id must be 1-64 characters using A-Z, a-z, 0-9, '_' or '-'.",
        )
    return value


def _project_path(project_id: str) -> Path:
    return _project_dir() / f"{project_id}.json"


def _iter_projects() -> list:
    directory = _project_dir()
    if not directory.is_dir():
        return []
    result = []
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        except Exception:
            logger.warning(f"Could not parse project file {path}", exc_info=True)
            continue
        if isinstance(data, dict) and data.get("id"):
            result.append(data)
    return result


def _write_project(data: Dict[str, Any]) -> None:
    directory = _project_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = _project_path(data["id"])
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    temporary.replace(path)


def _normalize_project(project_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an incoming project payload and normalize its stored shape."""
    workflow = payload.get("workflow")
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        raise HTTPException(
            status_code=400,
            detail="Project 'workflow' must be an object with a 'nodes' array.",
        )
    name = str(payload.get("name") or project_id).strip()[:80] or project_id
    return {
        "id": project_id,
        "name": name,
        "description": str(payload.get("description") or "").strip()[:512],
        "workflow": workflow,
        "created_at": payload.get("created_at") or time.time(),
        "updated_at": time.time(),
    }


@app.get("/v1/workflow-projects")
async def list_workflow_projects() -> Dict:
    """List saved workflow projects as lightweight cards (workflow bodies omitted)."""
    projects = []
    for data in _iter_projects():
        workflow = data.get("workflow") or {}
        nodes = workflow.get("nodes") if isinstance(workflow, dict) else []
        projects.append({
            "id": data.get("id"),
            "name": data.get("name") or data.get("id"),
            "description": data.get("description") or "",
            "node_count": len(nodes) if isinstance(nodes, list) else 0,
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
        })
    projects.sort(key=lambda item: item.get("updated_at") or 0, reverse=True)
    return {"projects": projects, "directory": str(_project_dir())}


@app.get("/v1/workflow-projects/{project_id}")
async def get_workflow_project(
    project_id: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: fetch a single workflow project including its full workflow document.

    A project stores the complete workflow body, which can embed per-node
    secrets (for example an OpenAI-compatible node's ``api_key`` field). Raw
    project JSON is therefore restricted to administrators, matching
    ``GET /v1/subworkflows/{id}``. The editor's card grid only needs the
    ``/v1/workflow-projects`` list endpoint, which omits the workflow body.
    """
    _require_admin(user)
    project_id = _sanitize_project_id(project_id)
    path = _project_path(project_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not read project: {error}"
        ) from error


@app.post("/v1/workflow-projects")
async def create_workflow_project(
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: create a new workflow project."""
    _require_admin(user)
    _require_service()
    raw_id = payload.get("id") or uuid.uuid4().hex[:12]
    project_id = _sanitize_project_id(raw_id)
    if _project_path(project_id).exists():
        raise HTTPException(
            status_code=409,
            detail=f"Project '{project_id}' already exists. Use PUT to update it.",
        )
    data = _normalize_project(project_id, payload)
    try:
        _write_project(data)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not save project: {error}"
        ) from error
    return data


@app.put("/v1/workflow-projects/{project_id}")
async def update_workflow_project(
    project_id: str,
    payload: Dict[str, Any],
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: replace an existing workflow project (preserving its created_at)."""
    _require_admin(user)
    _require_service()
    project_id = _sanitize_project_id(project_id)
    path = _project_path(project_id)
    created_at = None
    if path.is_file():
        try:
            with path.open("r", encoding="utf-8") as stream:
                created_at = (json.load(stream) or {}).get("created_at")
        except Exception:
            created_at = None
    data = _normalize_project(project_id, payload)
    if created_at:
        data["created_at"] = created_at
    try:
        _write_project(data)
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not save project: {error}"
        ) from error
    return data


@app.delete("/v1/workflow-projects/{project_id}")
async def delete_workflow_project(
    project_id: str,
    user: UserContext = Depends(get_current_user),
) -> Dict:
    """Admin: remove a workflow project."""
    _require_admin(user)
    _require_service()
    project_id = _sanitize_project_id(project_id)
    path = _project_path(project_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    try:
        path.unlink()
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Could not delete project: {error}"
        ) from error
    return {"status": "deleted", "id": project_id}


# ---------------------------------------------------------------------------
# Websocket progress stream
# ---------------------------------------------------------------------------

@app.websocket("/ws/{job_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    job_id: str,
    api_key: Optional[str] = None,
):
    """Real-time job progress stream. Clients may send "cancel" to abort.

    The stream is gated by the same ownership rule as every other job
    endpoint: when auth is enabled, the caller must be able to access the
    job's owner. Browsers cannot set custom headers on WebSocket upgrades,
    so the API key is accepted via the ``api_key`` query parameter (an
    ``Authorization: Bearer`` header is also honored for non-browser clients).
    """
    if service is None:
        await websocket.close(code=1011, reason="Service not initialized")
        return

    job = service.jobs.get(job_id)
    if job is None:
        await websocket.close(code=1008, reason="Job not found")
        return

    if auth_manager is not None:
        # Prefer the HttpOnly session cookie (password-authenticated browsers),
        # then fall back to the api_key query param / Bearer header for headless
        # clients. Accepting the cookie keeps the long-lived token out of the URL
        # (and therefore out of access logs, proxies, and browser history).
        user = auth_manager.resolve_session(websocket.cookies.get(SESSION_COOKIE_NAME))
        if user is None:
            token = _extract_api_token(api_key, websocket.headers.get("authorization"))
            try:
                user = auth_manager.resolve(token)
            except Exception:
                await websocket.close(code=1008, reason="Unauthorized")
                return
        if not auth_manager.can_access(user, job.owner):
            await websocket.close(code=1008, reason="Forbidden")
            return

    await service.ws_manager.connect(job_id, websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "cancel":
                service.cancel_job(job_id)
    except WebSocketDisconnect:
        pass
    finally:
        await service.ws_manager.disconnect(job_id, websocket)


# ---------------------------------------------------------------------------
# Upload / Download
# ---------------------------------------------------------------------------

@app.post("/upload")
async def upload_image(
    file: UploadFile = File(...),
    user: UserContext = Depends(get_current_user),
):
    """Upload an image for img2img. Returns an ``image_id`` to reference in requests."""
    svc = _require_service()
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Maximum 10 MB.")

    try:
        img = _safe_open_image(contents).convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    image_id = str(uuid.uuid4())
    svc.save_upload(img, image_id)
    return {
        "image_id": image_id,
        "url": sign_url(svc.config, f"/uploads/{image_id}"),
    }


@app.get("/uploads/{image_id}")
async def serve_uploaded_image(
    image_id: str,
    sig: Optional[str] = None,
    exp: Optional[str] = None,
):
    """Serve an uploaded image.

    When auth is enabled this route requires a valid HMAC signature produced by
    ``POST /upload`` / ``POST /upload_mask``; without one the caller is rejected
    even if they know the UUID. When auth is disabled the check is a no-op and
    the historical "public + unguessable UUID" model applies.
    """
    svc = _require_service()
    if not verify_signed_url(svc.config, f"/uploads/{image_id}", sig, exp):
        raise HTTPException(status_code=403, detail="Invalid or expired artifact URL.")
    # Mask IDs are prefixed at storage time; the route accepts both plain image
    # IDs (init images) and ``mask_`` IDs (masks) so the frontend only needs one
    # URL pattern.
    if image_id.startswith("mask_"):
        filepath = svc.get_mask_path(image_id[len("mask_"):])
    else:
        filepath = svc.get_upload_path(image_id)
    if filepath is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    return FileResponse(path=filepath, media_type="image/png")


@app.get("/download/{job_id}/{image_index}")
async def download_image(
    job_id: str,
    image_index: int,
    sig: Optional[str] = None,
    exp: Optional[str] = None,
):
    """Download a generated image.

    When auth is enabled this route requires a valid HMAC signature produced by
    ``GET /status/{job_id}`` / ``GET /v1/jobs`` / the WebSocket progress stream.
    """
    svc = _require_service()
    if not verify_signed_url(svc.config, f"/download/{job_id}/{image_index}", sig, exp):
        raise HTTPException(status_code=403, detail="Invalid or expired artifact URL.")
    job = svc.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if job.status != "completed":
        raise HTTPException(status_code=400, detail=f"Job '{job_id}' is {job.status}, not completed.")
    if not job.image_urls or image_index < 0 or image_index >= len(job.image_urls):
        raise HTTPException(status_code=404, detail=f"Invalid image index {image_index}.")

    filename = f"image_{job_id}_{image_index}.png"
    filepath = svc.output_folder / filename
    if not filepath.exists():
        logger.error(f"File missing for job {job_id}, index {image_index}: {filepath}")
        raise HTTPException(status_code=404, detail="Image file missing on disk.")

    return FileResponse(path=filepath, media_type="image/png", filename=filename)


# ---------------------------------------------------------------------------
# Static UI
# ---------------------------------------------------------------------------

static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    logger.info(f"Serving static files from: {static_dir}")

    def _serve_html(filename: str, title: str):
        filepath = static_dir / filename
        if not filepath.exists():
            logger.warning(f"{filename} not found in {static_dir}")
            return None

        async def _handler():
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                # Inject the shared theme engine into <head> so the palette is
                # available before first paint (no theme flash).
                if "themes.js" not in content and "<head>" in content:
                    content = content.replace(
                        "<head>",
                        '<head>\n    <script src="/static/themes.js"></script>',
                        1,
                    )
                # Inject the auth overlay into every UI page so the login /
                # first-run setup gate appears without editing each HTML file.
                if "auth.js" not in content and "</body>" in content:
                    content = content.replace(
                        "</body>",
                        '<script src="/static/auth.js"></script>\n</body>',
                    )
                # Studio HTML is the entrypoint for every UI route; caching it
                # silently serves stale JS/CSS wiring after a deploy. Force
                # revalidation on every load so class names and script URLs
                # stay in sync with what is actually on disk.
                return HTMLResponse(
                    content=content,
                    status_code=200,
                    headers={
                        "Cache-Control": "no-cache, no-store, must-revalidate",
                        "Pragma": "no-cache",
                        "Expires": "0",
                    },
                )
            except Exception as e:
                logger.error(f"Failed to serve {filename}: {e}")
                raise HTTPException(status_code=500, detail=f"Could not load {title}.")
        return _handler

    _webui_handler = _serve_html("editor.html", "OpenImageGen Studio")
    if _webui_handler is not None:
        app.get("/webui", response_class=HTMLResponse)(_webui_handler)

    _workflow_handler = _serve_html("workflow.html", "Workflow editor")
    if _workflow_handler is not None:
        app.get("/workflow", response_class=HTMLResponse)(_workflow_handler)

    _settings_handler = _serve_html("settings.html", "Settings")
    if _settings_handler is not None:
        app.get("/settings", response_class=HTMLResponse)(_settings_handler)

# Serve the generated Sphinx site separately from FastAPI's interactive /docs.
# OPENIMAGEGEN_DOCS_DIR supports installed deployments where documentation is
# hosted from a shared directory rather than the source checkout.
default_help_dir = Path(__file__).resolve().parents[1] / "docs" / "_build" / "html"
help_dir = Path(os.getenv("OPENIMAGEGEN_DOCS_DIR", str(default_help_dir))).expanduser()
if (help_dir / "index.html").is_file():
    app.mount("/help", StaticFiles(directory=help_dir, html=True), name="sphinx-help")
    logger.info(f"Serving Sphinx documentation from: {help_dir}")
else:
    async def sphinx_help_unavailable() -> HTMLResponse:
        return HTMLResponse(
            """<!doctype html><html lang="en"><head><meta charset="utf-8">
            <meta name="viewport" content="width=device-width,initial-scale=1">
            <title>OpenImageGen help</title></head><body style="max-width:760px;margin:48px auto;
            padding:0 24px;font:16px/1.6 system-ui;background:#10151b;color:#edf2f7">
            <h1>OpenImageGen documentation</h1>
            <p>The Sphinx HTML documentation has not been built for this installation.</p>
            <p>From the source directory, run:</p>
            <pre style="padding:16px;background:#171e26;border-radius:8px;overflow:auto"><code>python -m pip install -e ".[docs]"
python -m sphinx -W --keep-going -b html docs docs/_build/html</code></pre>
            <p>Restart the server afterward. Alternatively, set <code>OPENIMAGEGEN_DOCS_DIR</code>
            to a directory containing the generated <code>index.html</code>.</p>
            <p><a style="color:#34d399" href="/docs">Open the interactive API reference</a> ·
            <a style="color:#34d399" href="/webui">Return to Studio</a></p></body></html>""",
            status_code=503,
        )

    app.get("/help", include_in_schema=False)(sphinx_help_unavailable)
    app.get("/help/", include_in_schema=False)(sphinx_help_unavailable)
