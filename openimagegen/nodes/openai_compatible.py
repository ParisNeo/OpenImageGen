
"""
@file        openai_compatible.py
@author      ParisNeo
@description Prompt expansion/generation through an OpenAI-compatible chat endpoint.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import ssl
from typing import Any, Dict, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .base import BaseWorkflowNode, NodeExecutionContext, NodeField, NodePort, NodeSpec
from .registry import get_node_registry

MAX_RESPONSE_BYTES = 2 * 1024 * 1024

# Reasoning-tuned chat models (Qwen3, DeepSeek-R1, gpt-oss, ...) leak chain-of-
# thought even when told to "return only the prompt". CLIP only reads 77 tokens,
# so these wrappers must be stripped before the text reaches the pipeline.
_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?", re.DOTALL | re.IGNORECASE)
_CODE_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*|\s*```\s*$", re.MULTILINE)
_PROMPT_KEYS = ("prompt", "positive_prompt", "image_prompt", "text", "output", "description")
# Earliest markers of trailing JSON/reasoning debris in an unparseable reply.
_DEBRIS_MARKERS = (
    '"}', '", "thought"', '", "reasoning"', '", "analysis"',
    '"thought":', '"reasoning":', '"analysis":',
)

class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

# Environment variables the node may read for server-side credentials.
#
# Any authenticated (non-admin) user can submit a workflow that references this
# node with a user-controlled ``base_url``. If ``env_var`` were unrestricted,
# they could point it at ``AWS_SECRET_ACCESS_KEY`` (or any process secret) and
# have the server attach it as ``Authorization: Bearer <secret>`` to a request
# sent to the attacker's host — a credential-exfiltration primitive (CWE-200 /
# CWE-522). Reads are therefore restricted to an explicit allowlist of
# LLM-endpoint API keys. Operators extend it with a comma-separated
# ``OPENIMAGE_ALLOWED_LLM_ENV_VARS`` environment variable.
_DEFAULT_ALLOWED_ENV_VARS = frozenset({
    "OPENAI_API_KEY",
    "OPENIMAGE_API_KEY",
    "OPENIMAGEGEN_API_KEY",
    "LLM_API_KEY",
})


def _allowed_env_vars() -> frozenset[str]:
    """Return the env-var allowlist, extended by operator configuration."""
    raw = os.getenv("OPENIMAGE_ALLOWED_LLM_ENV_VARS", "").strip()
    if raw:
        extra = {name.strip() for name in raw.split(",") if name.strip()}
        return frozenset(_DEFAULT_ALLOWED_ENV_VARS | extra)
    return _DEFAULT_ALLOWED_ENV_VARS


def _resolve_api_key(params: Dict[str, Any]) -> str | None:
    mode = params.get("auth_mode", "environment")
    if mode == "none":
        return None
    if mode == "api_key":
        key = str(params.get("api_key", "")).strip()
        if not key:
            raise ValueError("API key authentication is selected, but api_key is empty.")
        return key
    variable = str(params.get("env_var", "OPENAI_API_KEY")).strip()
    if not variable or not variable.replace("_", "").isalnum():
        raise ValueError("env_var must be a valid environment variable name.")
    if variable not in _allowed_env_vars():
        raise ValueError(
            f"Environment variable '{variable}' is not on the server's LLM "
            "credential allowlist. Ask the administrator to add it to the "
            "OPENIMAGE_ALLOWED_LLM_ENV_VARS environment variable."
        )
    key = os.getenv(variable)
    if not key:
        raise ValueError(
            f"Environment variable '{variable}' is not set on the OpenImageGen server."
        )
    return key

# Only the cloud metadata / link-local surface is blocked. Loopback and RFC1918
# targets stay reachable on purpose: the whole feature exists to talk to a
# local vLLM / LM Studio / llama.cpp server, and blocking private ranges would
# break it. The literal host check that used to live here was trivially
# bypassed with a DNS alias or an IPv6/encoded form (CWE-918), so validation now
# inspects the actual address.
_METADATA_HOSTNAMES = frozenset({"metadata.google.internal", "metadata.goog", "metadata"})
_BLOCKED_NETWORKS = (ipaddress.ip_network("169.254.0.0/16"),)


def _is_blocked_address(host: str) -> bool:
    """Return True for cloud-metadata / IPv6 link-local addresses."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        elif address.is_link_local or str(address) == "fd00:ec2::254":
            return True
    return any(address in network for network in _BLOCKED_NETWORKS)


def _hostname_is_blocked(hostname: str) -> bool:
    """Block cloud-metadata hosts, including DNS-alias and encoded forms."""
    host = (hostname or "").strip().strip("[]").lower().rstrip(".")
    if not host:
        return True
    if host in _METADATA_HOSTNAMES:
        return True
    if _is_blocked_address(host):
        return True
    # Wildcard DNS services (nip.io / sslip.io) embed an IPv4 across labels.
    labels = host.split(".")
    for start in range(len(labels) - 3):
        if _is_blocked_address(".".join(labels[start:start + 4])):
            return True
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return False
    return any(_is_blocked_address(info[4][0]) for info in infos)


def _validated_base_url(base_url: str) -> tuple[str, Any]:
    value = base_url.strip().rstrip("/")
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Server URL must be an absolute http:// or https:// URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Credentials, query strings, and fragments are not allowed in the URL.")
    if _hostname_is_blocked(parsed.hostname):
        raise ValueError("Cloud metadata endpoints are blocked.")
    return value, parsed


def _endpoint(base_url: str) -> tuple[str, bool]:
    value, parsed = _validated_base_url(base_url)
    if not value.endswith("/chat/completions"):
        value += "/chat/completions"
    return value, parsed.scheme == "https"


def list_remote_models(params: Dict[str, Any]) -> list[str]:
    """Read model identifiers from an OpenAI-compatible ``GET /models`` endpoint."""
    value, parsed = _validated_base_url(str(params.get("base_url", "")))
    endpoint = value if value.endswith("/models") else f"{value}/models"
    api_key = _resolve_api_key(params)
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(endpoint, headers=headers, method="GET")

    handlers: list[Any] = [_NoRedirects()]
    if parsed.scheme == "https":
        from urllib.request import HTTPSHandler
        verify = params.get("verify_ssl", True)
        context = ssl.create_default_context() if verify else ssl._create_unverified_context()
        handlers.append(HTTPSHandler(context=context))
    opener = build_opener(*handlers)
    timeout = max(1, min(60, int(params.get("timeout_seconds", 30))))
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace")
        raise RuntimeError(f"Remote server returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach OpenAI-compatible server: {error.reason}") from error
    except (TimeoutError, socket.timeout) as error:
        raise RuntimeError(f"Remote server timed out after {timeout} seconds.") from error
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("Remote response exceeded the 2 MiB safety limit.")
    try:
        data = json.loads(raw)
        models = sorted({
            str(item["id"]).strip()
            for item in data["data"]
            if isinstance(item, dict) and str(item.get("id", "")).strip()
        })
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("Remote response is not a valid OpenAI model-list response.") from error
    if not models:
        raise ValueError("The remote server returned no models.")
    return models


def _first_json_object(text: str) -> Optional[str]:
    """Return the outermost ``{...}`` slice, or ``None`` when absent."""
    start = text.find("{")
    end = text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else None


# CLIP's text encoder only reads the first 77 tokens. English prose averages
# ~1.4 tokens per word, so ~55 words is a safe, tokenizer-free ceiling. CLIP
# weights early tokens most, so we keep the front and trim the tail.
_CLIP_MAX_WORDS = 55
_CLAUSE_BOUNDARIES = (", ", ". ", "; ", " - ")


def _truncate_for_clip(text: str) -> str:
    """Trim an over-long prompt to roughly CLIP's 77-token budget.

    The cut is nudged back to the nearest clause boundary so the result never
    ends mid-phrase. Prompts already within budget are returned unchanged.
    """
    words = text.split()
    if len(words) <= _CLIP_MAX_WORDS:
        return text
    clipped = " ".join(words[:_CLIP_MAX_WORDS])
    boundary = max(clipped.rfind(token) for token in _CLAUSE_BOUNDARIES)
    if boundary > 0:
        clipped = clipped[:boundary]
    return clipped.strip().rstrip(",;.-")


def _clean_prompt_text(text: str) -> str:
    """Reduce an LLM reply to the bare image prompt.

    Strips ``<think>`` reasoning blocks, Markdown code fences, and JSON
    envelopes such as ``{"thought": "...", "prompt": "..."}`` that reasoning
    models emit despite the "return only the prompt" instruction. Only the
    actual prompt survives, so CLIP's 77-token budget is not wasted on braces
    or chain-of-thought prose.
    """
    stripped = _THINK_BLOCK.sub("", text).strip()
    unfenced = _CODE_FENCE.sub("", stripped).strip()
    for candidate in (unfenced, _first_json_object(unfenced)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            for key in _PROMPT_KEYS:
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return _truncate_for_clip(value.strip())
    # Unparseable fallback (e.g. the opening brace was already consumed by a
    # truncated streaming response): cut at the earliest debris marker so
    # trailing ``"}", "thought": "..."`` never reaches the diffusion pipeline.
    cut = min((idx for idx in (unfenced.find(m) for m in _DEBRIS_MARKERS) if idx != -1), default=-1)
    residue = unfenced[:cut].rstrip() if cut != -1 else unfenced
    return _truncate_for_clip(residue or unfenced or stripped)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "output_text"}
        )
    raise ValueError("The server response did not contain textual message content.")


def chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key_env: str | None = "OPENAI_API_KEY",
    timeout_seconds: int = 60,
    verify_ssl: bool = True,
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> str:
    """Send a single chat completion to an OpenAI-compatible endpoint.

    Reuses the node's URL validation, redirect blocking, TLS handling, and
    response-size limits so server-configured settings cannot be abused to
    reach metadata endpoints or follow redirects into internal networks.
    """
    if not str(model).strip():
        raise ValueError("A remote model name is required.")
    if not messages:
        raise ValueError("At least one chat message is required.")

    endpoint, uses_tls = _endpoint(str(base_url))
    auth_params: Dict[str, Any] = (
        {"auth_mode": "environment", "env_var": api_key_env}
        if api_key_env
        else {"auth_mode": "none"}
    )
    api_key = _resolve_api_key(auth_params)

    payload = {
        "model": str(model).strip(),
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    from urllib.request import HTTPSHandler

    handlers: list[Any] = [_NoRedirects()]
    if uses_tls:
        context = (
            ssl.create_default_context() if verify_ssl else ssl._create_unverified_context()
        )
        handlers.append(HTTPSHandler(context=context))
    opener = build_opener(*handlers)
    timeout = max(1, min(600, int(timeout_seconds)))

    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        detail = error.read(4096).decode("utf-8", errors="replace")
        raise RuntimeError(f"Prompt LLM returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach prompt LLM: {error.reason}") from error
    except (TimeoutError, socket.timeout) as error:
        raise RuntimeError(f"Prompt LLM timed out after {timeout} seconds.") from error
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("Prompt LLM response exceeded the 2 MiB safety limit.")
    try:
        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
        text = _content_text(content).strip()
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
        raise ValueError("Prompt LLM returned an invalid chat-completion response.") from error
    if not text:
        raise ValueError("Prompt LLM returned an empty response.")
    return _clean_prompt_text(text)

@get_node_registry().register
class OpenAICompatibleNode(BaseWorkflowNode):
    """Produce text without exposing remote credentials to the browser response or job history."""

    spec = NodeSpec(
        type="openai_compatible", title="OpenAI Compatible", category="AI text", icon="✦",
        color="#2563eb",
        description=(
            "Generate or rewrite a prompt using /chat/completions on vLLM, LM Studio, "
            "llama.cpp, OpenAI, or another compatible server."
        ),
        inputs=[NodePort(slot="prompt", label="prompt (optional)", kind="text")],
        outputs=[NodePort(slot="text", label="text", kind="text")],
        fields=[
            NodeField(key="base_url", label="Server URL / base /v1", type="text", required=True,
                      default="http://127.0.0.1:11434/v1", placeholder="http://127.0.0.1:1234/v1"),
            NodeField(key="verify_ssl", label="Verify SSL certificates", type="boolean", default=True,
                      help="Keep enabled for production. URL scheme controls whether TLS is used."),
            NodeField(key="model", label="Remote model", type="text", required=True,
                      default="", placeholder="model-name"),
            NodeField(key="auth_mode", label="Authentication", type="select", default="environment",
                      options=[{"value": "environment", "label": "Server environment variable"},
                               {"value": "api_key", "label": "User API key"},
                               {"value": "none", "label": "No authentication"}]),
            NodeField(key="env_var", label="Environment variable", type="text", default="OPENAI_API_KEY"),
            NodeField(key="api_key", label="User API key", type="password", secret=True, default="",
                      help="Used once for this run. Enable browser persistence below if desired; never exported or logged."),
            NodeField(key="remember_api_key", label="Remember API key in this browser", type="boolean", default=False,
                      help="Opt-in local browser storage. Not included in workflow exports or node templates."),
            NodeField(key="system_prompt", label="System prompt", type="textarea",
                      default="Write one concise, detailed image-generation prompt. Return only the prompt."),
            NodeField(key="prompt", label="Prompt (or connect text)", type="textarea", default=""),
            NodeField(key="temperature", label="Temperature", type="number", default=.7, min=0, max=2, step=.1),
            NodeField(key="max_tokens", label="Maximum tokens", type="number", default=512, min=1, max=32768, step=1),
            NodeField(key="timeout_seconds", label="Timeout (seconds)", type="number", default=60, min=1, max=600, step=1),
        ],
    )

    def execute(self, params: Dict[str, Any], inputs: Dict[str, Any], context: NodeExecutionContext) -> Dict[str, Any]:
        prompt = str(inputs.get("prompt") or params.get("prompt") or "").strip()
        model = str(params.get("model", "")).strip()
        if not prompt:
            raise ValueError("Connect a text prompt or enter one in the OpenAI node.")
        if not model:
            raise ValueError("Remote model is required.")
        endpoint, uses_tls = _endpoint(str(params.get("base_url", "")))
        api_key = _resolve_api_key(params)
        context.checkpoint()
        context.report(5, f"Contacting OpenAI-compatible model '{model}'…")

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": str(params.get("system_prompt", ""))},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(params.get("temperature", .7)),
            "max_tokens": int(params.get("max_tokens", 512)),
            "stream": False,
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

        ssl_context = None
        if uses_tls:
            verify = params.get("verify_ssl", True)
            ssl_context = ssl.create_default_context() if verify else ssl._create_unverified_context()
        opener = build_opener(_NoRedirects())
        timeout = max(1, min(600, int(params.get("timeout_seconds", 60))))
        from urllib.request import HTTPSHandler
        if ssl_context is not None:
            opener = build_opener(_NoRedirects(), HTTPSHandler(context=ssl_context))
        try:
            with opener.open(request, timeout=timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            detail = error.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"Remote server returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Could not reach OpenAI-compatible server: {error.reason}") from error
        except (TimeoutError, socket.timeout) as error:
            raise RuntimeError(f"Remote server timed out after {timeout} seconds.") from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RuntimeError("Remote response exceeded the 2 MiB safety limit.")
        context.checkpoint("Workflow cancelled while receiving the remote response.")
        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
            text = _content_text(content).strip()
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
            raise ValueError("Remote response is not a valid OpenAI chat-completion response.") from error
        if not text:
            raise ValueError("Remote model returned empty text.")
        text = _clean_prompt_text(text)
        context.report(90, f"Remote model returned {len(text)} characters.")
        return {"text": text}

class _null_context:
    def __enter__(self): return None
    def __exit__(self, *args): return False
