
"""
@file        artifact_signing.py
@author      ParisNeo
@description HMAC signing for generated and uploaded artifact URLs.

Authenticated deployments serve ``/uploads/{image_id}`` and
``/download/{job_id}/{index}`` to browser clients that cannot attach auth
headers to every consumer of the URL (a bare ``<img src>``, a browser "save
as", a shared link). Instead of relying solely on unguessable UUIDs, every
artifact URL we hand out is signed with an HMAC bound to that exact path and
a short expiry. Verification uses :func:`hmac.compare_digest` so a forged
signature cannot be distinguished from a wrong one by timing.

When auth is disabled the API is intentionally open (loopback / dev mode), so
signing is a no-op and every artifact stays reachable — matching the previous
behaviour exactly.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from typing import Any, Dict, Optional
from urllib.parse import urlencode

DEFAULT_TTL_SECONDS = 3600
MIN_SECRET_LENGTH = 32


def _security_section(config: Dict[str, Any]) -> Dict[str, Any]:
    section = config.get("security")
    if not isinstance(section, dict):
        section = {}
        config["security"] = section
    return section


def signing_enabled(config: Dict[str, Any]) -> bool:
    """Artifacts are signed whenever API-key auth is active."""
    auth = config.get("auth") or {}
    return bool(auth.get("enabled", False))


def ensure_secret(config: Dict[str, Any]) -> bool:
    """Ensure a stable signing secret exists. Returns True if newly created."""
    section = _security_section(config)
    existing = section.get("artifact_secret")
    if isinstance(existing, str) and len(existing) >= MIN_SECRET_LENGTH:
        return False
    section["artifact_secret"] = secrets.token_urlsafe(48)
    return True


def _secret(config: Dict[str, Any]) -> Optional[str]:
    section = _security_section(config)
    secret = section.get("artifact_secret")
    if isinstance(secret, str) and len(secret) >= MIN_SECRET_LENGTH:
        return secret
    return None


def ttl_seconds(config: Dict[str, Any]) -> int:
    """Signature lifetime, clamped to at least 60 s to avoid instant-expiry bugs."""
    section = _security_section(config)
    try:
        ttl = int(section.get("artifact_ttl_seconds", DEFAULT_TTL_SECONDS))
    except (TypeError, ValueError):
        ttl = DEFAULT_TTL_SECONDS
    return max(60, ttl)


def _signature(secret: str, path: str, expires: int) -> str:
    message = f"{path}:{expires}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def sign_url(config: Dict[str, Any], path: str) -> str:
    """Append ``?sig=…&exp=…`` when signing is enabled; otherwise return ``path``.

    - External URLs (``http(s)://…``) are returned untouched.
    - Already-signed paths are returned as-is, so calling this on a value
      produced by a previous call is idempotent (prevents double-signing).
    """
    if not path or not path.startswith("/") or "sig=" in path:
        return path
    if not signing_enabled(config):
        return path
    secret = _secret(config)
    if not secret:
        return path
    expires = int(time.time()) + ttl_seconds(config)
    signature = _signature(secret, path, expires)
    separator = "&" if "?" in path else "?"
    return f"{path}{separator}{urlencode({'sig': signature, 'exp': expires})}"


def verify_signed_url(
    config: Dict[str, Any],
    path: str,
    sig: Optional[str],
    exp: Optional[str],
) -> bool:
    """Return whether ``path`` may be served to the caller.

    - Signing disabled (``auth.enabled`` is False) → allow (open/dev mode).
    - Signing enabled but secret never generated → reject rather than fail open.
    - Signing enabled → require a matching, unexpired HMAC; missing or invalid
      signatures are rejected.
    """
    if not signing_enabled(config):
        return True
    secret = _secret(config)
    if not secret:
        return False
    if not sig or not exp:
        return False
    try:
        expires = int(exp)
    except (TypeError, ValueError):
        return False
    if expires < int(time.time()):
        return False
    expected = _signature(secret, path, expires)
    return hmac.compare_digest(expected, sig)
