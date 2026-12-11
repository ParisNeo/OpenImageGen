
"""
@file        auth.py
@author      ParisNeo
@description Authentication, quotas, password bootstrap, long-lived sessions,
             and admin-controlled self-service registration.

Credential types
----------------
* **API keys** — high-entropy bearer tokens (``X-API-Key`` / ``Authorization:
  Bearer``). Hashed at rest.
* **Passwords + sessions** — humans log in via the Studio and receive a
  long-lived, HttpOnly session cookie. Sessions persist to config so a browser
  stays signed-in across server restarts (default TTL: 90 days).

Registration modes (admin-controlled via ``[auth].registration_mode``)
----------------------------------------------------------------------
* ``disabled`` — only an admin can create users (invite-only).
* ``approval`` — anyone may request an account; it is queued and only becomes
  usable once an admin approves it.
* ``open``     — self-service signup is immediate. Hardened against abuse by
  per-IP rate limiting, reserved-username blocking, and strict username/password
  validation.

The default administrator bootstraps the deployment by setting the first
password; until that happens :meth:`AuthManager.bootstrap_required` returns
``True`` and callers must route the user to the first-run setup screen.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from fastapi import HTTPException

# PBKDF2 cost. 200k SHA-256 rounds is a sensible 2020s default: fast enough for
# an interactive login (~tens of ms) yet expensive for offline brute force.
PBKDF2_ITERATIONS = 200_000
# Sessions default to 90 days ("very long") so users stay connected for
# practical, day-to-day use. Overridable via ``[auth].session_ttl_days``.
DEFAULT_SESSION_TTL_SECONDS = 90 * 24 * 3600

# Online brute-force guard for the password login flow. The registration path
# already has a per-IP throttle; password login is the other unauthenticated
# credential surface, so it gets a per-username sliding window. Five failures
# in fifteen minutes is generous for humans and crippling for scripted guessing.
LOGIN_MAX_ATTEMPTS = 5
LOGIN_WINDOW_SECONDS = 15 * 60

#: Allowed registration policies.
REGISTRATION_MODES = ("disabled", "approval", "open")

#: Usernames that must never be self-registered (reserved / security-sensitive).
_RESERVED_USERNAMES = frozenset(
    {"anonymous", "admin", "root", "system", "openimagegen", "operator"}
)

# Usernames: 2-32 chars, start with a letter, allow letters/digits/._- only.
_USERNAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{1,31}$")
# Minimum password length for self-service registration.
MIN_PASSWORD_LENGTH = 8


@dataclass(frozen=True)
class UserContext:
    user_id: str
    is_admin: bool = False
    api_key: Optional[str] = None


@dataclass(frozen=True)
class _UserRecord:
    user_id: str
    key_hash: str
    key_hint: str
    is_admin: bool
    max_concurrent_jobs: int
    quota_per_hour: int
    password_hash: Optional[str] = None
    password_salt: Optional[str] = None


@dataclass(frozen=True)
class _SessionRecord:
    user_id: str
    expires_at: float


@dataclass(frozen=True)
class _PendingRegistration:
    request_id: str
    user_id: str
    password_hash: str
    password_salt: str
    created_at: float
    request_ip: str


def _hash_key(api_key: str) -> str:
    """Return a stable SHA-256 digest of an API key.

    API keys are high-entropy random tokens (``secrets.token_urlsafe(32)``),
    so a fast hash is sufficient: offline brute force on 256 bits of entropy is
    infeasible. Hashing means the plaintext key never has to be persisted or
    retained in memory after creation.
    """
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _new_password_salt() -> str:
    """Return a fresh 16-byte random salt, hex encoded."""
    return os.urandom(16).hex()


def _hash_password(password: str, salt_hex: str) -> str:
    """Derive a PBKDF2-HMAC-SHA256 digest for ``password`` using ``salt_hex``."""
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return digest.hex()


# Throwaway salt/digest used to keep password verification cost identical for
# unknown usernames, so response timing cannot be used to enumerate accounts.
_DUMMY_SALT = os.urandom(16).hex()
_DUMMY_HASH = _hash_password("openimagegen-dummy-password", _DUMMY_SALT)


def _hash_session(token: str) -> str:
    """Return the storage digest for a session token.

    Session tokens are 256-bit random secrets, so (like API keys) a fast digest
    is enough. Storing only the digest means a config leak cannot be replayed.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_registration_credentials(user_id: str, password: str) -> None:
    """Reject malformed usernames/passwords before any hashing work is done."""
    if not _USERNAME_RE.match(user_id or ""):
        raise ValueError(
            "Username must be 2-32 characters, start with a letter, and use only "
            "letters, digits, dot, underscore or hyphen."
        )
    if user_id.lower() in _RESERVED_USERNAMES:
        raise ValueError("That username is reserved.")
    if not password or len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")


class _QuotaWindow:
    def __init__(self, limit: int, window_seconds: int = 3600) -> None:
        self.limit = max(1, limit)
        self.window = window_seconds
        self.events: List[float] = []
        self.lock = threading.Lock()

    def try_consume(self) -> bool:
        now = time.time()
        with self.lock:
            self.events = [event for event in self.events if event >= now - self.window]
            if len(self.events) >= self.limit:
                return False
            self.events.append(now)
            return True


class _RegistrationThrottle:
    """Per-IP sliding-window rate limiter for self-service registration.

    Free registration is the only unauthenticated write path, so it is the one
    an attacker can spam. A modest per-IP cap (default 3/hour) stops scripted
    signup floods without penalising legitimate shared-IP users (NAT/office).
    """

    def __init__(self, limit: int = 3, window_seconds: int = 3600) -> None:
        self.limit = max(1, limit)
        self.window = window_seconds
        self.events: Dict[str, List[float]] = {}
        self.lock = threading.Lock()

    def try_acquire(self, ip: str) -> bool:
        now = time.time()
        key = ip or "unknown"
        with self.lock:
            recent = [t for t in self.events.get(key, []) if t >= now - self.window]
            if len(recent) >= self.limit:
                self.events[key] = recent
                return False
            recent.append(now)
            self.events[key] = recent
            return True


class AuthManager:
    """Thread-safe mutable auth index backed by the persisted service config."""

    def __init__(self, config: Dict) -> None:
        self.config = config
        self.lock = threading.RLock()
        self.quotas: Dict[str, _QuotaWindow] = {}
        self.records: Dict[str, _UserRecord] = {}
        self.sessions: Dict[str, _SessionRecord] = {}
        self.pending: Dict[str, _PendingRegistration] = {}
        self.registration_mode = "disabled"
        self.registration_throttle = _RegistrationThrottle()
        self._login_attempts: Dict[str, List[float]] = {}
        self.session_ttl_seconds = DEFAULT_SESSION_TTL_SECONDS
        self.reload(config)

    # ------------------------------------------------------------------ reload
    def reload(self, config: Dict) -> None:
        auth = config.get("auth", {})
        records: Dict[str, _UserRecord] = {}
        for user_id, settings in (auth.get("users", {}) or {}).items():
            key_hash = settings.get("api_key_hash", "")
            key_hint = settings.get("key_hint", "")
            legacy_key = settings.get("api_key", "")
            if not key_hash and legacy_key:
                key_hash = _hash_key(legacy_key)
                key_hint = "****" + legacy_key[-4:]
                settings["api_key_hash"] = key_hash
                settings["key_hint"] = key_hint
                settings.pop("api_key", None)
            password_hash = settings.get("password_hash") or None
            password_salt = settings.get("password_salt") or None
            if not key_hash and not password_hash:
                continue
            records[user_id] = _UserRecord(
                user_id=user_id,
                key_hash=key_hash,
                key_hint=key_hint or "****",
                is_admin=bool(settings.get("is_admin", False)),
                max_concurrent_jobs=max(1, int(settings.get("max_concurrent_jobs", 2))),
                quota_per_hour=max(1, int(settings.get("quota_per_hour", 200))),
                password_hash=password_hash,
                password_salt=password_salt,
            )

        raw_sessions = auth.get("sessions", {}) or {}
        now = time.time()
        sessions: Dict[str, _SessionRecord] = {}
        for token_hash, data in raw_sessions.items():
            try:
                expires_at = float(data.get("expires_at", 0))
            except (TypeError, ValueError):
                continue
            user_id = data.get("user_id")
            if not user_id or user_id not in records or expires_at <= now:
                continue
            sessions[token_hash] = _SessionRecord(user_id=user_id, expires_at=expires_at)

        pending: Dict[str, _PendingRegistration] = {}
        for request_id, data in (auth.get("pending_registrations", {}) or {}).items():
            try:
                pending[request_id] = _PendingRegistration(
                    request_id=request_id,
                    user_id=str(data.get("user_id", "")),
                    password_hash=str(data.get("password_hash", "")),
                    password_salt=str(data.get("password_salt", "")),
                    created_at=float(data.get("created_at", now)),
                    request_ip=str(data.get("request_ip", "")),
                )
            except (TypeError, ValueError):
                continue

        mode = str(auth.get("registration_mode", "disabled") or "disabled").lower()
        if mode not in REGISTRATION_MODES:
            mode = "disabled"

        with self.lock:
            self.config = config
            self.enabled = bool(auth.get("enabled", False))
            self.allow_anonymous = bool(auth.get("allow_anonymous", True))
            self.anonymous_is_admin = bool(auth.get("anonymous_is_admin", True))
            try:
                self.session_ttl_seconds = int(
                    float(auth.get("session_ttl_days", DEFAULT_SESSION_TTL_SECONDS / 86400))
                    * 86400
                )
            except (TypeError, ValueError):
                self.session_ttl_seconds = DEFAULT_SESSION_TTL_SECONDS
            self.records = records
            self.sessions = sessions
            self.pending = pending
            self.registration_mode = mode
            self.quotas = {
                user_id: self.quotas.get(user_id) or _QuotaWindow(record.quota_per_hour)
                for user_id, record in records.items()
            }
            for user_id, record in records.items():
                self.quotas[user_id].limit = record.quota_per_hour

    # ----------------------------------------------------------- user listing
    def list_users(self) -> List[str]:
        with self.lock:
            return list(self.records)

    def public_users(self) -> List[Dict]:
        with self.lock:
            return [{
                "user_id": record.user_id,
                "is_admin": record.is_admin,
                "max_concurrent_jobs": record.max_concurrent_jobs,
                "quota_per_hour": record.quota_per_hour,
                "key_hint": record.key_hint,
                "has_password": bool(record.password_hash),
            } for record in self.records.values()]

    # --------------------------------------------------------------- API keys
    def resolve(self, api_key: Optional[str]) -> UserContext:
        with self.lock:
            if not self.enabled:
                return UserContext("anonymous", self.anonymous_is_admin)
            if api_key:
                candidate = _hash_key(api_key)
                for record in self.records.values():
                    if record.key_hash and hmac.compare_digest(record.key_hash, candidate):
                        return UserContext(record.user_id, record.is_admin)
                raise HTTPException(status_code=401, detail="Invalid API key.")
            if self.allow_anonymous:
                return UserContext("anonymous")
            raise HTTPException(status_code=401, detail="Send an X-API-Key or Bearer token.")

    def create_user(
        self,
        user_id: str,
        is_admin: bool = False,
        max_concurrent_jobs: int = 2,
        quota_per_hour: int = 200,
        password: Optional[str] = None,
    ) -> str:
        """Create a user and return its API key. Optionally set a password."""
        with self.lock:
            if user_id in self.records or user_id == "anonymous":
                raise ValueError("User already exists or is reserved.")
            api_key = "oig_" + secrets.token_urlsafe(32)
            entry = {
                "api_key_hash": _hash_key(api_key),
                "key_hint": f"••••{api_key[-4:]}",
                "is_admin": is_admin,
                "max_concurrent_jobs": max_concurrent_jobs,
                "quota_per_hour": quota_per_hour,
            }
            if password:
                salt = _new_password_salt()
                entry["password_salt"] = salt
                entry["password_hash"] = _hash_password(password, salt)
            self.config.setdefault("auth", {}).setdefault("users", {})[user_id] = entry
            self.reload(self.config)
            return api_key

    def rotate_key(self, user_id: str) -> str:
        with self.lock:
            if user_id not in self.records:
                raise KeyError(user_id)
            api_key = "oig_" + secrets.token_urlsafe(32)
            entry = self.config["auth"]["users"][user_id]
            entry["api_key_hash"] = _hash_key(api_key)
            entry["key_hint"] = f"••••{api_key[-4:]}"
            entry.pop("api_key", None)
            self.reload(self.config)
            return api_key

    def delete_user(self, user_id: str) -> None:
        with self.lock:
            if user_id not in self.records:
                raise KeyError(user_id)
            if self.records[user_id].is_admin and sum(
                record.is_admin for record in self.records.values()
            ) <= 1:
                raise ValueError("Cannot delete the last administrator.")
            del self.config["auth"]["users"][user_id]
            for token_hash in [h for h, s in self.sessions.items() if s.user_id == user_id]:
                self.sessions.pop(token_hash, None)
                self.config.get("auth", {}).get("sessions", {}).pop(token_hash, None)
            self.reload(self.config)

    # ---------------------------------------------------------------- quotas
    def enforce_quota(self, user_id: str) -> None:
        with self.lock:
            quota = self.quotas.get(user_id)
        if quota and not quota.try_consume():
            raise HTTPException(status_code=429, detail=f"Hourly quota exceeded for '{user_id}'.")

    def max_concurrent(self, user_id: str) -> int:
        with self.lock:
            record = self.records.get(user_id)
            return record.max_concurrent_jobs if record else 4

    def can_access(self, user: UserContext, owner: Optional[str]) -> bool:
        return not self.enabled or user.is_admin or owner == user.user_id

    # ------------------------------------------------------------- bootstrap
    def bootstrap_required(self) -> bool:
        """Return ``True`` while no administrator has set a password yet."""
        with self.lock:
            return not any(
                record.is_admin and record.password_hash
                for record in self.records.values()
            )

    def bootstrap_admin(
        self,
        user_id: str,
        password: str,
        max_concurrent_jobs: int = 4,
        quota_per_hour: int = 1000,
    ) -> None:
        """Create (or upgrade) the first administrator and set its password.

        Callable only while :meth:`bootstrap_required` is true, preventing an
        attacker from taking over an already-initialised deployment.
        """
        if not password or len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        with self.lock:
            if not self.bootstrap_required():
                raise ValueError("Bootstrap already completed.")
            users = self.config.setdefault("auth", {}).setdefault("users", {})
            entry = users.setdefault(user_id, {})
            entry["is_admin"] = True
            entry.setdefault("max_concurrent_jobs", max_concurrent_jobs)
            entry.setdefault("quota_per_hour", quota_per_hour)
            salt = _new_password_salt()
            entry["password_salt"] = salt
            entry["password_hash"] = _hash_password(password, salt)
            self.config["auth"]["enabled"] = True
            self.reload(self.config)

    # ------------------------------------------------------------- passwords
    def set_password(self, user_id: str, password: str) -> None:
        """Set or rotate a user's login password (revokes that user's sessions)."""
        if not password or len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        with self.lock:
            if user_id not in self.records:
                raise KeyError(user_id)
            entry = self.config["auth"]["users"][user_id]
            salt = _new_password_salt()
            entry["password_salt"] = salt
            entry["password_hash"] = _hash_password(password, salt)
            self._revoke_all_locked(user_id)
            self.reload(self.config)

    def verify_password(self, user_id: str, password: str) -> bool:
        """Constant-time password check that does not leak account existence.

        For an unknown username (or an API-key-only account with no password) we
        still pay the full PBKDF2 cost against a throwaway digest, so an attacker
        cannot distinguish valid from invalid accounts by measuring response time.
        """
        with self.lock:
            record = self.records.get(user_id)
            if record and record.password_hash and record.password_salt:
                salt = record.password_salt
                expected = record.password_hash
            else:
                salt = _DUMMY_SALT
                expected = _DUMMY_HASH
        candidate = _hash_password(password, salt)
        return hmac.compare_digest(candidate, expected)

    def _login_blocked(self, user_id: str) -> bool:
        """Return True while ``user_id`` has exhausted its login attempt budget."""
        now = time.time()
        with self.lock:
            recent = [t for t in self._login_attempts.get(user_id, [])
                      if t >= now - LOGIN_WINDOW_SECONDS]
            if recent:
                self._login_attempts[user_id] = recent
            else:
                self._login_attempts.pop(user_id, None)
            return len(recent) >= LOGIN_MAX_ATTEMPTS

    def _record_login_failure(self, user_id: str) -> None:
        """Append a failed login attempt, pruning entries older than the window."""
        now = time.time()
        with self.lock:
            recent = [t for t in self._login_attempts.get(user_id, [])
                      if t >= now - LOGIN_WINDOW_SECONDS]
            recent.append(now)
            self._login_attempts[user_id] = recent

    def _clear_login_failures(self, user_id: str) -> None:
        """Reset the failure window after a successful authentication."""
        with self.lock:
            self._login_attempts.pop(user_id, None)

    # -------------------------------------------------------------- sessions
    def login(self, user_id: str, password: str) -> str:
        """Authenticate by password and return a fresh session token (cookie).

        Failed attempts are rate-limited per username so the long-lived password
        flow cannot be brute-forced online; the check runs before verification so
        an attacker cannot keep guessing (or probing timing) while locked out.
        """
        if self._login_blocked(user_id):
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Try again later.",
            )
        if not self.verify_password(user_id, password):
            self._record_login_failure(user_id)
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        self._clear_login_failures(user_id)
        return self.create_session(user_id)

    def create_session(self, user_id: str, ttl_seconds: Optional[int] = None) -> str:
        """Issue a long-lived session token for ``user_id`` and persist it."""
        with self.lock:
            if user_id not in self.records:
                raise KeyError(user_id)
            ttl = ttl_seconds if ttl_seconds is not None else self.session_ttl_seconds
            token = secrets.token_urlsafe(32)
            token_hash = _hash_session(token)
            expires_at = time.time() + max(60, int(ttl))
            self.sessions[token_hash] = _SessionRecord(user_id=user_id, expires_at=expires_at)
            self.config.setdefault("auth", {}).setdefault("sessions", {})[token_hash] = {
                "user_id": user_id,
                "expires_at": expires_at,
            }
            return token

    def resolve_session(self, token: Optional[str]) -> Optional[UserContext]:
        """Return the :class:`UserContext` for a session token, or ``None``."""
        if not token:
            return None
        with self.lock:
            record = self.sessions.get(_hash_session(token))
            if not record or record.expires_at <= time.time():
                return None
            user = self.records.get(record.user_id)
            if not user:
                return None
            return UserContext(user.user_id, user.is_admin)

    def revoke_session(self, token: str) -> None:
        """Invalidate a single session token (logout)."""
        with self.lock:
            token_hash = _hash_session(token)
            self.sessions.pop(token_hash, None)
            self.config.get("auth", {}).get("sessions", {}).pop(token_hash, None)

    def _revoke_all_locked(self, user_id: str) -> None:
        stale = [h for h, s in self.sessions.items() if s.user_id == user_id]
        for token_hash in stale:
            self.sessions.pop(token_hash, None)
            self.config.get("auth", {}).get("sessions", {}).pop(token_hash, None)

    def revoke_all_sessions(self, user_id: str) -> None:
        """Invalidate every session belonging to ``user_id``."""
        with self.lock:
            self._revoke_all_locked(user_id)

    def cleanup_expired_sessions(self) -> int:
        """Prune expired sessions from memory and config; return count removed."""
        now = time.time()
        with self.lock:
            stale = [h for h, s in self.sessions.items() if s.expires_at <= now]
            for token_hash in stale:
                self.sessions.pop(token_hash, None)
                self.config.get("auth", {}).get("sessions", {}).pop(token_hash, None)
            return len(stale)

    # ------------------------------------------------------------ registration
    def set_registration_mode(self, mode: str) -> None:
        """Persist the admin's registration policy (disabled/approval/open)."""
        normalized = str(mode or "").lower()
        if normalized not in REGISTRATION_MODES:
            raise ValueError(
                f"Unknown registration mode '{mode}'. Use one of {list(REGISTRATION_MODES)}."
            )
        with self.lock:
            self.config.setdefault("auth", {})["registration_mode"] = normalized
            self.reload(self.config)

    def register(
        self,
        user_id: str,
        password: str,
        request_ip: str = "",
    ) -> Dict:
        """Self-service registration honouring the current policy.

        Returns ``{"status": "created"|"pending"}``. In ``open`` mode the user
        is active immediately; in ``approval`` mode the request is queued and
        only materialises after an admin approves it. ``disabled`` mode rejects
        the call outright. Abuse controls: strict username/password validation,
        reserved-name blocking, duplicate detection, and a per-IP throttle.
        """
        with self.lock:
            mode = self.registration_mode
            if mode == "disabled":
                raise HTTPException(status_code=403, detail="Registration is disabled.")
            if user_id in self.records or user_id in {
                p.user_id for p in self.pending.values()
            }:
                raise ValueError("That username is already taken.")
            _validate_registration_credentials(user_id, password)
            if not self.registration_throttle.try_acquire(request_ip):
                raise HTTPException(
                    status_code=429,
                    detail="Too many registration attempts from this address. Try again later.",
                )
            salt = _new_password_salt()
            password_hash = _hash_password(password, salt)

            if mode == "open":
                entry = self.config.setdefault("auth", {}).setdefault("users", {}).setdefault(
                    user_id, {}
                )
                entry["is_admin"] = False
                entry.setdefault("max_concurrent_jobs", 2)
                entry.setdefault("quota_per_hour", 100)
                entry["password_salt"] = salt
                entry["password_hash"] = password_hash
                self.reload(self.config)
                return {"status": "created", "user_id": user_id}

            # approval mode: queue the request (no active account yet)
            request_id = secrets.token_urlsafe(12)
            self.config.setdefault("auth", {}).setdefault("pending_registrations", {})[
                request_id
            ] = {
                "user_id": user_id,
                "password_hash": password_hash,
                "password_salt": salt,
                "created_at": time.time(),
                "request_ip": request_ip,
            }
            self.reload(self.config)
            return {"status": "pending", "user_id": user_id, "request_id": request_id}

    def list_pending_registrations(self) -> List[Dict]:
        """Return queued registrations for the admin approval screen."""
        with self.lock:
            return [{
                "request_id": p.request_id,
                "user_id": p.user_id,
                "created_at": p.created_at,
                "request_ip": p.request_ip,
            } for p in self.pending.values()]

    def approve_registration(self, request_id: str) -> str:
        """Promote a pending registration to an active account; return user_id."""
        with self.lock:
            pending = self.pending.get(request_id)
            if pending is None:
                raise KeyError(request_id)
            if pending.user_id in self.records:
                raise ValueError("A user with that name already exists.")
            users = self.config.setdefault("auth", {}).setdefault("users", {})
            users[pending.user_id] = {
                "is_admin": False,
                "max_concurrent_jobs": 2,
                "quota_per_hour": 100,
                "password_salt": pending.password_salt,
                "password_hash": pending.password_hash,
            }
            self.config.get("auth", {}).get("pending_registrations", {}).pop(request_id, None)
            self.reload(self.config)
            return pending.user_id

    def reject_registration(self, request_id: str) -> None:
        """Discard a pending registration."""
        with self.lock:
            if request_id not in self.pending:
                raise KeyError(request_id)
            self.config.get("auth", {}).get("pending_registrations", {}).pop(request_id, None)
            self.reload(self.config)
