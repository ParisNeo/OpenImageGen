
"""Tests for HMAC-signed artifact URLs (``openimagegen.artifact_signing``)."""

from __future__ import annotations

import time
from urllib.parse import parse_qs, urlparse

import openimagegen.artifact_signing as signing
from openimagegen.artifact_signing import (
    ensure_secret,
    sign_url,
    signing_enabled,
    ttl_seconds,
    verify_signed_url,
)


def _config_auth_on() -> dict:
    config = {"auth": {"enabled": True}}
    assert ensure_secret(config) is True
    return config


def _query(signed_url: str) -> dict:
    return {k: v[0] for k, v in parse_qs(urlparse(signed_url).query).items()}


def test_signing_enabled_tracks_auth_state():
    assert signing_enabled({"auth": {"enabled": True}}) is True
    assert signing_enabled({"auth": {"enabled": False}}) is False
    assert signing_enabled({}) is False


def test_secret_is_created_once_and_stable():
    config = {"auth": {"enabled": True}}
    assert ensure_secret(config) is True
    first = config["security"]["artifact_secret"]
    assert len(first) >= signing.MIN_SECRET_LENGTH
    assert ensure_secret(config) is False
    assert config["security"]["artifact_secret"] == first


def test_ttl_defaults_and_clamps():
    config: dict = {"auth": {"enabled": True}}
    assert ttl_seconds(config) == signing.DEFAULT_TTL_SECONDS
    config["security"]["artifact_ttl_seconds"] = "not-an-int"
    assert ttl_seconds(config) == signing.DEFAULT_TTL_SECONDS
    config["security"]["artifact_ttl_seconds"] = 1
    assert ttl_seconds(config) == 60  # clamped to the minimum


def test_unsigned_paths_pass_through_when_auth_disabled():
    config = {"auth": {"enabled": False}}
    assert sign_url(config, "/uploads/abc") == "/uploads/abc"
    assert sign_url(config, "/download/job-1/0") == "/download/job-1/0"
    assert verify_signed_url(config, "/uploads/abc", None, None) is True


def test_external_urls_are_never_signed():
    config = _config_auth_on()
    assert sign_url(config, "https://cdn.example.com/x.png") == "https://cdn.example.com/x.png"


def test_signed_url_round_trip():
    config = _config_auth_on()
    path = "/download/job-1/0"
    signed = sign_url(config, path)
    assert signed.startswith(path + "?")
    params = _query(signed)
    assert "sig" in params and "exp" in params
    assert verify_signed_url(config, path, params["sig"], params["exp"]) is True


def test_signing_is_idempotent():
    config = _config_auth_on()
    once = sign_url(config, "/uploads/xyz")
    twice = sign_url(config, once)
    assert once == twice


def test_tampered_path_is_rejected():
    config = _config_auth_on()
    signed = sign_url(config, "/download/job-1/0")
    params = _query(signed)
    assert verify_signed_url(
        config, "/download/job-1/1", params["sig"], params["exp"]
    ) is False


def test_expired_signature_is_rejected():
    config = _config_auth_on()
    path = "/uploads/x"
    secret = config["security"]["artifact_secret"]
    past_exp = int(time.time()) - 10
    past_sig = signing._signature(secret, path, past_exp)
    assert verify_signed_url(config, path, past_sig, str(past_exp)) is False


def test_missing_signature_is_rejected_when_enabled():
    config = _config_auth_on()
    assert verify_signed_url(config, "/uploads/x", None, None) is False
    assert verify_signed_url(config, "/uploads/x", "abc", None) is False
    assert verify_signed_url(config, "/uploads/x", None, "9999999999") is False


def test_bad_signature_is_rejected():
    config = _config_auth_on()
    assert verify_signed_url(config, "/uploads/x", "deadbeef", "9999999999") is False


def test_no_secret_while_enabled_rejects():
    # Signing enabled but no secret yet must fail closed, not open.
    config: dict = {"auth": {"enabled": True}, "security": {}}
    assert verify_signed_url(config, "/uploads/x", "sig", "9999999999") is False
