
"""Parity and persistence tests for the SQLite job store backend.

Mirrors ``tests/test_jobs.py`` (which pins the in-memory contract) but exercises
the durable backend. Identity is not asserted here because SQLite round-trips
through JSON; equality of the reconstructed ``JobStatus`` is asserted instead.
"""

from __future__ import annotations

import time

import pytest

from openimagegen.jobs import (
    InMemoryJobStore,
    JobStore,
    SqliteJobStore,
    create_job_store,
)
from openimagegen.schemas import JobStatus


def _make_job(job_id: str, expires_at: float, status: str = "pending", owner=None) -> JobStatus:
    return JobStatus(
        job_id=job_id,
        status=status,
        created_at=expires_at - 100,
        expires_at=expires_at,
        owner=owner,
    )


@pytest.fixture()
def sqlite_store(tmp_path):
    store = SqliteJobStore(tmp_path / "jobs.sqlite3", store_name="generation")
    yield store
    store.close()


def test_is_a_jobstore(sqlite_store):
    assert isinstance(sqlite_store, JobStore)


def test_add_get_roundtrip(sqlite_store):
    job = _make_job("a", expires_at=time.time() + 100)
    sqlite_store.add(job)
    got = sqlite_store.get("a")
    assert got is not None
    assert got.job_id == "a"
    assert got.status == "pending"


def test_get_missing_returns_none(sqlite_store):
    assert sqlite_store.get("nope") is None


def test_update_existing(sqlite_store):
    job = _make_job("a", expires_at=time.time() + 100)
    sqlite_store.add(job)
    job.status = "completed"
    sqlite_store.update(job)
    assert sqlite_store.get("a").status == "completed"


def test_update_nonexistent_is_noop(sqlite_store):
    sqlite_store.update(_make_job("ghost", expires_at=time.time() + 100))
    assert sqlite_store.get("ghost") is None
    assert sqlite_store.count() == 0


def test_delete(sqlite_store):
    sqlite_store.add(_make_job("a", expires_at=time.time() + 100))
    sqlite_store.delete("a")
    assert sqlite_store.get("a") is None
    assert sqlite_store.count() == 0


def test_delete_missing_is_noop(sqlite_store):
    sqlite_store.delete("ghost")
    assert sqlite_store.count() == 0


def test_list_ids(sqlite_store):
    for jid in ("a", "b", "c"):
        sqlite_store.add(_make_job(jid, expires_at=time.time() + 100))
    assert set(sqlite_store.list_ids()) == {"a", "b", "c"}


def test_count(sqlite_store):
    assert sqlite_store.count() == 0
    sqlite_store.add(_make_job("a", expires_at=time.time() + 100))
    sqlite_store.add(_make_job("b", expires_at=time.time() + 100))
    assert sqlite_store.count() == 2


def test_list_expired_returns_only_expired(sqlite_store):
    now = time.time()
    sqlite_store.add(_make_job("live", expires_at=now + 1000))
    sqlite_store.add(_make_job("dead", expires_at=now - 100))
    sqlite_store.add(_make_job("borderline", expires_at=now - 1))
    assert set(sqlite_store.list_expired(current_time=now)) == {"dead", "borderline"}


def test_list_expired_no_time_uses_wall_clock(sqlite_store):
    sqlite_store.add(_make_job("live", expires_at=time.time() + 10000))
    sqlite_store.add(_make_job("dead", expires_at=time.time() - 10000))
    assert sqlite_store.list_expired() == ["dead"]


def test_persists_across_instances(tmp_path):
    db = tmp_path / "jobs.sqlite3"
    first = SqliteJobStore(db, store_name="generation")
    first.add(_make_job("a", expires_at=time.time() + 100))
    first.close()

    second = SqliteJobStore(db, store_name="generation")
    try:
        assert second.get("a") is not None
        assert second.count() == 1
    finally:
        second.close()


def test_namespaces_are_isolated(tmp_path):
    db = tmp_path / "jobs.sqlite3"
    gen = SqliteJobStore(db, store_name="generation")
    dl = SqliteJobStore(db, store_name="downloads")
    try:
        gen.add(_make_job("x", expires_at=time.time() + 100))
        assert gen.get("x") is not None
        assert dl.get("x") is None
        assert dl.count() == 0
    finally:
        gen.close()
        dl.close()


def test_parity_with_in_memory(tmp_path):
    now = time.time()
    payload = _make_job("p", expires_at=now - 500, owner="carol")
    mem = InMemoryJobStore()
    mem.add(payload)
    mem_expired = mem.list_expired(current_time=now)

    sql = SqliteJobStore(tmp_path / "p.sqlite3", store_name="generation")
    try:
        sql.add(payload)
        assert sql.list_expired(current_time=now) == mem_expired
        assert sql.get("p") == mem.get("p")
    finally:
        sql.close()


def test_factory_defaults_to_memory():
    assert isinstance(create_job_store({}, "generation"), InMemoryJobStore)
    assert isinstance(
        create_job_store({"jobs": {"backend": "memory"}}, "generation"),
        InMemoryJobStore,
    )


def test_factory_builds_sqlite(tmp_path):
    cfg = {"jobs": {"backend": "sqlite", "path": str(tmp_path / "j.sqlite3")}}
    store = create_job_store(cfg, "generation")
    assert isinstance(store, SqliteJobStore)
    store.add(_make_job("a", expires_at=time.time() + 100))
    assert store.get("a") is not None
    store.close()


def test_factory_degrades_on_bad_path(tmp_path):
    # A path whose parent is a regular file makes the SQLite connect() fail.
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    cfg = {"jobs": {"backend": "sqlite", "path": str(blocker / "x.sqlite3")}}
    assert isinstance(create_job_store(cfg, "generation"), InMemoryJobStore)
