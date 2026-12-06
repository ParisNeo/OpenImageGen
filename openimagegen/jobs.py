
"""
@file        jobs.py
@author      ParisNeo
@description Thread-safe job stores with in-memory and SQLite persistent backends.

Both backends implement :class:`JobStore`, keyed by ``job.job_id`` and operating
on :class:`~openimagegen.schemas.JobStatus` objects. The in-memory store keeps the
exact object identity it was handed (so callers can mutate and re-``update`` the
same instance); the SQLite store serializes to JSON so jobs survive a restart.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schemas import JobStatus

logger = logging.getLogger(__name__)


class JobStore(ABC):
    """Persistence contract for generation jobs keyed by ``job_id``."""

    @abstractmethod
    def add(self, job: JobStatus) -> None: ...

    @abstractmethod
    def get(self, job_id: str) -> Optional[JobStatus]: ...

    @abstractmethod
    def update(self, job: JobStatus) -> None: ...

    @abstractmethod
    def delete(self, job_id: str) -> None: ...

    @abstractmethod
    def list_ids(self) -> List[str]: ...

    @abstractmethod
    def list_expired(self, current_time: Optional[float] = None) -> List[str]: ...

    @abstractmethod
    def count(self) -> int: ...


class InMemoryJobStore(JobStore):
    """Process-local store. Fast and identity-preserving, but lost on restart."""

    def __init__(self) -> None:
        self._jobs: Dict[str, JobStatus] = {}
        self._lock = threading.RLock()

    def add(self, job: JobStatus) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job: JobStatus) -> None:
        with self._lock:
            if job.job_id in self._jobs:
                self._jobs[job.job_id] = job

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def list_ids(self) -> List[str]:
        with self._lock:
            return list(self._jobs.keys())

    def list_expired(self, current_time: Optional[float] = None) -> List[str]:
        now = time.time() if current_time is None else current_time
        with self._lock:
            return [jid for jid, job in self._jobs.items() if job.expires_at < now]

    def count(self) -> int:
        with self._lock:
            return len(self._jobs)


class SqliteJobStore(JobStore):
    """SQLite-backed store; jobs survive restarts.

    Durability: job state persists across processes. Concurrency: WAL mode plus a
    per-instance lock; a generous ``busy_timeout`` lets sibling store instances
    (e.g. generation and download jobs) share one file safely. Each store is
    namespaced by ``store_name`` so a single database can hold several.
    """

    def __init__(self, path: str | Path, store_name: str = "jobs") -> None:
        self.path = str(path)
        self.store_name = store_name
        self._lock = threading.RLock()
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    store   TEXT NOT NULL,
                    job_id  TEXT NOT NULL,
                    created REAL NOT NULL DEFAULT 0,
                    expires REAL NOT NULL DEFAULT 0,
                    owner   TEXT,
                    data    TEXT NOT NULL,
                    PRIMARY KEY (store, job_id)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_store_expires ON jobs(store, expires)"
            )
            self._conn.commit()

    def _upsert(self, job: JobStatus) -> None:
        payload = job.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (store, job_id, created, expires, owner, data)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(store, job_id)
                DO UPDATE SET created=excluded.created,
                              expires=excluded.expires,
                              owner=excluded.owner,
                              data=excluded.data
                """,
                (
                    self.store_name,
                    job.job_id,
                    float(job.created_at or 0),
                    float(job.expires_at or 0),
                    job.owner,
                    payload,
                ),
            )
            self._conn.commit()

    def _exists(self, job_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE store=? AND job_id=?",
                (self.store_name, job_id),
            ).fetchone()
        return row is not None

    def add(self, job: JobStatus) -> None:
        self._upsert(job)

    def get(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM jobs WHERE store=? AND job_id=?",
                (self.store_name, job_id),
            ).fetchone()
        if row is None:
            return None
        try:
            return JobStatus.model_validate_json(row["data"])
        except Exception:
            logger.warning("Corrupt job row %s in store %s; skipping.", job_id, self.store_name)
            return None

    def update(self, job: JobStatus) -> None:
        if not self._exists(job.job_id):
            return
        self._upsert(job)

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM jobs WHERE store=? AND job_id=?",
                (self.store_name, job_id),
            )
            self._conn.commit()

    def list_ids(self) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE store=?", (self.store_name,)
            ).fetchall()
        return [row["job_id"] for row in rows]

    def list_expired(self, current_time: Optional[float] = None) -> List[str]:
        now = time.time() if current_time is None else current_time
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE store=? AND expires < ?",
                (self.store_name, now),
            ).fetchall()
        return [row["job_id"] for row in rows]

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE store=?", (self.store_name,)
            ).fetchone()
        return int(row["n"])

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def create_job_store(config: Dict[str, Any], store_name: str) -> JobStore:
    """Build the job store selected by ``[jobs].backend``.

    Defaults to the in-memory backend so existing deployments keep working
    unchanged. When ``backend = "sqlite"`` is requested but initialization
    fails, log the error and degrade gracefully to memory rather than refusing
    to boot.
    """
    jobs_cfg = (config or {}).get("jobs", {}) or {}
    backend = str(jobs_cfg.get("backend", "memory")).strip().lower()
    if backend != "sqlite":
        return InMemoryJobStore()

    db_path = jobs_cfg.get("path")
    if not db_path:
        # Place the database next to the active configuration file.
        from .config import resolve_config_path

        db_path = str(resolve_config_path().with_name("jobs.sqlite3"))
    try:
        return SqliteJobStore(db_path, store_name=store_name)
    except Exception as error:  # pragma: no cover - defensive boot guard
        logger.warning(
            "SQLite job backend unavailable (%s); falling back to in-memory store.", error
        )
        return InMemoryJobStore()
