
"""Tests for ``openimagegen.config.migrate_model_cache``.

Covers both plain-file caches and the Hugging Face ``blobs/`` + ``snapshots/``
layout, with the key property that migrated snapshots do not duplicate weight
bytes on the destination volume.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from openimagegen.config import migrate_model_cache


def _make_hf_cache(root: Path) -> Path:
    """Build a minimal HF-style cache entry and return the snapshot file path."""
    repo = root / "models--org--repo"
    blobs = repo / "blobs"
    snapshots = repo / "snapshots" / "deadbeef"
    refs = repo / "refs"
    for directory in (blobs, snapshots, refs):
        directory.mkdir(parents=True, exist_ok=True)

    blob = blobs / "abc123"
    blob.write_bytes(b"WEIGHTS" * 4096)
    snapshot_file = snapshots / "model.safetensors"

    # A hardlink is supported on NTFS and POSIX alike; fall back to a symlink.
    try:
        os.link(blob, snapshot_file)
    except OSError:
        try:
            os.symlink(os.path.relpath(blob, snapshots), snapshot_file)
        except OSError:
            pytest.skip("Filesystem does not support links; cannot model HF cache.")

    (refs / "main").write_text("deadbeef", encoding="utf-8")
    return snapshot_file


def test_migrate_plain_cache_copies_content(tmp_path):
    source = tmp_path / "old"
    destination = tmp_path / "new"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"DATA")
    (source / "nested").mkdir()
    (source / "nested" / "config.json").write_text("{}", encoding="utf-8")

    stats = migrate_model_cache(source, destination)

    assert stats["failed"] == 0
    assert (destination / "model.safetensors").read_bytes() == b"DATA"
    assert (destination / "nested" / "config.json").read_text(encoding="utf-8") == "{}"


def test_migrate_hf_cache_preserves_content(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    snapshot_src = _make_hf_cache(source)
    original = snapshot_src.read_bytes()

    destination = tmp_path / "new"
    stats = migrate_model_cache(source, destination)

    assert stats["failed"] == 0
    snapshot_dst = destination / "models--org--repo" / "snapshots" / "deadbeef" / "model.safetensors"
    assert snapshot_dst.read_bytes() == original
    assert (destination / "models--org--repo" / "refs" / "main").read_text(encoding="utf-8") == "deadbeef"


def test_migrate_hf_cache_deduplicates_blobs(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    _make_hf_cache(source)

    destination = tmp_path / "new"
    migrate_model_cache(source, destination)

    repo = destination / "models--org--repo"
    blob = repo / "blobs" / "abc123"
    snapshot = repo / "snapshots" / "deadbeef" / "model.safetensors"

    # Same bytes reachable from both paths.
    assert blob.read_bytes() == snapshot.read_bytes()

    # The migration must not store the weight twice. When the destination
    # volume supports hardlinks the two paths share an inode (1× disk); a
    # fallback content copy is the only acceptable alternative and still yields
    # a valid cache, so we only assert de-duplication when linking is possible.
    probe = destination / "probe"
    try:
        os.link(blob, probe)
        os.unlink(probe)
        linking_supported = True
    except OSError:
        linking_supported = False
    if linking_supported:
        assert os.path.samefile(blob, snapshot)


def test_migrate_move_removes_source(tmp_path):
    source = tmp_path / "old"
    destination = tmp_path / "new"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"DATA")

    stats = migrate_model_cache(source, destination, move=True)

    assert stats["failed"] == 0
    assert (destination / "model.safetensors").read_bytes() == b"DATA"
    assert not (source / "model.safetensors").exists()


def test_migrate_reports_progress(tmp_path):
    source = tmp_path / "old"
    destination = tmp_path / "new"
    source.mkdir()
    for index in range(3):
        (source / f"file_{index}.bin").write_bytes(b"x" * 16)

    seen = []
    stats = migrate_model_cache(
        source, destination,
        progress_callback=lambda done, total: seen.append((done, total)),
    )

    assert stats["copied"] == 3
    assert seen, "progress callback was never invoked"
    # Contract: callback(percent, done). The percent climbs to 100 while the
    # done-count reaches the number of files processed.
    last_percent, done_count = seen[-1]
    assert done_count >= 3
    assert last_percent == 100
    percents = [pct for pct, _ in seen]
    assert percents == sorted(percents)


def test_migrate_rejects_identical_directories(tmp_path):
    with pytest.raises(ValueError):
        migrate_model_cache(tmp_path, tmp_path)




def test_migrate_reports_progress_to_callback(tmp_path):
    source = tmp_path / "old"
    destination = tmp_path / "new"
    source.mkdir()
    for index in range(3):
        (source / f"file{index}.bin").write_bytes(b"X" * 16)
    (source / "nested").mkdir()
    (source / "nested" / "inner.bin").write_bytes(b"Y" * 8)

    events = []

    def track(percent, done):
        events.append((percent, done))

    stats = migrate_model_cache(source, destination, progress_callback=track)

    assert stats["failed"] == 0
    # The first argument is a percentage that starts at 0 and ends at 100.
    assert events[0][0] == 0
    assert events[-1][0] == 100
    percentages = [percent for percent, _ in events]
    assert percentages == sorted(percentages)