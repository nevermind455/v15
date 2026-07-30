"""Coverage for book_snapshot retention and config documentation parity."""
from __future__ import annotations

import os
import re
import tempfile
import time

import conftest  # noqa: F401 - test-runtime bootstrap before project imports
del conftest

import pytest


@pytest.fixture()
def db(monkeypatch):
    path = tempfile.mktemp(suffix=".db")
    monkeypatch.setenv("QPX_DB_PATH", path)
    import importlib

    import database as database_module
    importlib.reload(database_module)
    handle = database_module.Database()
    try:
        yield handle
    finally:
        handle.close()
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(path + suffix):
                os.unlink(path + suffix)


def _write(db, count, age_days, epoch=True):
    now = time.time()
    for i in range(count):
        db.record_book_snapshot(
            ts_et="x", market_id=f"m{age_days}-{i}", side="UP", mid=0.5,
            **({"ts_epoch": now - age_days * 86400.0} if epoch else {}))


def _rows(db):
    return db.query("SELECT COUNT(*) c FROM book_snapshots")[0]["c"]


def test_incremental_autovacuum_is_actually_in_force(db):
    """Must be set BEFORE journal_mode=WAL; switching to WAL commits the header
    and silently freezes auto_vacuum at NONE."""
    assert db._conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
    assert db._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_prune_removes_only_rows_past_the_window(db):
    _write(db, 50, age_days=30)
    _write(db, 50, age_days=2)
    assert db.prune_book_snapshots(14) == 50
    assert _rows(db) == 50


def test_retention_can_be_disabled(db):
    _write(db, 20, age_days=90)
    assert db.prune_book_snapshots(0) == 0
    assert db.prune_book_snapshots(-1) == 0
    assert _rows(db) == 20


def test_rows_predating_the_epoch_column_are_left_alone(db):
    """A NULL ts_epoch means unknown age, not ancient. Guessing would silently
    destroy the only non-backfillable data in the system."""
    _write(db, 5, age_days=0, epoch=False)
    assert db.prune_book_snapshots(0.001) == 0
    assert _rows(db) == 5


def test_disk_use_plateaus_across_repeated_write_and_prune_cycles(db, monkeypatch):
    """The property that actually protects the VPS: freed pages are reused, so
    the file stops growing even though SQLite does not shrink it in place.

    Confirmation is set because every row here ages out at once, which is
    exactly the bulk case the guard exists to block.
    """
    monkeypatch.setenv("QPX_BOOK_RETENTION_CONFIRM", "1")
    path = db.path
    ladder = "[[0.5,100]]" * 20
    sizes = []
    for cycle in range(4):
        now = time.time()
        for i in range(1500):
            db.record_book_snapshot(
                ts_et="x", ts_epoch=now - 30 * 86400.0, market_id=f"c{cycle}-{i}",
                side="UP", mid=0.5, bid_levels_json=ladder, ask_levels_json=ladder)
        db.prune_book_snapshots(14)
        sizes.append(os.path.getsize(path))
    # Later cycles must not keep inflating the file.
    assert sizes[-1] <= sizes[1] * 1.10, sizes


def test_every_typed_config_field_is_documented():
    """config.py is the source of truth; .env.example must not fall behind it."""
    source = open("config.py").read()
    pattern = re.compile(
        r'field\(\s*default_factory=lambda:\s*_[ifbs]\("(QPX_[A-Z0-9_]+)"')
    declared = set(pattern.findall(source))
    documented = open(".env.example").read()
    missing = sorted(
        name for name in declared
        if not re.search(rf'^\s*#?\s*{name}\b', documented, re.M))
    assert missing == [], f"undocumented config: {missing}"


def test_a_first_prune_against_long_history_is_refused(db, monkeypatch):
    """The dangerous case: retention meeting months of accumulated history for
    the first time. Book depth cannot be refetched from any API, so a bulk
    delete must be opted into, not discovered afterwards."""
    monkeypatch.delenv("QPX_BOOK_RETENTION_CONFIRM", raising=False)
    _write(db, 300, age_days=60)
    _write(db, 50, age_days=1)
    assert db.prune_book_snapshots(14) == 0
    assert _rows(db) == 350


def test_bulk_prune_proceeds_once_acknowledged(db, monkeypatch):
    monkeypatch.setenv("QPX_BOOK_RETENTION_CONFIRM", "1")
    _write(db, 300, age_days=60)
    _write(db, 50, age_days=1)
    assert db.prune_book_snapshots(14) == 300
    assert _rows(db) == 50


def test_guard_never_fires_during_steady_state_trimming(db, monkeypatch):
    """An hourly trim removes a sliver. Requiring confirmation for that would
    make the guard useless noise and disk protection would never run."""
    monkeypatch.delenv("QPX_BOOK_RETENTION_CONFIRM", raising=False)
    _write(db, 1000, age_days=3)
    _write(db, 40, age_days=15)
    assert db.prune_book_snapshots(14) == 40
    assert _rows(db) == 1000


def test_prune_batches_so_concurrent_writes_are_not_starved(db, monkeypatch):
    """A single-statement prune held the connection lock for ~1s at scale,
    stalling the WS feeds and the order path behind it. Batching must keep the
    lock available to other threads throughout."""
    import threading

    monkeypatch.setenv("QPX_BOOK_RETENTION_CONFIRM", "1")
    now = time.time()
    ladder = "[[0.523456,123.4567]]" * 10
    db._conn.executemany(
        "INSERT INTO book_snapshots (ts_et,ts_epoch,market_id,side,mid,"
        "bid_levels_json,ask_levels_json) VALUES (?,?,?,?,?,?,?)",
        [("x", now - 30 * 86400.0, f"m{i}", "UP", 0.5, ladder, ladder)
         for i in range(20_000)])
    db._conn.commit()

    worst = [0.0]
    stop = threading.Event()

    def writer():
        while not stop.is_set():
            t0 = time.perf_counter()
            db.record_book_snapshot(ts_et="x", ts_epoch=now, market_id="live",
                                    side="UP", mid=0.5)
            worst[0] = max(worst[0], time.perf_counter() - t0)

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    removed = db.prune_book_snapshots(14)
    stop.set()
    thread.join(timeout=5)

    assert removed == 20_000
    # Generous bound: the point is that no single write waits out the whole
    # prune, which is what an unbatched DELETE caused.
    assert worst[0] < 0.5, f"a concurrent write blocked for {worst[0]:.2f}s"


def test_prune_still_reports_the_full_count_across_batches(db, monkeypatch):
    """Batching must not truncate the reported total at one batch size."""
    from database import _PRUNE_BATCH

    monkeypatch.setenv("QPX_BOOK_RETENTION_CONFIRM", "1")
    _write(db, _PRUNE_BATCH + 250, age_days=40)
    assert db.prune_book_snapshots(14) == _PRUNE_BATCH + 250
    assert _rows(db) == 0
