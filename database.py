"""
database.py — SQLite persistence for QUANTUM PRIME X.

Thread-safe (single connection guarded by a lock, check_same_thread=False) so
the async departments and the dashboard thread can share it. Stores trades,
signals, predictions, settlements, performance metrics, historical market data,
model performance, and websocket health events.

All datetime values are stored as ET ISO-8601 strings (see config.now_et) to
keep the persisted record consistent with logs and dashboard.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import time
import threading
from typing import Any, Iterable

from config import DB_PATH, now_et
from logger import get_logger

log = get_logger("system")


def _json_safe(value: Any) -> Any:
    """Return a recursively strict-JSON-compatible telemetry value.

    Python's default JSON encoder emits ``NaN`` and infinities even though they
    are not valid JSON.  Persisting one of those values makes downstream model
    readers disagree about whether the row is usable, so normalize them to
    ``null`` at the single database boundary.
    """
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _strict_json(value: Any) -> str:
    # Callers may provide an already encoded JSON string for compatibility.
    # Decode it first so malformed/non-standard JSON never enters a *_json
    # column and valid input is normalized consistently.
    decoded = json.loads(value, parse_constant=lambda token: None) \
        if isinstance(value, str) else value
    return json.dumps(
        _json_safe(decoded), sort_keys=True, separators=(",", ":"),
        allow_nan=False)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    market_id       TEXT,
    event_id        TEXT,
    cycle           INTEGER,
    side            TEXT,            -- UP | DOWN
    mode            TEXT,            -- DRY_RUN | PAPER_TRADING | LIVE_TRADING
    entry_price     REAL,
    size_usd        REAL,
    shares          REAL,
    fees_usd        REAL DEFAULT 0,
    confidence      REAL,
    edge            REAL,
    status          TEXT,            -- OPEN | OPEN_RECOVERED | SETTLED | REJECTED | ORDER_UNKNOWN
    order_ref       TEXT
);

CREATE TABLE IF NOT EXISTS signals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    market_id       TEXT,
    cycle           INTEGER,
    name            TEXT,            -- momentum | order_flow | ...
    value           REAL,
    detail          TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    market_id       TEXT,
    cycle           INTEGER,
    price_to_beat   REAL,
    current_btc     REAL,
    distance        REAL,
    expected_resolution REAL,
    p_up            REAL,
    p_down          REAL,
    confidence      REAL,
    expected_value  REAL,
    prediction      TEXT,            -- UP | DOWN
    features_json   TEXT
);

-- Multi-slice prediction log: one row PER POLL TICK across a market's trade
-- window (not one per market). Kept separate from `predictions` so the
-- walk-forward join stays one-row-per-market and leakage-free, while
-- edge_research can segment edge by seconds-remaining within each market's life.
CREATE TABLE IF NOT EXISTS prediction_samples (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et             TEXT NOT NULL,
    market_id         TEXT,
    cycle             INTEGER,
    seconds_remaining REAL,
    p_up              REAL,
    p_raw             REAL,
    confidence        REAL,
    expected_value    REAL,
    prediction        TEXT,
    features_json     TEXT
);

CREATE TABLE IF NOT EXISTS settlements (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    market_id       TEXT,
    event_id        TEXT,
    cycle           INTEGER,
    price_to_beat   REAL,
    final_price     REAL,
    official_outcome TEXT,           -- UP | DOWN
    prediction      TEXT,
    result          TEXT,            -- WIN | LOSS
    pnl             REAL,
    source          TEXT,            -- OFFICIAL (live on-chain) | SIM (price proxy)
    final_price_source TEXT           -- verified oracle close vs local fallback
);

CREATE TABLE IF NOT EXISTS performance_metrics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    metric          TEXT,
    value           REAL
);

CREATE TABLE IF NOT EXISTS historical_market_data (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    source          TEXT,            -- binance | coinbase | polymarket
    field           TEXT,
    value           REAL
);

CREATE TABLE IF NOT EXISTS model_performance (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    model_version   TEXT,
    calibration_version TEXT,
    feature_version TEXT,
    trades          INTEGER,
    wins            INTEGER,
    win_rate        REAL,
    avg_edge        REAL
);

CREATE TABLE IF NOT EXISTS book_snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    ts_epoch        REAL,            -- wall-clock epoch seconds (for time alignment)
    market_id       TEXT,
    event_id        TEXT,            -- btc-updown-5m slug
    seconds_remaining REAL,          -- time to expiry when snapped (key backtest axis)
    side            TEXT,            -- UP | DOWN
    best_bid        REAL,
    best_ask        REAL,
    mid             REAL,
    spread          REAL,
    bid_depth_usd   REAL,            -- resting USDC depth, top levels (for slippage modeling)
    ask_depth_usd   REAL,
    bid_levels_json TEXT,            -- [[price,size],...] top-N ladder (per-level imbalance/slope/walls)
    ask_levels_json TEXT
);

CREATE TABLE IF NOT EXISTS websocket_health_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et           TEXT NOT NULL,
    feed            TEXT,            -- binance | coinbase | polymarket
    event           TEXT,            -- CONNECT | DISCONNECT | RECONNECT | GAP | STALE
    detail          TEXT
);

CREATE TABLE IF NOT EXISTS markets (
    market_id       TEXT PRIMARY KEY,
    event_id        TEXT,
    cycle           INTEGER,
    price_to_beat   REAL,
    up_token_id     TEXT,
    down_token_id   TEXT,
    expiry_et       TEXT,
    phase           TEXT,            -- DISCOVERED|ANALYZED|TRADED|EXPIRED|AWAITING_SETTLEMENT|SETTLED
    side            TEXT,            -- UP|DOWN (null if no trade)
    entry_price     REAL,
    size_usd        REAL,
    shares          REAL,
    fees_usd        REAL DEFAULT 0,
    fees_enabled    INTEGER DEFAULT 0,
    taker_fee_rate  REAL DEFAULT 0,
    confidence      REAL,
    edge            REAL,
    prediction      TEXT,
    p_up            REAL,
    p_raw           REAL,            -- probability BEFORE learned calibration (what calib fits on)
    final_price     REAL,            -- price captured at expiry (sim) / official (live)
    final_price_source TEXT,          -- POLYMARKET_CRYPTO_CLOSE|LOCAL_EXPIRY_FALLBACK|TEST
    official_outcome TEXT,
    result          TEXT,            -- WIN|LOSS|N/A
    pnl             REAL,
    settle_source   TEXT,            -- OFFICIAL (on-chain truth) | TEST | legacy SIM/NULL (quarantined)
    trade_db_id     INTEGER,
    discovered_et   TEXT,
    settled_et      TEXT
);

-- Auditable current->next pipeline events. Standby preparation is read-only;
-- READY records prove both isolated books were fresh before expiry, while
-- ACTIVATED proves the same immutable identity passed a fresh discovery check.
CREATE TABLE IF NOT EXISTS market_preparations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et               TEXT NOT NULL,
    current_market_id   TEXT NOT NULL,
    next_market_id      TEXT,
    status              TEXT NOT NULL, -- READY|NOT_READY|ACTIVATED|REJECTED
    reason              TEXT,
    ready_et            TEXT,
    activated_et        TEXT,
    refresh_count       INTEGER DEFAULT 0,
    up_book_age_seconds REAL,
    down_book_age_seconds REAL
);

-- Durable journal written BEFORE a live order is submitted. SUBMITTING,
-- PENDING, UNKNOWN, and FILLED_PENDING_LEDGER rows block a second order on the
-- same market until the first order is reconciled; this closes both the
-- timeout-after-accept and fill-before-local-ledger crash windows.
CREATE TABLE IF NOT EXISTS order_intents (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    intent_key         TEXT NOT NULL UNIQUE,
    ts_et              TEXT NOT NULL,
    updated_et         TEXT NOT NULL,
    market_id          TEXT NOT NULL,
    token_id           TEXT NOT NULL,
    side               TEXT NOT NULL,
    order_type         TEXT NOT NULL,
    requested_price    REAL,
    requested_notional REAL,
    requested_shares   REAL,
    attempts           INTEGER DEFAULT 0,
    status             TEXT NOT NULL,
    order_ref          TEXT,
    response_json      TEXT,
    error              TEXT
);

-- Event-level payloads live in compressed Parquet shards. SQLite keeps only
-- compact batch manifests so coverage/gaps can be audited without scanning all
-- raw files on the trading process.
CREATE TABLE IF NOT EXISTS event_batches (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et              TEXT NOT NULL,
    path               TEXT NOT NULL,
    format             TEXT NOT NULL,
    event_count        INTEGER NOT NULL,
    first_ts           REAL,
    last_ts            REAL,
    sources_json       TEXT,
    markets_json       TEXT,
    dropped_count      INTEGER DEFAULT 0,
    dropped_delta      INTEGER DEFAULT 0,
    recorder_run_id    TEXT
);

CREATE TABLE IF NOT EXISTS shadow_predictions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et              TEXT NOT NULL,
    market_id          TEXT NOT NULL,
    seconds_remaining  REAL,
    horizon            TEXT,
    model_version      TEXT,
    model_run_id       TEXT,
    market_p_up        REAL,
    p_up               REAL,
    lower_up           REAL,
    upper_up           REAL,
    side               TEXT,
    conservative_p     REAL,
    executable_price   REAL,
    conservative_edge  REAL,
    fill_probability   REAL,
    actionable         INTEGER,
    feature_coverage   REAL,
    reason             TEXT,
    features_json      TEXT
);

CREATE TABLE IF NOT EXISTS model_validation_runs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_et              TEXT NOT NULL,
    model_version      TEXT,
    model_run_id       TEXT,
    artifact_path      TEXT,
    status             TEXT,
    train_markets      INTEGER,
    test_markets       INTEGER,
    metrics_json       TEXT,
    notes              TEXT
);

CREATE INDEX IF NOT EXISTS idx_markets_phase  ON markets(phase);
CREATE INDEX IF NOT EXISTS idx_markets_expiry ON markets(expiry_et);
CREATE INDEX IF NOT EXISTS idx_settlements_market ON settlements(market_id);
CREATE INDEX IF NOT EXISTS idx_predictions_market ON predictions(market_id);
CREATE INDEX IF NOT EXISTS idx_predsamples_market ON prediction_samples(market_id);
CREATE INDEX IF NOT EXISTS idx_trades_market ON trades(market_id);
CREATE INDEX IF NOT EXISTS idx_booksnap_market ON book_snapshots(market_id);
CREATE INDEX IF NOT EXISTS idx_booksnap_epoch ON book_snapshots(ts_epoch);
CREATE INDEX IF NOT EXISTS idx_marketprep_current
    ON market_preparations(current_market_id, status);
CREATE INDEX IF NOT EXISTS idx_marketprep_next
    ON market_preparations(next_market_id, status);
CREATE INDEX IF NOT EXISTS idx_order_intents_market ON order_intents(market_id, status);
CREATE INDEX IF NOT EXISTS idx_event_batches_time ON event_batches(first_ts, last_ts);
CREATE INDEX IF NOT EXISTS idx_shadow_market ON shadow_predictions(market_id, horizon);
"""

_WRITABLE_TABLES = frozenset({
    "trades", "signals", "predictions", "prediction_samples", "settlements",
    "performance_metrics", "historical_market_data", "model_performance",
    "websocket_health_events", "book_snapshots", "markets", "order_intents",
    "market_preparations", "event_batches", "shadow_predictions",
    "model_validation_runs",
})


class Database:
    def __init__(self, path: str | None = None) -> None:
        # Read QPX_DB_PATH at CONSTRUCTION (not import) so a self-test that sets it
        # after this module is imported — but before the first get_db() — still
        # redirects to its throwaway DB. Falls back to the import-bound DB_PATH.
        self.path = str(path or os.getenv("QPX_DB_PATH", "").strip() or DB_PATH)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # Retention DELETEs free pages, but with the default auto_vacuum=NONE
        # SQLite only ever REUSES them — the file plateaus and never shrinks.
        # INCREMENTAL lets prune_book_snapshots() hand pages back to the OS
        # without a full VACUUM (which rewrites the file and would lock the
        # trade journal). MUST precede journal_mode: switching to WAL commits
        # the database header, after which auto_vacuum silently refuses to
        # change and this pragma becomes a no-op. An existing DB still needs a
        # one-time `VACUUM` to adopt it, which is why we never force it here.
        self._conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
        self._conn.execute("PRAGMA journal_mode=WAL;")
        # WAL + synchronous=NORMAL: commits no longer fsync on every write, so a
        # OneDrive sync spike can't freeze the asyncio loop (and the WS feeds) on a
        # blocking commit. Durable except the last txn on a power cut — fine for a
        # telemetry/trade log. busy_timeout avoids spurious "database is locked".
        # A live order journal must survive a process/host crash before the CLOB
        # response arrives. Paper telemetry may use NORMAL; live uses FULL.
        sync = "FULL" if os.getenv("BOT_MODE", "DRY_RUN").upper() == "LIVE_TRADING" else "NORMAL"
        self._conn.execute(f"PRAGMA synchronous={sync};")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA wal_autocheckpoint=400;")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        self._migrate()
        # Cache the identifiers SQLite itself recognizes. All values remain bound
        # parameters; this allow-list protects the few queries whose column names
        # must be constructed dynamically from typed keyword arguments.
        self._table_columns = {
            table: frozenset(row["name"] for row in self._conn.execute(
                "SELECT name FROM pragma_table_info(?)", (table,)))
            for table in _WRITABLE_TABLES
        }
        log.info("Database initialized at %s", self.path)

    def _migrate(self) -> None:
        """Add columns introduced after a DB was first created (CREATE TABLE IF
        NOT EXISTS won't alter an existing table). Idempotent and cheap."""
        with self._lock, self._conn:
            # Serialize schema inspection + ALTER statements across processes so
            # two simultaneous startups cannot both attempt the same migration.
            self._conn.execute("BEGIN IMMEDIATE")
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(settlements)")}
            if "source" not in cols:
                self._conn.execute("ALTER TABLE settlements ADD COLUMN source TEXT")
            if "final_price_source" not in cols:
                self._conn.execute(
                    "ALTER TABLE settlements ADD COLUMN final_price_source TEXT")
            bcols = {r["name"] for r in self._conn.execute(
                "PRAGMA table_info(book_snapshots)")}
            for column in ("bid_levels_json", "ask_levels_json"):
                if column not in bcols:
                    self._conn.execute(
                        f"ALTER TABLE book_snapshots ADD COLUMN {column} TEXT")
            mcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(markets)")}
            if "p_raw" not in mcols:
                self._conn.execute("ALTER TABLE markets ADD COLUMN p_raw REAL")
            if "final_price_source" not in mcols:
                self._conn.execute(
                    "ALTER TABLE markets ADD COLUMN final_price_source TEXT")
            if "settle_source" not in mcols:
                self._conn.execute("ALTER TABLE markets ADD COLUMN settle_source TEXT")
                # Backfill from each settled market's settlement source so legacy
                # SIM / unsourced (NULL) outcomes are quarantined from training and
                # backtests; only genuine OFFICIAL rows count going forward.
                self._conn.execute(
                    "UPDATE markets SET settle_source = ("
                    "  SELECT s.source FROM settlements s "
                    "  WHERE s.market_id = markets.market_id ORDER BY s.id DESC LIMIT 1) "
                    "WHERE settle_source IS NULL AND phase = 'SETTLED'")
            for name, ddl in (
                ("fees_usd", "REAL DEFAULT 0"),
                ("fees_enabled", "INTEGER DEFAULT 0"),
                ("taker_fee_rate", "REAL DEFAULT 0"),
            ):
                if name not in mcols:
                    self._conn.execute(f"ALTER TABLE markets ADD COLUMN {name} {ddl}")
            tcols = {r["name"] for r in self._conn.execute("PRAGMA table_info(trades)")}
            if "fees_usd" not in tcols:
                self._conn.execute("ALTER TABLE trades ADD COLUMN fees_usd REAL DEFAULT 0")
            scols = {r["name"] for r in self._conn.execute(
                "PRAGMA table_info(shadow_predictions)")}
            if "model_run_id" not in scols:
                self._conn.execute(
                    "ALTER TABLE shadow_predictions ADD COLUMN model_run_id TEXT")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_shadow_run "
                "ON shadow_predictions(model_run_id, market_id, horizon)")
            vcols = {r["name"] for r in self._conn.execute(
                "PRAGMA table_info(model_validation_runs)")}
            if "model_run_id" not in vcols:
                self._conn.execute(
                    "ALTER TABLE model_validation_runs ADD COLUMN model_run_id TEXT")
            ecols = {r["name"] for r in self._conn.execute(
                "PRAGMA table_info(event_batches)")}
            if "dropped_delta" not in ecols:
                self._conn.execute(
                    "ALTER TABLE event_batches ADD COLUMN dropped_delta INTEGER DEFAULT 0")
            if "recorder_run_id" not in ecols:
                self._conn.execute(
                    "ALTER TABLE event_batches ADD COLUMN recorder_run_id TEXT")
            # Repair a legacy crash window: older releases committed the market's
            # SETTLED phase before marking its individual fill rows. A crash in
            # between left those rows OPEN forever because settled markets are no
            # longer swept by the checker.
            self._conn.execute(
                "UPDATE trades SET status='SETTLED' "
                "WHERE status IN ('OPEN','OPEN_RECOVERED') AND market_id IN "
                "(SELECT market_id FROM markets WHERE phase='SETTLED')")

    # -- low level -----------------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            try:
                cur = self._conn.execute(sql, tuple(params))
                self._conn.commit()
                return cur
            except Exception:
                self._conn.rollback()
                raise

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    def _validate_columns(self, table: str, columns: Iterable[str],
                          *, allow_id: bool = False) -> None:
        allowed = self._table_columns.get(table)
        names = tuple(str(name) for name in columns)
        invalid = sorted({name for name in names
                          if allowed is None or name not in allowed
                          or (name == "id" and not allow_id)})
        if invalid:
            raise ValueError(
                f"unsupported database field(s) for {table}: {', '.join(invalid)}")

    def _insert(self, table: str, row: dict[str, Any]) -> int:
        row = {**row, "ts_et": row.get("ts_et") or now_et().isoformat()}
        self._validate_columns(table, row)
        cols = ", ".join(row.keys())
        marks = ", ".join("?" for _ in row)
        cur = self.execute(
            f"INSERT INTO {table} ({cols}) VALUES ({marks})",  # nosec B608
            list(row.values())
        )
        return int(cur.lastrowid)

    # -- typed inserts -------------------------------------------------------
    def record_trade(self, **kw) -> int:
        return self._insert("trades", kw)

    def record_prediction(self, **kw) -> int:
        if "features_json" in kw:
            kw["features_json"] = _strict_json(kw["features_json"])
        return self._insert("predictions", kw)

    def record_prediction_sample(self, **kw) -> int:
        if "features_json" in kw:
            kw["features_json"] = _strict_json(kw["features_json"])
        return self._insert("prediction_samples", kw)

    def record_settlement(self, **kw) -> int:
        return self._insert("settlements", kw)

    def record_metric(self, metric: str, value: float) -> int:
        return self._insert("performance_metrics", {"metric": metric, "value": value})

    def record_market_data(self, source: str, field: str, value: float) -> int:
        return self._insert(
            "historical_market_data", {"source": source, "field": field, "value": value}
        )

    def record_model_performance(self, **kw) -> int:
        return self._insert("model_performance", kw)

    def record_ws_event(self, feed: str, event: str, detail: str = "") -> int:
        return self._insert(
            "websocket_health_events", {"feed": feed, "event": event, "detail": detail}
        )

    def record_book_snapshot(self, **kw) -> int:
        return self._insert("book_snapshots", kw)

    def record_market_preparation(self, **kw) -> int:
        return self._insert("market_preparations", kw)

    def prune_book_snapshots(self, max_age_days: float) -> int:
        """Drop ladder snapshots older than `max_age_days`; returns rows removed.

        This is the only table with unbounded growth — the fine-cadence sampler
        writes two rows a second near expiry. Old ladders also age out of
        usefulness: depth from a different volatility regime trains nothing.

        Rows with a NULL ts_epoch predate the column and are left alone rather
        than guessed at. 0 or less disables pruning entirely.
        """
        if max_age_days is None or max_age_days <= 0:
            return 0
        cutoff = time.time() - float(max_age_days) * 86400.0
        with self._lock:
            doomed = int(self._conn.execute(
                "SELECT COUNT(*) FROM book_snapshots "
                "WHERE ts_epoch IS NOT NULL AND ts_epoch < ?", (cutoff,)
            ).fetchone()[0] or 0)
            if not doomed:
                return 0
            total = int(self._conn.execute(
                "SELECT COUNT(*) FROM book_snapshots").fetchone()[0] or 0)
            # Steady-state pruning trims a sliver per hour. A prune that would
            # take most of the table means retention is meeting a long history
            # for the first time — and book depth is the one thing in this
            # system that cannot be backfilled from any API. Refuse, explain,
            # and make the operator opt in rather than discovering it after.
            if total and doomed / total > _PRUNE_BULK_FRACTION and not _prune_confirmed():
                log.warning(
                    "[db] snapshot prune SKIPPED: would delete %d of %d rows "
                    "(%.0f%%) older than %.1fd. Book depth is not backfillable. "
                    "Back up the DB, then set QPX_BOOK_RETENTION_CONFIRM=1 to "
                    "allow it, or raise QPX_BOOK_RETENTION_DAYS to keep more.",
                    doomed, total, doomed / total * 100.0, float(max_age_days))
                return 0
        # Chunked on purpose. A single DELETE of a 14-day backlog measured
        # ~1s at 200k rows and scales from there, and it holds the connection
        # lock for the whole duration — which stalls the WS feeds and the
        # trade path behind it. Batching releases the lock between commits so
        # live writes can interleave.
        removed = 0
        while True:
            with self._lock:
                cur = self._conn.execute(
                    "DELETE FROM book_snapshots WHERE id IN ("
                    "  SELECT id FROM book_snapshots"
                    "  WHERE ts_epoch IS NOT NULL AND ts_epoch < ? LIMIT ?)",
                    (cutoff, _PRUNE_BATCH))
                batch = int(cur.rowcount or 0)
                self._conn.commit()
            removed += batch
            if batch < _PRUNE_BATCH:
                break
        with self._lock:
            if removed:
                # No-op unless auto_vacuum=INCREMENTAL is actually in force, so
                # this is safe on a legacy DB that was created without it.
                try:
                    # Bounded: an unqualified incremental_vacuum releases the
                    # entire freelist in one lock hold, which is the same stall
                    # the batching above exists to avoid. Pages left over are
                    # reclaimed by the next hourly prune.
                    self._conn.execute(
                        f"PRAGMA incremental_vacuum({_PRUNE_VACUUM_PAGES});")
                    self._conn.commit()
                except sqlite3.Error:
                    pass
        return removed

    def record_event_batch(self, **kw) -> int:
        return self._insert("event_batches", kw)

    def record_shadow_prediction(self, **kw) -> int:
        if "features_json" in kw:
            kw["features_json"] = _strict_json(kw["features_json"])
        return self._insert("shadow_predictions", kw)

    def record_model_validation(self, **kw) -> int:
        if "metrics_json" in kw:
            kw["metrics_json"] = _strict_json(kw["metrics_json"])
        return self._insert("model_validation_runs", kw)

    # -- live order intent journal -----------------------------------------
    def create_order_intent(self, intent_key: str, **fields) -> int:
        now = now_et().isoformat()
        reserved = {"id", "intent_key", "ts_et", "updated_et"} & set(fields)
        if reserved:
            raise ValueError("order-intent identity fields cannot be overridden")
        row = {**fields, "intent_key": intent_key, "ts_et": now, "updated_et": now}
        self._validate_columns("order_intents", row)
        market_id = str(row.get("market_id") or "")
        if not market_id:
            raise ValueError("order-intent market_id is required")
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        # BEGIN IMMEDIATE closes the cross-process check/insert race: two bot
        # processes sharing this DB cannot both journal an active order for the
        # same market and then submit duplicates.
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                active = self._conn.execute(
                    "SELECT intent_key FROM order_intents WHERE market_id=? "
                    "AND status IN "
                    "('SUBMITTING','PENDING','UNKNOWN','FILLED_PENDING_LEDGER') "
                    "LIMIT 1", (market_id,)).fetchone()
                if active is not None:
                    raise RuntimeError(
                        f"active order intent already exists for market {market_id}")
                cur = self._conn.execute(
                    f"INSERT INTO order_intents ({cols}) VALUES ({marks})",  # nosec B608
                    tuple(row.values()))
                self._conn.commit()
                return int(cur.lastrowid)
            except Exception:
                self._conn.rollback()
                raise

    def update_order_intent(self, intent_key: str, **fields) -> None:
        reserved = {"id", "intent_key", "ts_et", "updated_et"} & set(fields)
        if reserved:
            raise ValueError("order-intent identity fields cannot be updated")
        fields["updated_et"] = now_et().isoformat()
        self._validate_columns("order_intents", fields)
        sets = ", ".join(f"{key} = ?" for key in fields)
        self.execute(
            f"UPDATE order_intents SET {sets} WHERE intent_key = ?",  # nosec B608
            (*fields.values(), intent_key))

    def unresolved_order_intent(self, market_id: str):
        rows = self.query(
            "SELECT * FROM order_intents WHERE market_id = ? "
            "AND status IN "
            "('SUBMITTING','PENDING','UNKNOWN','FILLED_PENDING_LEDGER') "
            "ORDER BY id DESC LIMIT 1", (market_id,))
        return rows[0] if rows else None

    def unresolved_order_intent_by_ref(self, order_ref: str):
        """Return one unresolved intent for an exact exchange order reference.

        Authenticated user-stream events are treated only as hints.  Resolving
        the reference through the durable journal before scheduling a REST
        reconciliation prevents unrelated or stale user events from waking the
        accounting path for the active market.
        """
        ref = str(order_ref or "").strip()
        if not ref:
            return None
        rows = self.query(
            "SELECT * FROM order_intents WHERE order_ref = ? "
            "AND status IN "
            "('SUBMITTING','PENDING','UNKNOWN','FILLED_PENDING_LEDGER') "
            "ORDER BY id DESC LIMIT 1", (ref,))
        return rows[0] if rows else None

    def unresolved_order_intents(self) -> list[sqlite3.Row]:
        return self.query(
            "SELECT * FROM order_intents WHERE status IN "
            "('SUBMITTING','PENDING','UNKNOWN','FILLED_PENDING_LEDGER') "
            "ORDER BY id ASC")

    # -- markets lifecycle ---------------------------------------------------
    def record_market(self, market_id: str, **fields) -> None:
        """Insert a market row, refreshing immutable market identity on repeats.

        Discovery can see the same live market more than once, especially after
        restarts. Refresh only identity/reference fields so a corrected PTB or
        token list can land without resetting lifecycle/trade columns.
        """
        market_id = str(market_id or "").strip()
        if not market_id:
            raise ValueError("market_id is required")
        fields.setdefault("discovered_et", now_et().isoformat())
        self._validate_columns("markets", ("market_id", *fields))
        cols = ["market_id"] + list(fields.keys())
        marks = ", ".join("?" for _ in cols)
        refreshable = (
            "event_id", "cycle", "price_to_beat", "up_token_id", "down_token_id",
            "expiry_et", "fees_enabled", "taker_fee_rate",
        )
        updates = ", ".join(
            f"{k} = excluded.{k}" for k in refreshable if k in fields
        )
        # Identity may be corrected only before analysis. Once a decision, order,
        # or settlement exists, rediscovery must not rewrite the strike/tokens
        # underneath point-in-time features or an open/settled position.
        conflict = (
            f" ON CONFLICT(market_id) DO UPDATE SET {updates} "  # nosec B608
            "WHERE markets.phase IS NULL OR markets.phase = 'DISCOVERED'"
            if updates else " ON CONFLICT(market_id) DO NOTHING")
        with self._lock:
            try:
                self._conn.execute(
                    f"INSERT INTO markets ({', '.join(cols)}) VALUES ({marks}){conflict}",  # nosec B608
                    (market_id, *fields.values()),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def update_market(self, market_id: str, **fields) -> None:
        if not fields:
            return
        if "market_id" in fields or "id" in fields:
            raise ValueError("market identity fields cannot be updated")
        self._validate_columns("markets", fields)
        sets = ", ".join(f"{k} = ?" for k in fields)
        self.execute(
            f"UPDATE markets SET {sets} WHERE market_id = ?",  # nosec B608
            (*fields.values(), market_id),
        )

    def get_market(self, market_id: str):
        rows = self.query("SELECT * FROM markets WHERE market_id = ?", (market_id,))
        return rows[0] if rows else None

    def market_already_traded(self, market_id: str) -> bool:
        """True if filled or if a live submission is unresolved.

        Treating UNKNOWN as clear would recreate the exact timeout duplicate this
        journal is intended to prevent.
        """
        rows = self.query(
            "SELECT side FROM markets WHERE market_id = ? AND side IS NOT NULL",
            (market_id,))
        return bool(rows) or self.unresolved_order_intent(market_id) is not None

    def markets_in_phase(self, *phases: str) -> list[sqlite3.Row]:
        if not phases:
            return []
        marks = ", ".join("?" for _ in phases)
        return self.query(
            f"SELECT * FROM markets WHERE phase IN ({marks}) ORDER BY expiry_et ASC",  # nosec B608
            phases)

    def pending_settlement_count(self) -> int:
        rows = self.query(
            "SELECT COUNT(*) c FROM markets "
            "WHERE phase IN ('EXPIRED','AWAITING_SETTLEMENT') "
            "OR (phase = 'TRADED' AND expiry_et <= ?)",
            (now_et().isoformat(),),
        )
        return int(rows[0]["c"]) if rows else 0

    # -- reads used by portfolio/analytics ----------------------------------
    def settled_trades(self, official_only: bool = False) -> list[sqlite3.Row]:
        """Settled rows oldest->newest, de-duped by market/source.

        Official settlement sweeps can race after a restart or duplicate process;
        if two rows exist for the same market and source, portfolio accounting must
        count that market once. Keep the latest row (the most corrected record)
        without deleting the historical duplicate. official_only=True returns only
        on-chain OFFICIAL settlements for bankroll/risk accounting.
        """
        return self.query(
            """
            SELECT s.*
            FROM settlements s
            WHERE (? = 0 OR s.source = 'OFFICIAL')
              AND (
                s.market_id IS NULL
                OR s.id = (
                    SELECT MAX(s2.id)
                    FROM settlements s2
                    WHERE s2.market_id = s.market_id
                      AND COALESCE(s2.source, '') = COALESCE(s.source, '')
                )
              )
            ORDER BY s.id ASC
            """, (int(official_only),)
        )
    def finalize_market_settlement(
            self, settlement: dict[str, Any], market_fields: dict[str, Any],
            *, expected_market: dict[str, Any] | None = None) -> bool:
        """Atomically insert settlement, settle market, and close all fill rows.

        Returns False when another checker/process already finalized the market,
        an active order intent appeared, or the caller's market snapshot became
        stale. The snapshot comparison and unresolved-intent check happen under
        the same write transaction as finalization, preventing reconciliation
        from turning a real fill into an ``N/A`` settlement.
        """
        market_id = str(settlement.get("market_id") or "")
        if not market_id:
            raise ValueError("settlement market_id is required")
        row = {**settlement, "ts_et": settlement.get("ts_et") or now_et().isoformat()}
        self._validate_columns("settlements", row)
        columns = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        fields = dict(market_fields)
        if not fields:
            raise ValueError("market settlement fields are required")
        if "market_id" in fields or "id" in fields:
            raise ValueError("market settlement cannot update identity fields")
        self._validate_columns("markets", fields)
        expected = dict(expected_market or {})
        if "market_id" in expected or "id" in expected:
            raise ValueError("expected market snapshot cannot include identity fields")
        self._validate_columns("markets", expected)
        sets = ", ".join(f"{key} = ?" for key in fields)
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                current = self._conn.execute(
                    "SELECT * FROM markets WHERE market_id=?", (market_id,)).fetchone()
                if current is None:
                    raise RuntimeError(f"market {market_id} is missing")
                if current["phase"] == "SETTLED":
                    self._conn.commit()
                    return False
                unresolved = self._conn.execute(
                    "SELECT 1 FROM order_intents WHERE market_id=? AND status IN "
                    "('SUBMITTING','PENDING','UNKNOWN','FILLED_PENDING_LEDGER') "
                    "LIMIT 1", (market_id,)).fetchone()
                if unresolved is not None or any(
                        current[key] != value for key, value in expected.items()):
                    self._conn.commit()
                    return False
                self._conn.execute(
                    f"INSERT INTO settlements ({columns}) VALUES ({marks})",  # nosec B608
                    tuple(row.values()))
                self._conn.execute(
                    f"UPDATE markets SET {sets} WHERE market_id = ?",  # nosec B608
                    (*fields.values(), market_id))
                self._conn.execute(
                    "UPDATE trades SET status='SETTLED' WHERE market_id=? "
                    "AND status IN ('OPEN','OPEN_RECOVERED')", (market_id,))
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_DB: Database | None = None
_PRUNE_BULK_FRACTION = 0.50
# Rows deleted per transaction. Small enough that the connection lock is never
# held long enough to stall a feed read or an order write.
_PRUNE_BATCH = 2_000
_PRUNE_VACUUM_PAGES = 1_000


def _prune_confirmed() -> bool:
    """Operator acknowledgement for a prune that would clear most of history."""
    return os.getenv("QPX_BOOK_RETENTION_CONFIRM", "").strip().lower() in {
        "1", "true", "yes", "on"}


_DB_LOCK = threading.Lock()


def get_db() -> Database:
    global _DB
    if _DB is None:
        with _DB_LOCK:
            if _DB is None:
                _DB = Database()
    return _DB


# Tables that hold run history (everything except schema). Order doesn't matter
# for DELETE since there are no FK constraints.
_DATA_TABLES = (
    "trades", "signals", "predictions", "prediction_samples", "settlements",
    "performance_metrics", "historical_market_data", "model_performance",
    "websocket_health_events", "markets", "book_snapshots", "event_batches",
    "shadow_predictions", "model_validation_runs", "order_intents",
    "market_preparations",
)


def reset_database(backup: bool = True) -> str | None:
    """Wipe ALL run history (every data table) for a clean-history run — schema is
    kept. Backs up a consistent DB snapshot to backups/ first (returns its path)
    so the wipe is recoverable. DESTRUCTIVE: this erases accumulated OFFICIAL
    outcomes / logged markets / book snapshots used by calibration & backtests."""
    import os
    import sqlite3
    import time

    from config import PROJECT_ROOT

    db = get_db()
    bpath = None
    with db._lock:
        if backup:
            ts = time.strftime("%Y%m%d_%H%M%S")
            bdir = os.path.join(str(PROJECT_ROOT), "backups")
            os.makedirs(bdir, exist_ok=True)
            bpath = os.path.join(bdir, f"qpx_prewipe_{ts}.db")
            dst = sqlite3.connect(bpath)
            with dst:
                db._conn.backup(dst)
            dst.close()
        try:
            db._conn.execute("BEGIN IMMEDIATE")
            for table in _DATA_TABLES:
                try:
                    db._conn.execute(
                        f"DELETE FROM {table}")  # nosec B608
                except sqlite3.OperationalError:
                    pass   # table absent on an older schema — skip
            db._conn.commit()
        except Exception:
            db._conn.rollback()
            raise
    log.warning("reset_database: history wiped (backup=%s)", bpath or "none")
    return bpath


if __name__ == "__main__":
    db = get_db()
    tid = db.record_trade(
        market_id="TEST", event_id="EVT", cycle=1, side="UP", mode="DRY_RUN",
        entry_price=0.52, size_usd=10.0, shares=19.2, confidence=0.61,
        edge=0.04, status="OPEN", order_ref="dry-0001",
    )
    print("inserted trade id:", tid)
    db.record_settlement(
        market_id="TEST", event_id="EVT", cycle=1, price_to_beat=68000.0,
        final_price=68010.0, official_outcome="UP", prediction="UP",
        result="WIN", pnl=9.2,
    )
    print("settlements:", [dict(r) for r in db.settled_trades()])
