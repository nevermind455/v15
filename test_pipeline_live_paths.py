"""Coverage for the two V15.3 paths the rest of the suite cannot reach.

``conftest`` sets ``QPX_REQUIRE_PREPARED_MARKET=0`` and ``QPX_SIMULATE=1``, so
two production code paths never execute under pytest:

1. ``Scheduler._entry_readiness(pred)`` — the synchronized-sample quality gate
   that decides whether a live decision may reach an order at all.  Only its
   rejection branch was covered.  A contract that can never be *satisfied* fails
   closed silently: the bot simply never trades, and every existing test still
   passes.  ``test_valid_synchronized_sample_opens_entry`` pins the accepting
   branch so that regression is caught.

2. ``NextMarketPreparer._fetch_pair`` — ``is_simulate()`` short-circuits it, so
   the real ``GET /book`` standby fetch was never exercised.  These tests run it
   against a local stub of the official CLOB endpoint.

Neither test requires network access; the stub binds an ephemeral loopback port.
"""
from __future__ import annotations

import time
import unittest
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import conftest  # noqa: F401 - isolate runtime state before project imports
del conftest

from config import get_config, now_et
from decision_snapshot import (
    assess_sample_quality,
    capture_decision_books,
    quality_limits_from_config,
)
from market_discovery_department import MarketDiscoveryDepartment, PreparedMarket
from market_pipeline import NextMarketPreparer, StandbyPreparation
from probability_model import FEATURE_NAMES
from scheduler import Scheduler

MARKET_ID = "0xcondition-next"
UP_TOKEN = "71321045679252212594626385532706912750332728571942532289631379312455583992563"
DOWN_TOKEN = "52114319501245915516055106046884209969926127482827954674443846427813813222426"


# --------------------------------------------------------------------------
# 1. Synchronized-sample gate — the accepting branch
# --------------------------------------------------------------------------
class _StubBook:
    def __init__(self, bids, asks) -> None:
        self.bids = bids
        self.asks = asks


class _StubData:
    """Minimal stand-in exposing only what the snapshot layer reads."""

    pm_book_synchronized = True

    def __init__(self, *, book_age: float = 0.4,
                 chainlink_age: float = 0.6) -> None:
        self._book_age = book_age
        self._chainlink_age = chainlink_age
        self.pm_up_book = _StubBook(
            [[0.49, 500.0], [0.48, 300.0]], [[0.51, 500.0], [0.52, 300.0]])
        self.pm_down_book = _StubBook(
            [[0.48, 400.0], [0.47, 200.0]], [[0.52, 400.0], [0.53, 200.0]])

    def pm_book_age(self, _side: str) -> float:
        return self._book_age

    def price_feed_ages(self) -> dict:
        return {"chainlink": self._chainlink_age}


def _healthy_features(limits: dict) -> dict:
    features = {name: 0.1 for name in FEATURE_NAMES}
    features["spot_flow_coverage_5"] = 0.95
    features["spot_active_venues_5"] = float(
        limits["min_spot_active_venues"]) + 2.0
    return features


def _ready_scheduler(cfg) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.cfg = replace(
        cfg,
        cycle=replace(cfg.cycle, require_prepared_market=True,
                      require_synchronized_sample=True,
                      startup_warmup_seconds=0.0))
    scheduler._active_market_prepared = True
    scheduler._started_monotonic = time.monotonic() - 10.0
    return scheduler


class SynchronizedSampleGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = get_config()
        self.limits = quality_limits_from_config(self.cfg)
        self.features = _healthy_features(self.limits)
        self.data = _StubData()
        self.books = capture_decision_books(self.data)
        self.scheduler = _ready_scheduler(self.cfg)

    def _quality(self, data=None, books=None, latency_ms: float = 45.0) -> dict:
        return assess_sample_quality(
            data or self.data, self.features, books or self.books,
            self.cfg, latency_ms).to_dict()

    def _readiness(self, quality, books=None):
        return self.scheduler._entry_readiness(SimpleNamespace(
            sample_quality=quality, model_features=self.features,
            decision_books=books or self.books))

    def test_contract_is_satisfiable_by_a_healthy_sample(self) -> None:
        """A healthy feed must actually produce ``valid=True``.

        If this fails the V15 quality contract has become unsatisfiable and the
        bot can no longer take any entry, in any mode.
        """
        quality = assess_sample_quality(
            self.data, self.features, self.books, self.cfg, 45.0)
        self.assertTrue(quality.valid, quality.reasons)
        self.assertEqual(quality.reasons, ())
        self.assertGreater(quality.score, 0.0)

    def test_valid_synchronized_sample_opens_entry(self) -> None:
        ready, reason = self._readiness(self._quality())
        self.assertTrue(ready, reason)
        self.assertIn("synchronized active sample", reason)

    def test_recomputed_score_rejects_a_tampered_quality_row(self) -> None:
        quality = self._quality()
        tampered = {**quality, "score": min(1.0, quality["score"] + 0.05)}
        ready, reason = self._readiness(tampered)
        self.assertFalse(ready)
        self.assertIn("not synchronized", reason)

    def test_unsynchronized_books_block_entry(self) -> None:
        books = {**self.books, "synchronized": False}
        ready, reason = self._readiness(self._quality(books=books), books=books)
        self.assertFalse(ready)
        self.assertIn("not synchronized", reason)

    def test_stale_book_blocks_entry(self) -> None:
        stale = _StubData(
            book_age=self.limits["max_book_age_seconds"] + 1.0)
        books = capture_decision_books(stale)
        ready, reason = self._readiness(
            self._quality(data=stale, books=books), books=books)
        self.assertFalse(ready)
        self.assertIn("not synchronized", reason)

    def test_stale_chainlink_blocks_entry(self) -> None:
        stale = _StubData(
            chainlink_age=self.limits["max_chainlink_age_seconds"] + 1.0)
        ready, reason = self._readiness(self._quality(data=stale))
        self.assertFalse(ready)
        self.assertIn("not synchronized", reason)

    def test_excess_latency_blocks_entry(self) -> None:
        latency = self.limits["max_feed_latency_ms"] + 1.0
        ready, reason = self._readiness(self._quality(latency_ms=latency))
        self.assertFalse(ready)
        self.assertIn("not synchronized", reason)


# --------------------------------------------------------------------------
# 2. Live standby book fetch — real HTTP, stubbed endpoint
# --------------------------------------------------------------------------
def _prepared_market() -> PreparedMarket:
    start = now_et() + timedelta(seconds=10)
    return PreparedMarket(
        market_id=MARKET_ID, event_id="btc-updown-5m-1900000000",
        start_et=start,
        expiration_et=start + timedelta(seconds=300),
        settlement_et=start + timedelta(seconds=305),
        up_token_id=UP_TOKEN, down_token_id=DOWN_TOKEN,
        fees_enabled=False, taker_fee_rate=0.0)


try:  # aiohttp is a hard runtime dependency; skip cleanly if absent.
    from aiohttp import web as _web
except ImportError:  # pragma: no cover - exercised only on a partial install
    _web = None


@unittest.skipIf(_web is None, "aiohttp is not installed")
class StandbyBookFetchTests(unittest.IsolatedAsyncioTestCase):
    """Exercise ``_fetch_pair`` against a stub of the official ``GET /book``."""

    async def asyncSetUp(self) -> None:
        self.requests: list[str] = []
        self.status = 200
        self.mutate = None            # optional payload rewriter

        async def handler(request):
            token = request.query.get("token_id", "")
            self.requests.append(token)
            if self.status != 200:
                return _web.json_response({"error": "nope"},
                                          status=self.status)
            payload = {
                "market": MARKET_ID,
                "asset_id": token,
                "hash": f"hash-{token[:6]}",
                "timestamp": str(int(time.time() * 1000)),
                "bids": [{"price": "0.47", "size": "500"},
                         {"price": "0.49", "size": "100"},
                         {"price": "0.48", "size": "300"}],
                "asks": [{"price": "0.53", "size": "500"},
                         {"price": "0.51", "size": "100"},
                         {"price": "0.52", "size": "300"}],
                "min_order_size": "5",
                "tick_size": "0.01",
                "neg_risk": False,
            }
            if self.mutate is not None:
                payload = self.mutate(payload)
            return _web.json_response(payload)

        app = _web.Application()
        app.router.add_get("/book", handler)
        self._runner = _web.AppRunner(app)
        await self._runner.setup()
        site = _web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = self._runner.addresses[0][1]

        import market_pipeline

        self._module = market_pipeline
        self._real_is_simulate = market_pipeline.is_simulate
        market_pipeline.is_simulate = lambda: False   # take the HTTP branch

        cfg = get_config()
        self.preparer = NextMarketPreparer(discovery=None, execution=None)
        self.preparer.cfg = replace(
            cfg, feeds=replace(cfg.feeds,
                               polymarket_clob_rest=f"http://127.0.0.1:{port}"))
        self.market = _prepared_market()

    async def asyncTearDown(self) -> None:
        self._module.is_simulate = self._real_is_simulate
        from http_client import close_http_clients
        await close_http_clients()
        await self._runner.cleanup()

    async def test_live_fetch_produces_a_ready_isolated_pair(self) -> None:
        up, down = await self.preparer._fetch_pair(self.market)

        self.assertEqual((up.side, up.token_id), ("UP", UP_TOKEN))
        self.assertEqual((down.side, down.token_id), ("DOWN", DOWN_TOKEN))
        self.assertEqual(up.market_id, MARKET_ID)
        # Ladders arrive unsorted; the parser must order them by side.
        self.assertEqual(up.best_bid, 0.49)
        self.assertEqual(up.best_ask, 0.51)
        # Trading constraints must survive the round trip for the live guard.
        self.assertEqual(up.tick_size, 0.01)
        self.assertEqual(up.min_order_size, 5.0)
        self.assertIs(up.neg_risk, False)

        preparation = StandbyPreparation(
            market=self.market, discovered_monotonic=time.monotonic(),
            up_book=up, down_book=down, metadata_prewarmed=True)
        ready, reason = preparation.readiness(
            self.preparer.cfg.cycle.next_market_book_max_age_seconds,
            require_metadata=True)
        self.assertTrue(ready, reason)

    async def test_both_tokens_are_fetched_exactly_once(self) -> None:
        """Guards against a copy-paste that fetches one token twice."""
        await self.preparer._fetch_pair(self.market)
        self.assertEqual(sorted(self.requests), sorted([UP_TOKEN, DOWN_TOKEN]))

    async def test_http_error_is_raised_not_swallowed(self) -> None:
        self.status = 503
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            await self.preparer._fetch_pair(self.market)

    async def test_cross_market_response_is_rejected(self) -> None:
        self.mutate = lambda payload: {**payload, "market": "0xsome-other"}
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            await self.preparer._fetch_pair(self.market)

    async def test_crossed_book_is_rejected(self) -> None:
        self.mutate = lambda payload: {
            **payload, "asks": [{"price": "0.40", "size": "10"}]}
        with self.assertRaisesRegex(ValueError, "crossed standby order book"):
            await self.preparer._fetch_pair(self.market)

    async def test_textual_negative_risk_is_rejected(self) -> None:
        """``neg_risk: "false"`` must not survive as a bool via truthiness."""
        self.mutate = lambda payload: {**payload, "neg_risk": "false"}
        with self.assertRaisesRegex(ValueError, "trading constraints"):
            await self.preparer._fetch_pair(self.market)

    async def test_missing_trading_constraints_are_rejected(self) -> None:
        def drop(payload):
            payload = dict(payload)
            payload.pop("tick_size")
            return payload

        self.mutate = drop
        with self.assertRaisesRegex(ValueError, "missing order-book trading"):
            await self.preparer._fetch_pair(self.market)


# --------------------------------------------------------------------------
# 3. Corroborated clock alignment
# --------------------------------------------------------------------------
class ClockSynchronizationTests(unittest.TestCase):
    def test_large_offset_aligns_public_feeds_but_keeps_live_blocked(self) -> None:
        from datetime import datetime, timezone
        from email.utils import format_datetime

        import market_discovery_department as discovery
        from config import (
            clock_status,
            corrected_clock_status,
            get_clock_offset,
            set_clock_offset,
            set_clock_status,
        )
        from data_department import DataDepartment

        discovery._CLOCK_SAMPLES.clear()
        set_clock_offset(0.0)
        set_clock_status(False, "test setup")
        try:
            needed = max(3, min(9, int(get_config().feeds.clock_sample_count)))
            for _ in range(needed):
                server = datetime.now(timezone.utc) + timedelta(seconds=4.5)
                MarketDiscoveryDepartment._sync_clock(
                    format_datetime(server, usegmt=True))

            self.assertGreater(abs(get_clock_offset()), 2.0)
            self.assertFalse(clock_status()[0])
            self.assertTrue(corrected_clock_status()[0])
            department = DataDepartment()
            event_ms = (time.time() + get_clock_offset()) * 1000.0
            self.assertTrue(department._event_time_valid(event_ms, "chainlink"))
        finally:
            discovery._CLOCK_SAMPLES.clear()
            set_clock_offset(0.0)
            set_clock_status(False, "test reset")

    def test_unsafe_clock_collects_small_future_skew_but_rejects_gross_skew(self) -> None:
        from config import set_clock_offset, set_clock_status
        from data_department import DataDepartment

        set_clock_offset(0.0)
        set_clock_status(False, "host clock awaiting corroboration")
        try:
            department = DataDepartment()
            future_ms = (time.time() + 4.0) * 1000.0
            self.assertTrue(department._event_time_valid(
                future_ms, "coinbase", required=True))
            self.assertTrue(department.data.add_cb_trade(
                68_000.0, 0.01, "buy", event_ts=future_ms, trade_id="future-4s"))

            gross_future_ms = (time.time() + 60.0) * 1000.0
            self.assertFalse(department._event_time_valid(
                gross_future_ms, "coinbase", required=True))
        finally:
            set_clock_offset(0.0)
            set_clock_status(False, "test reset")


# --------------------------------------------------------------------------
# 4. Polymarket synchronization invariant
# --------------------------------------------------------------------------
UP_ASSET = "UPTOK"
DOWN_ASSET = "DOWNTOK"


def _book_event(asset_id: str) -> dict:
    return {
        "event_type": "book", "asset_id": asset_id,
        "bids": [["0.48", "300"], ["0.49", "100"]],
        "asks": [["0.52", "300"], ["0.51", "100"]],
    }


def _unappliable_price_change(asset_id: str) -> dict:
    """A delta for a token with no base snapshot — unappliable by definition."""
    return {"event_type": "price_change", "price_changes": [
        {"asset_id": asset_id, "side": "BUY", "price": "0.50", "size": "10"}]}


class PolymarketSynchronizationTests(unittest.TestCase):
    """Polymarket books become usable only from authoritative snapshots.

    A live delta may race ahead of the initial dump. It must be ignored without
    causing an immediate reconnect; once a base exists, malformed deltas remain
    fail-closed and force a resync.
    """

    def setUp(self) -> None:
        import json

        from data_department import DataDepartment

        self._json = json
        self.dept = DataDepartment()
        self.dept.set_pm_tokens(UP_ASSET, DOWN_ASSET)
        self.dept._reset_pm_book_base()

    def test_chainlink_subscription_requests_snapshot_and_updates(self) -> None:
        subscription = self._json.loads(
            self.dept._chainlink_live_subscription())
        stream = subscription["subscriptions"][0]
        self.assertEqual(stream["topic"], "crypto_prices_chainlink")
        self.assertEqual(stream["type"], "*")

    def _feed(self, events: list) -> None:
        self.dept._parse_pm(self._json.dumps(events))

    def _state(self) -> tuple[bool, bool]:
        return (bool(self.dept._pm_resync_required),
                bool(self.dept.data.pm_book_synchronized))

    def test_both_snapshots_synchronize_the_stream(self) -> None:
        self._feed([_book_event(UP_ASSET), _book_event(DOWN_ASSET)])
        self.assertEqual(self._state(), (False, True))

    def test_one_snapshot_is_not_enough(self) -> None:
        self._feed([_book_event(UP_ASSET)])
        self.assertEqual(self._state(), (False, False))

    def test_delta_before_snapshot_is_ignored_then_snapshots_synchronize(self) -> None:
        self._feed([
            _unappliable_price_change(UP_ASSET),
            _book_event(UP_ASSET),
            _book_event(DOWN_ASSET),
        ])
        self.assertEqual(self._state(), (False, True))
        self.assertEqual(self.dept.data.pm_up_book.best_bid, 0.49)

    def test_desync_after_snapshots_in_same_frame_clears_sync(self) -> None:
        self._feed([
            _book_event(UP_ASSET),
            _book_event(DOWN_ASSET),
            {"event_type": "price_change", "price_changes": "not-a-list"},
        ])
        self.assertEqual(self._state(), (True, False))

    def test_reconnect_reset_restores_a_clean_base(self) -> None:
        self._feed([
            _book_event(UP_ASSET),
            _book_event(DOWN_ASSET),
            {"event_type": "price_change", "price_changes": "not-a-list"},
        ])
        self.assertTrue(self.dept._pm_resync_required)

        self.dept._reset_pm_book_base()          # what the reconnect performs
        self.assertEqual(self._state(), (False, False))

        self._feed([_book_event(UP_ASSET), _book_event(DOWN_ASSET)])
        self.assertEqual(self._state(), (False, True))


if __name__ == "__main__":
    unittest.main()
