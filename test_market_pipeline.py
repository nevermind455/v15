"""Regression tests for concurrent current/next market preparation."""
from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import conftest  # noqa: F401 - isolate runtime state before project imports
del conftest

from config import get_config
from data_department import MarketData
from database import Database
from execution_department import _strict_neg_risk
from market_discovery_department import MarketDiscoveryDepartment
from market_pipeline import (
    NextMarketPreparer,
    StandbyPreparation,
    active_pipeline_readiness,
    parse_standby_book,
)
from scheduler import Scheduler


def _book_payload(market: str, token: str, wall: float) -> dict:
    return {
        "market": market,
        "asset_id": token,
        "timestamp": str(int(wall * 1000)),
        "hash": "book-hash",
        "bids": [
            {"price": "0.40", "size": "25"},
            {"price": "0.48", "size": "10"},
        ],
        "asks": [
            {"price": "0.60", "size": "20"},
            {"price": "0.52", "size": "12"},
        ],
        "min_order_size": "1",
        "tick_size": "0.01",
        "neg_risk": False,
    }


class StandbyBookTests(unittest.TestCase):
    def test_strict_parser_sorts_and_preserves_identity(self) -> None:
        wall = 1_700_000_000.0
        book = parse_standby_book(
            _book_payload("M2", "UP2", wall),
            side="UP", token_id="UP2", market_id="M2",
            captured_wall=wall, captured_monotonic=100.0)
        self.assertEqual(book.best_bid, 0.48)
        self.assertEqual(book.best_ask, 0.52)
        self.assertEqual(book.token_id, "UP2")
        self.assertEqual(book.market_id, "M2")

    def test_parser_rejects_cross_market_snapshot(self) -> None:
        wall = 1_700_000_000.0
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            parse_standby_book(
                _book_payload("WRONG", "UP2", wall),
                side="UP", token_id="UP2", market_id="M2",
                captured_wall=wall, captured_monotonic=100.0)

    def test_pair_readiness_fails_when_one_receipt_is_stale(self) -> None:
        data = MarketData()
        discovery = MarketDiscoveryDepartment(data)

        async def build():
            current = await discovery.discover()
            return await discovery.prepare_next(current)

        prepared = asyncio.run(build())
        self.assertIsNotNone(prepared)
        wall = 1_700_000_000.0
        up = parse_standby_book(
            _book_payload(prepared.market_id, prepared.up_token_id, wall),
            side="UP", token_id=prepared.up_token_id,
            market_id=prepared.market_id, captured_wall=wall,
            captured_monotonic=100.0)
        down = parse_standby_book(
            _book_payload(prepared.market_id, prepared.down_token_id, wall),
            side="DOWN", token_id=prepared.down_token_id,
            market_id=prepared.market_id, captured_wall=wall,
            captured_monotonic=90.0)
        standby = StandbyPreparation(
            market=prepared, discovered_monotonic=80.0,
            up_book=up, down_book=down, metadata_prewarmed=True)
        ready, reason = standby.readiness(
            5.0, now_monotonic=101.0, now_wall=wall + 1.0,
            require_metadata=True)
        self.assertFalse(ready)
        self.assertIn("DOWN standby receipt is stale", reason)

    def test_readiness_reads_book_age_against_corroborated_clock(self) -> None:
        """A slow host clock must not read a fresh server book as stale.

        The CLOB stamps its book with true server time. Measuring that against
        an uncorrected local clock made every standby fail `exchange snapshot
        is stale`, which cost the prepared handoff and skipped every entry.
        """
        from config import get_clock_offset, set_clock_offset

        data = MarketData()
        discovery = MarketDiscoveryDepartment(data)

        async def build():
            current = await discovery.discover()
            return await discovery.prepare_next(current)

        prepared = asyncio.run(build())
        self.assertIsNotNone(prepared)

        skew = 5.0  # host clock running 5s behind the exchange
        self.addCleanup(set_clock_offset, get_clock_offset())
        set_clock_offset(skew)

        server_now = time.time() + skew
        monotonic = time.monotonic()
        books = {}
        for side, token in (("UP", prepared.up_token_id),
                            ("DOWN", prepared.down_token_id)):
            books[side] = parse_standby_book(
                _book_payload(prepared.market_id, token, server_now),
                side=side, token_id=token, market_id=prepared.market_id,
                captured_wall=server_now, captured_monotonic=monotonic)
        standby = StandbyPreparation(
            market=prepared, discovered_monotonic=monotonic,
            up_book=books["UP"], down_book=books["DOWN"],
            metadata_prewarmed=True)

        ready, reason = standby.readiness(10.0, require_metadata=True)
        self.assertTrue(ready, reason)

        # Pre-fix behaviour: the same fresh book read against the uncorrected
        # host clock looks future-dated and is rejected.
        ready, reason = standby.readiness(
            10.0, now_wall=time.time(), require_metadata=True)
        self.assertFalse(ready)
        self.assertIn("exchange snapshot is stale", reason)

    def test_negative_risk_metadata_never_uses_string_truthiness(self) -> None:
        self.assertFalse(_strict_neg_risk("false"))
        self.assertTrue(_strict_neg_risk("true"))
        with self.assertRaisesRegex(ValueError, "negative-risk"):
            _strict_neg_risk("unknown")


class PreparedDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_does_not_activate_or_advance_cycle(self) -> None:
        data = MarketData()
        discovery = MarketDiscoveryDepartment(data)
        current = await discovery.discover()
        self.assertEqual(current.cycle, 1)

        prepared = await discovery.prepare_next(current)
        self.assertIsNotNone(prepared)
        self.assertEqual(discovery._cycle, 1)
        self.assertEqual(prepared.start_et, current.expiration_et)
        self.assertFalse(hasattr(prepared, "price_to_beat"))

        activated = await discovery.activate_prepared(prepared)
        self.assertIsNotNone(activated)
        self.assertEqual(activated.market_id, prepared.market_id)
        self.assertEqual(activated.cycle, 2)
        self.assertEqual(discovery._cycle, 2)

    async def test_next_selector_rejects_noncontiguous_window(self) -> None:
        discovery = MarketDiscoveryDepartment(MarketData())
        current = await discovery.discover()
        gap = timedelta(seconds=3)
        start = current.expiration_et + gap
        end = start + timedelta(seconds=get_config().cycle.market_seconds)
        payload = {
            "slug": "btc-updown-5m-9999999999",
            "conditionId": "NEXT-WITH-GAP",
            "eventStartTime": start.isoformat(),
            "endDate": end.isoformat(),
        }
        self.assertIsNone(discovery._select_next_btc_5m([payload], current))

    async def test_background_lane_never_mutates_active_books(self) -> None:
        data = MarketData()
        discovery = MarketDiscoveryDepartment(data)
        current = await discovery.discover()
        before = (
            id(data.pm_up_book), tuple(data.pm_up_book.bids),
            tuple(data.pm_up_book.asks), id(data.pm_down_book),
            tuple(data.pm_down_book.bids), tuple(data.pm_down_book.asks),
        )

        class ExecutionStub:
            async def prewarm_tokens(self, _up: str, _down: str) -> bool:
                return True

        preparer = NextMarketPreparer(discovery, ExecutionStub())
        running = True
        task = asyncio.create_task(
            preparer.run(current, lambda: running))
        for _ in range(20):
            if preparer.latest is not None and preparer.latest.refresh_count:
                break
            await asyncio.sleep(0.02)
        running = False
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        self.assertIsNotNone(preparer.latest)
        self.assertGreaterEqual(preparer.latest.refresh_count, 1)
        after = (
            id(data.pm_up_book), tuple(data.pm_up_book.bids),
            tuple(data.pm_up_book.asks), id(data.pm_down_book),
            tuple(data.pm_down_book.bids), tuple(data.pm_down_book.asks),
        )
        self.assertEqual(after, before)


class PipelineGateTests(unittest.TestCase):
    def test_cold_market_and_startup_warmup_fail_closed(self) -> None:
        ready, reason = active_pipeline_readiness(
            prepared_handoff=True, require_prepared=True,
            started_monotonic=100.0, startup_warmup_seconds=90.0,
            now_monotonic=120.0)
        self.assertFalse(ready)
        self.assertIn("warmup", reason)

        ready, reason = active_pipeline_readiness(
            prepared_handoff=False, require_prepared=True,
            started_monotonic=100.0, startup_warmup_seconds=90.0,
            now_monotonic=200.0)
        self.assertFalse(ready)
        self.assertIn("prepared handoff", reason)

        ready, _ = active_pipeline_readiness(
            prepared_handoff=True, require_prepared=True,
            started_monotonic=100.0, startup_warmup_seconds=90.0,
            now_monotonic=200.0)
        self.assertTrue(ready)

    def test_invalid_disable_require_combination_is_rejected(self) -> None:
        cfg = get_config()
        unsafe = replace(
            cfg,
            cycle=replace(
                cfg.cycle, next_market_prep_enabled=False,
                require_prepared_market=True))
        self.assertTrue(any(
            "next_market_prep_enabled" in item
            for item in unsafe.validation_errors()))

    def test_scheduler_rejects_unsynchronized_active_sample(self) -> None:
        scheduler = Scheduler.__new__(Scheduler)
        cfg = get_config()
        scheduler.cfg = replace(
            cfg,
            cycle=replace(
                cfg.cycle, require_prepared_market=True,
                require_synchronized_sample=True,
                startup_warmup_seconds=0.0))
        scheduler._active_market_prepared = True
        scheduler._started_monotonic = time.monotonic() - 10.0
        prediction = SimpleNamespace(
            sample_quality={}, model_features={}, decision_books={})
        ready, reason = scheduler._entry_readiness(prediction)
        self.assertFalse(ready)
        self.assertIn("not synchronized", reason)


class PipelineAuditTests(unittest.TestCase):
    def test_preparation_events_are_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "pipeline.db"))
            try:
                row_id = db.record_market_preparation(
                    current_market_id="M1", next_market_id="M2",
                    status="READY", reason="fresh isolated books",
                    ready_et="2026-07-26T12:00:00+00:00",
                    refresh_count=3, up_book_age_seconds=0.2,
                    down_book_age_seconds=0.3)
                row = db.query(
                    "SELECT * FROM market_preparations WHERE id=?",
                    (row_id,))[0]
                self.assertEqual(row["current_market_id"], "M1")
                self.assertEqual(row["next_market_id"], "M2")
                self.assertEqual(row["status"], "READY")
                self.assertEqual(row["refresh_count"], 3)
            finally:
                db.close()


class SchedulerHandoffTests(unittest.IsolatedAsyncioTestCase):
    async def test_expiry_freeze_then_activation_is_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "handoff.db"))
            try:
                discovery = MarketDiscoveryDepartment(MarketData())
                current = await discovery.discover()
                prepared = await discovery.prepare_next(current)
                self.assertIsNotNone(prepared)
                standby = StandbyPreparation(
                    market=prepared, discovered_monotonic=0.0,
                    up_book=NextMarketPreparer._synthetic_book(
                        prepared, "UP", prepared.up_token_id),
                    down_book=NextMarketPreparer._synthetic_book(
                        prepared, "DOWN", prepared.down_token_id),
                    metadata_prewarmed=True, refresh_count=2,
                    ready_et="2026-07-26T12:00:00+00:00")

                scheduler = Scheduler.__new__(Scheduler)
                scheduler.cfg = get_config()
                scheduler.db = db
                scheduler.discovery = discovery
                scheduler.preparer = SimpleNamespace(
                    latest=standby, last_error="", reset=lambda: None)
                scheduler._standby_task = None
                scheduler._handoff_preparation = None

                handoff = await scheduler._finish_standby(current)
                self.assertIsNotNone(handoff)
                scheduler._handoff_preparation = handoff
                active, ready, reason = await scheduler._acquire_market()

                self.assertTrue(ready, reason)
                self.assertEqual(active.market_id, prepared.market_id)
                statuses = [
                    row["status"] for row in db.query(
                        "SELECT status FROM market_preparations ORDER BY id")]
                self.assertEqual(statuses, ["READY", "ACTIVATED"])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
