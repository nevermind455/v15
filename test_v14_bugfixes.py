"""Regression coverage for the V14 audit findings."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import conftest  # noqa: F401 - isolate runtime state before project imports
del conftest

import database as database_module
from analytics_department import AnalyticsDepartment
from config import get_config
from database import Database
from dataset_builder import DatasetBuilder
from market_discovery_department import MarketDiscoveryDepartment
from settlement_department import SettlementChecker
from walkforward_v2 import ValidationConfig, _trade_return


class SettlementRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_stale_market_snapshot_cannot_erase_recovered_fill(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "race.db"))
            previous = database_module._DB
            database_module._DB = db
            try:
                expiry = datetime.now(timezone.utc).isoformat()
                db.record_market(
                    "M", event_id="btc-updown-5m-1", cycle=1,
                    price_to_beat=100.0, expiry_et=expiry,
                    phase="AWAITING_SETTLEMENT", prediction="UP",
                    final_price=101.0)
                db.create_order_intent(
                    "intent", market_id="M", token_id="UP", side="UP",
                    order_type="FOK", requested_price=0.4,
                    requested_notional=40.0, requested_shares=100.0,
                    attempts=1, status="PENDING")
                stale = db.get_market("M")

                # A second process finishes reconciliation after the checker
                # captured its candidate row.
                db.update_market(
                    "M", phase="TRADED", side="UP", entry_price=0.4,
                    size_usd=40.0, shares=100.0, fees_usd=0.0)
                db.update_order_intent("intent", status="FILLED")

                checker = SettlementChecker.__new__(SettlementChecker)
                checker.cfg = get_config()
                checker.db = db
                checker.data = None
                checker.portfolio = None
                checker.registry = None
                checker.dashboard = None
                checker.bus = SimpleNamespace(publish=AsyncMock())
                checker._outcome_provider = lambda _m: ("UP", 101.0, "TEST")
                checker.settled_count = 0
                # `__new__` skips __init__, so state the real constructor sets
                # up must be mirrored here or _settle's notice bookkeeping dies.
                checker._deferred_notice_at = {}

                await checker._settle(stale)
                self.assertEqual(db.get_market("M")["phase"], "TRADED")
                self.assertEqual(
                    db.query("SELECT COUNT(*) c FROM settlements")[0]["c"], 0)

                await checker._settle(db.get_market("M"))
                settled = db.get_market("M")
                self.assertEqual(settled["phase"], "SETTLED")
                self.assertEqual(settled["result"], "WIN")
                self.assertEqual(settled["pnl"], 60.0)
            finally:
                database_module._DB = previous
                db.close()


class PriceProvenanceTests(unittest.TestCase):
    def test_only_verified_oracle_close_can_seed_next_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "prices.db"))
            previous = database_module._DB
            database_module._DB = db
            try:
                start = datetime(2026, 7, 26, 12, 0, tzinfo=timezone.utc)
                slug = f"btc-updown-5m-{int(start.timestamp()) - 300}"
                db.record_market(
                    "P", event_id=slug, phase="AWAITING_SETTLEMENT",
                    expiry_et=start.isoformat(), final_price=12_345.67)
                lookup = MarketDiscoveryDepartment._previous_btc_5m_close_from_db
                self.assertIsNone(lookup(start))

                db.update_market(
                    "P", phase="SETTLED", settle_source="OFFICIAL",
                    final_price_source="LOCAL_EXPIRY_FALLBACK")
                self.assertIsNone(lookup(start))

                db.update_market(
                    "P", final_price_source="POLYMARKET_CRYPTO_CLOSE")
                self.assertEqual(lookup(start), 12_345.67)
            finally:
                database_module._DB = previous
                db.close()


class WalkForwardLiquidityTests(unittest.TestCase):
    @staticmethod
    def _row() -> dict:
        return {
            "seconds_remaining": 60.0,
            "candidate_p": 0.60,
            "lower_up": 0.56,
            "upper_up": 0.64,
            "up_ask": 0.40,
            "up_bid": 0.39,
            "up_depth_usd": 25.0,
            "features": {"distance_frac": 0.01},
            "fees_enabled": False,
            "outcome_up": 1,
        }

    @staticmethod
    def _return(row: dict):
        runtime = SimpleNamespace(
            cycle=SimpleNamespace(
                trade_window_close=45.0, trade_window_open=290.0),
            risk=SimpleNamespace(
                time_normal_close=30.0, max_slippage=0.05,
                ptb_gap_late_frac=0.0, time_late_guard=60.0,
                ptb_gap_min_frac=0.0, min_execution_edge=0.02),
            learning=SimpleNamespace(conservative_edge=0.025),
        )
        with patch("walkforward_v2.get_config", return_value=runtime):
            return _trade_return(row, ValidationConfig(notional_usd=25.0))

    def test_missing_ladder_fails_closed(self) -> None:
        row = self._row()
        row["up_depth_usd"] = None
        self.assertIsNone(self._return(row))

    def test_ladder_vwap_replaces_best_ask_fill_assumption(self) -> None:
        row = self._row()
        row["up_ask_levels"] = [[0.40, 25.0], [0.41, 15.0 / 0.41]]
        value = self._return(row)
        expected = ((10.0 / 0.40) + (15.0 / 0.41) - 25.0) / 25.0
        self.assertAlmostEqual(value, expected, places=9)

    def test_depth_above_safe_limit_cannot_fill_fok(self) -> None:
        row = self._row()
        row["up_ask_levels"] = [[0.40, 2.5], [0.60, 40.0]]
        self.assertIsNone(self._return(row))


class AnalyticsCohortTests(unittest.TestCase):
    def test_abstentions_are_not_losses(self) -> None:
        rows = [{"result": "WIN"}] + [{"result": "N/A"} for _ in range(9)]
        self.assertEqual(AnalyticsDepartment._winrate(rows), 1.0)

    def test_non_trades_do_not_dilute_expected_value(self) -> None:
        analytics = AnalyticsDepartment.__new__(AnalyticsDepartment)
        analytics._joined = lambda: [
            {"result": "WIN", "pnl": 5.0, "official_outcome": "UP", "pred": {}},
            *[
                {"result": "N/A", "pnl": 0.0,
                 "official_outcome": "DOWN", "pred": {}}
                for _ in range(9)
            ],
            {"result": "PUSH", "pnl": 0.0,
             "official_outcome": "SPLIT", "pred": {}},
        ]
        self.assertEqual(analytics.report().expected_value, 2.5)


class ScaleInAggregationTests(unittest.TestCase):
    def test_fill_price_is_total_notional_over_total_shares(self) -> None:
        trades = {"M": [
            {
                "ts_et": "2026-07-26T11:59:58+00:00", "status": "OPEN",
                "entry_price": 0.20, "size_usd": 10.0, "shares": 50.0,
            },
            {
                "ts_et": "2026-07-26T11:59:59+00:00", "status": "OPEN",
                "entry_price": 0.80, "size_usd": 10.0, "shares": 12.5,
            },
        ]}
        item = DatasetBuilder._trade_at_or_before(
            trades, "M", "2026-07-26T12:00:00+00:00")
        self.assertAlmostEqual(item["entry_price"], 0.32, places=9)
        self.assertEqual(item["size_usd"], 20.0)
        self.assertEqual(item["shares"], 62.5)


if __name__ == "__main__":
    unittest.main()
