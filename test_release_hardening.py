"""Adversarial regressions for the release-level crash and capital-safety fixes."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

import conftest  # noqa: F401 - isolates direct unittest execution before project imports
del conftest  # import side effects above are the test-runtime bootstrap
import database as database_module
import settlement_department as settlement_module
from config import BotMode, _f, get_config, now_et
from data_department import DataDepartment, MarketData
from database import Database
from dashboard_department import (
    _format_btc_qty,
    candle_chart,
    histogram_chart,
    motion_track,
    pulse_field,
)
from event_bus import EventBus, EventType
from event_recorder import _sanitize
from execution_department import ExecutionDepartment
from market_discovery_department import MarketDiscoveryDepartment
from probability_model import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    ProbabilityModel,
    SCHEMA_VERSION,
)
from monitoring_department import MonitoringDepartment
from portfolio_check import _position_rows, _to_float
from risk_department import RiskDecision
from settlement_department import SettlementChecker
from state_manager import FeedHealth, FeedStatus, Market


def _market_row(db: Database, market_id: str, phase: str = "TRADED") -> None:
    expiry = now_et() + timedelta(minutes=5)
    db.record_market(
        market_id,
        event_id="btc-updown-5m-test",
        cycle=1,
        price_to_beat=68_000.0,
        up_token_id="UP-TOKEN",
        down_token_id="DOWN-TOKEN",
        expiry_et=expiry.isoformat(),
        phase=phase,
        side="UP",
        entry_price=0.5,
        size_usd=5.0,
        shares=10.0,
        fees_usd=0.0,
        prediction="UP",
    )


class InputBoundaryTests(unittest.TestCase):
    def test_quant_dashboard_uses_only_actual_official_settlements(self) -> None:
        import dashboard_department as dashboard_module

        rows = [
            {"result": "N/A", "pnl": 0.0},
            {"result": "WIN", "pnl": 2.5},
            {"result": "LOSS", "pnl": -1.0},
            {"result": "PUSH", "pnl": -0.1},
        ]
        fake_db = SimpleNamespace(settled_trades=lambda official_only=False: rows)
        dashboard = dashboard_module.DashboardDepartment.__new__(
            dashboard_module.DashboardDepartment
        )
        dashboard.cfg = SimpleNamespace(risk=SimpleNamespace(starting_bankroll=1000.0))

        with patch("database.get_db", return_value=fake_db):
            self.assertEqual(dashboard._settled_pnls(), [2.5, -1.0, -0.1])
            self.assertEqual(dashboard._equity_curve(), [1002.5, 1001.5, 1001.4])
            self.assertEqual(dashboard._last_results(), ["WIN", "LOSS", "PUSH"])

    def test_public_tape_does_not_round_nonzero_btc_quantity_to_zero(self) -> None:
        self.assertEqual(_format_btc_qty(0.0021), "0.002")
        self.assertEqual(_format_btc_qty(0.00002), "0.00002")
        self.assertEqual(_format_btc_qty(0.0), "0")

    def test_dashboard_charts_ignore_nonfinite_inputs_and_keep_shape(self) -> None:
        candles = candle_chart(
            [68_000, math.nan, 68_010, math.inf, 67_990, 68_020], candles=6, height=4
        )
        histogram = histogram_chart(
            [-2.0, math.nan, -0.5, 0.0, math.inf, 1.0, 3.0], bins=7, height=3
        )
        self.assertEqual(len(candles), 4)
        self.assertEqual(len(histogram), 3)
        self.assertNotIn("nan", "\n".join(candles + histogram).lower())
        self.assertNotIn("inf", "\n".join(candles + histogram).lower())

        track_zero = motion_track(9, phase=0)
        track_one = motion_track(9, phase=1)
        field_zero = pulse_field(
            [68_000, math.nan, 68_010, 67_995, math.inf, 68_030],
            width=32,
            height=4,
            phase=0,
        )
        field_one = pulse_field(
            [68_000, math.nan, 68_010, 67_995, math.inf, 68_030],
            width=32,
            height=4,
            phase=1,
        )
        extreme_field = pulse_field(
            [1e308, -1e308, 1e308, -1e308], width=20, height=3, phase=2
        )
        self.assertNotEqual(track_zero, track_one)
        self.assertNotEqual(field_zero, field_one)
        self.assertEqual(len(field_zero), 4)
        self.assertEqual(len(extreme_field), 3)
        self.assertNotIn("nan", "\n".join(field_zero).lower())
        self.assertNotIn("inf", "\n".join(field_zero).lower())

        import dashboard_department as dashboard_module

        if dashboard_module._HAS_RICH:
            from rich.text import Text

            self.assertEqual(Text.from_markup(track_zero).cell_len, 9)
            self.assertTrue(
                all(Text.from_markup(line).cell_len == 32 for line in field_zero)
            )
            connected = pulse_field(
                [68_000, 68_000, 68_150, 67_950, 68_100],
                width=44,
                height=6,
                phase=-1,
            )
            connected_plain = "\n".join(
                Text.from_markup(line).plain for line in connected
            )
            self.assertTrue(
                all(Text.from_markup(line).cell_len == 44 for line in connected)
            )
            self.assertIn("│", connected_plain)
            self.assertIn("●", connected_plain)
            self.assertIn("┤", connected_plain)

    def test_quant_dashboard_renders_all_responsive_breakpoints(self) -> None:
        import io

        import dashboard_department as dashboard_module

        if not dashboard_module._HAS_RICH:
            self.skipTest("Rich is not installed")
        from rich.console import Console
        from portfolio_department import get_portfolio

        dashboard = dashboard_module.DashboardDepartment(
            MarketData(), get_portfolio(), mode="quant"
        )
        for width, height in ((160, 50), (128, 44), (100, 35), (80, 24)):
            sink = io.StringIO()
            console = Console(
                file=sink,
                force_terminal=True,
                color_system="truecolor",
                width=width,
                height=height,
            )
            dashboard._console = console
            console.print(dashboard.render())
            self.assertTrue(sink.getvalue(), (width, height))

        with patch.dict(os.environ, {"QPX_DASH_ANIMATIONS": "0"}):
            static_dashboard = dashboard_module.DashboardDepartment(
                MarketData(), get_portfolio(), mode="quant"
            )
        self.assertFalse(static_dashboard.animations)
        self.assertEqual(static_dashboard._motion_frame(), -1)

    def test_nonfinite_environment_and_config_fail_closed(self) -> None:
        with patch.dict(os.environ, {"QPX_TEST_FLOAT": "nan"}):
            self.assertEqual(_f("QPX_TEST_FLOAT", 1.25), 1.25)
        cfg = get_config()
        broken = replace(cfg, risk=replace(cfg.risk, max_position_fraction=math.nan))
        self.assertTrue(
            any("max_position_fraction" in item for item in broken.validation_errors())
        )
        self.assertEqual(cfg.validation_errors(), [])

    def test_signature_type_three_is_supported_and_requires_funder(self) -> None:
        cfg = get_config()
        deposit = replace(
            cfg, pm_signature_type=3, pm_private_key="test-key", pm_funder=""
        )
        self.assertFalse(
            any("SIGNATURE_TYPE" in item for item in deposit.validation_errors())
        )
        self.assertEqual(
            deposit.require_live_credentials(), ["POLYMARKET_FUNDER_ADDRESS"]
        )
        invalid = replace(deposit, pm_signature_type=4, pm_funder="0x123")
        self.assertTrue(
            any("SIGNATURE_TYPE" in item for item in invalid.validation_errors())
        )
        eoa = replace(cfg, pm_signature_type=0, pm_private_key="test-key", pm_funder="")
        self.assertEqual(eoa.require_live_credentials(), [])

    def test_market_data_rejects_nan_inf_and_stale_pm_depth(self) -> None:
        data = MarketData()
        self.assertFalse(data.add_trade(math.nan, 1.0, "buy"))
        self.assertFalse(data.add_trade(68_000.0, math.inf, "buy"))
        self.assertFalse(data.add_cb_price(math.inf))
        self.assertFalse(data.add_chainlink_price(math.nan))
        self.assertFalse(data.add_cb_quote(68_001.0, 68_000.0))
        self.assertEqual(len(data.prices), 0)
        self.assertEqual(len(data.chainlink_prices), 0)
        self.assertTrue(data.add_cb_price(68_000.0))
        self.assertEqual(data.current_price(), 68_000.0)
        self.assertFalse(data.is_stale(10.0))
        self.assertEqual(data.price_series(), list(data.cb_prices))

        data.set_pm_book(
            "UP", [{"price": 0.49, "size": 10}], [{"price": 0.51, "size": 10}]
        )
        before = list(data.pm_up_book.asks)
        data.update_pm_level("UP", "SELL", math.nan, 99)
        self.assertEqual(data.pm_up_book.asks, before)
        self.assertTrue(data.pm_book_is_fresh("UP", 10.0))
        data.last_pm_book_ts["UP"] = time.time() - 20.0
        data.last_pm_book_monotonic["UP"] = time.monotonic() - 20.0
        self.assertFalse(data.pm_book_is_fresh("UP", 10.0))

    def test_final_execution_boundary_rejects_nan(self) -> None:
        pred = SimpleNamespace(confidence=0.8, expected_value=0.1)
        decision = RiskDecision(
            True, "UP", math.nan, 0.5, "test", p_win=0.7, fee_rate=0.0, net_edge=0.1
        )
        reason = ExecutionDepartment._invalid_decision_reason(pred, decision)
        self.assertIn("order size", reason or "")
        self.assertEqual(ExecutionDepartment._parse_usdc_amount("nan"), 0.0)
        self.assertEqual(
            ExecutionDepartment._parse_allowance(
                {"allowances": {"a": "nan", "b": "bad"}}
            ),
            0.0,
        )

    def test_clob_client_omits_empty_eoa_funder_but_keeps_deposit_funder(self) -> None:
        created = []

        class FakeClient:
            def __init__(self, host, **kwargs):
                created.append((host, kwargs))

            def create_or_derive_api_key(self):
                return {"api_key": "read-only-test"}

            def set_api_creds(self, _creds):
                return None

        root = ModuleType("py_clob_client_v2")
        client_module = ModuleType("py_clob_client_v2.client")
        client_module.ClobClient = FakeClient
        executor = ExecutionDepartment(MarketData())
        with patch.dict(
            sys.modules,
            {"py_clob_client_v2": root, "py_clob_client_v2.client": client_module},
        ):
            with patch.dict(os.environ, {"QPX_ALLOW_WALLET_AUTH": "1"}):
                executor.cfg = SimpleNamespace(
                    feeds=SimpleNamespace(polymarket_clob_rest="https://example.invalid"),
                    pm_private_key="test-key",
                    pm_signature_type=0,
                    pm_funder="",
                )
                self.assertIsNotNone(executor._ensure_clob())
                self.assertNotIn("funder", created[-1][1])

                executor._clob = None
                executor.cfg = SimpleNamespace(
                    feeds=SimpleNamespace(polymarket_clob_rest="https://example.invalid"),
                    pm_private_key="test-key",
                    pm_signature_type=3,
                    pm_funder="0xdeposit",
                )
                self.assertIsNotNone(executor._ensure_clob())
                self.assertEqual(created[-1][1]["funder"], "0xdeposit")

    def test_generic_fak_kill_is_ambiguous_not_confirmed_no_fill(self) -> None:
        exc = RuntimeError("FAK orders are partially filled or killed")
        self.assertTrue(ExecutionDepartment._is_ambiguous_partial_fill_error(exc))
        self.assertFalse(ExecutionDepartment._is_no_fill_error(exc))
        self.assertIn(
            "invalid order",
            ExecutionDepartment._response_rejection_reason(
                {"success": False, "errorMsg": "invalid order"}
            )
            or "",
        )
        self.assertIsNone(
            ExecutionDepartment._response_rejection_reason(
                {"success": True, "status": "matched"}
            )
        )

    def test_v2_order_hash_is_derived_with_the_correct_exchange(self) -> None:
        calls = []

        class FakeExchangeBuilder:
            def __init__(self, address, chain_id, signer):
                calls.append((address, chain_id, signer))

            def build_order_typed_data(self, signed):
                return {"signed": signed}

            def build_order_hash(self, typed):
                self.typed = typed
                return "0x" + "AB" * 32

        root = ModuleType("py_clob_client_v2")
        config_module = ModuleType("py_clob_client_v2.config")
        config_module.get_contract_config = lambda _chain: SimpleNamespace(
            exchange_v2="0xregular", neg_risk_exchange_v2="0xnegative"
        )
        utils_module = ModuleType("py_clob_client_v2.order_utils")
        utils_module.ExchangeOrderBuilderV2 = FakeExchangeBuilder
        executor = ExecutionDepartment(MarketData())
        signer = object()
        executor._clob = SimpleNamespace(builder=SimpleNamespace(signer=signer))
        with patch.dict(
            sys.modules,
            {
                "py_clob_client_v2": root,
                "py_clob_client_v2.config": config_module,
                "py_clob_client_v2.order_utils": utils_module,
            },
        ):
            ref = executor._derive_v2_order_hash({"salt": 7}, True)

        self.assertEqual(ref, "0x" + "ab" * 32)
        self.assertEqual(calls, [("0xnegative", 137, signer)])

    def test_invalid_v2_order_hash_fails_closed(self) -> None:
        root = ModuleType("py_clob_client_v2")
        config_module = ModuleType("py_clob_client_v2.config")
        config_module.get_contract_config = lambda _chain: SimpleNamespace(
            exchange_v2="0xregular", neg_risk_exchange_v2="0xnegative"
        )
        utils_module = ModuleType("py_clob_client_v2.order_utils")

        class BadBuilder:
            def __init__(self, *_args):
                pass

            def build_order_typed_data(self, signed):
                return signed

            def build_order_hash(self, _typed):
                return "not-an-order-id"

        utils_module.ExchangeOrderBuilderV2 = BadBuilder
        executor = ExecutionDepartment(MarketData())
        executor._clob = SimpleNamespace(builder=SimpleNamespace(signer=object()))
        with patch.dict(
            sys.modules,
            {
                "py_clob_client_v2": root,
                "py_clob_client_v2.config": config_module,
                "py_clob_client_v2.order_utils": utils_module,
            },
        ):
            self.assertIsNone(executor._derive_v2_order_hash({}, False))

    def test_token_ids_are_mapped_by_outcome_not_array_position(self) -> None:
        payload = {
            "clobTokenIds": json.dumps(["DOWN-ID", "UP-ID"]),
            "outcomes": json.dumps(["Down", "Up"]),
        }
        self.assertEqual(
            MarketDiscoveryDepartment._outcome_token_ids(payload), ("UP-ID", "DOWN-ID")
        )
        self.assertEqual(
            MarketDiscoveryDepartment._outcome_token_ids(
                {"clobTokenIds": ["A", "B"], "outcomes": ["Maybe", "Later"]}
            ),
            ("", ""),
        )
        self.assertEqual(
            MarketDiscoveryDepartment._outcome_token_ids(
                {
                    "tokens": [
                        {"outcome": "Up", "token_id": "UP-A"},
                        {"outcome": "Down", "token_id": "DOWN"},
                    ],
                    "clobTokenIds": ["UP-B", "DOWN"],
                    "outcomes": ["Up", "Down"],
                }
            ),
            ("", ""),
        )

    def test_telemetry_redacts_and_normalizes_nonfinite_values(self) -> None:
        cleaned = _sanitize({"api_key": "secret", "x": math.nan, "y": math.inf})
        self.assertEqual(cleaned["api_key"], "<redacted>")
        self.assertIsNone(cleaned["x"])
        self.assertIsNone(cleaned["y"])
        json.dumps(cleaned, allow_nan=False)

    def test_portfolio_probe_rejects_malformed_shapes_and_nonfinite_balance(
        self,
    ) -> None:
        self.assertEqual(_position_rows(None), [])
        self.assertEqual(_position_rows({"positions": 7}), [])
        self.assertEqual(
            _position_rows([None, 3, {"asset": "BTC"}]), [{"asset": "BTC"}]
        )
        self.assertEqual(_to_float("nan"), 0.0)
        self.assertEqual(_to_float("inf"), 0.0)


class MonitoringTelemetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_never_seen_feed_reports_unknown_age(self) -> None:
        data = SimpleNamespace(
            is_stale=lambda _limit: True,
            stale_price_feeds=lambda _limit: [],
            primary_price_age=lambda: None,
            price_feed_ages=lambda: {"coinbase": None},
        )
        state = SimpleNamespace(
            feeds=FeedHealth(),
            set_feed=lambda *_args: None,
            set_health=lambda _healthy: None,
        )
        monitor = object.__new__(MonitoringDepartment)
        monitor.cfg = SimpleNamespace(feeds=SimpleNamespace(stale_feed_seconds=10.0))
        monitor.data_dept = SimpleNamespace(data=data)
        monitor.state = state
        monitor.bus = EventBus()
        monitor._running = True
        monitor._stale_alerted = False
        monitor.error_count = 0
        monitor.alert = lambda *_args: None
        payloads = []

        async def capture(evt):
            payloads.append(evt.payload)
            monitor._running = False

        monitor.bus.subscribe(EventType.ERROR_DETECTED, capture)
        with patch("monitoring_department.asyncio.sleep", new=AsyncMock()):
            await monitor._loop()
        self.assertEqual(len(payloads), 1)
        self.assertIsNone(payloads[0]["age_seconds"])

    async def test_valid_json_wrong_shapes_do_not_restart_feed_handlers(self) -> None:
        department = DataDepartment()
        department._pm_tokens = ("UP", "DOWN")
        frames = [
            "null",
            "7",
            "true",
            "[]",
            '"text"',
            '{"bids":7,"asks":7}',
            '{"event_type":"price_change","price_changes":7}',
            '{"asset_id":"UP","event_type":"book","bids":7,"asks":7}',
        ]
        handlers = [
            department._on_binance_trade,
            department._on_binance_depth,
            department._on_coinbase,
            department._on_okx,
            department._on_bybit,
            department._on_kraken,
            department._on_bitfinex,
            department._on_bitstamp,
            department._on_deribit,
            department._on_binance_futures,
        ]
        for raw in frames:
            department._parse_pm(raw)
            for handler in handlers:
                await handler(raw)
        await department._on_binance_futures('{"data":{"e":"forceOrder","o":7}}')

    async def test_chainlink_rest_fallback_remains_live_after_socket_failure(
        self,
    ) -> None:
        department = DataDepartment()

        class BrokenSocket:
            async def __aenter__(self):
                raise ConnectionError("forced websocket outage")

            async def __aexit__(self, exc_type, exc, tb):
                return False

        async def stop_after_retry(_delay: float) -> None:
            department._running = False

        department._running = True
        with (
            patch("http_client.websocket_connect", return_value=BrokenSocket()),
            patch.object(
                department,
                "_poll_chainlink_candle_once",
                AsyncMock(return_value=68_000.0),
            ),
            patch.object(department.bus, "publish", AsyncMock()),
            patch("data_department.asyncio.sleep", side_effect=stop_after_retry),
        ):
            await department._chainlink_loop()

        self.assertEqual(department.state.feed_status("chainlink"), FeedStatus.LIVE)
        self.assertEqual(department.data.chainlink_prices[-1][1], 68_000.0)


class DatabaseAtomicityTests(unittest.TestCase):
    def test_reset_clears_stale_live_intents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(str(Path(tmp) / "reset.db"))
            previous = database_module._DB
            database_module._DB = db
            try:
                db.create_order_intent(
                    "stale",
                    market_id="M",
                    token_id="UP",
                    side="UP",
                    order_type="FOK",
                    status="UNKNOWN",
                )
                database_module.reset_database(backup=False)
                self.assertEqual(db.query("SELECT * FROM order_intents"), [])
            finally:
                database_module._DB = previous
                db.close()

    def test_settlement_is_one_atomic_idempotent_transaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(str(Path(tmp) / "settlement.db"))
            try:
                _market_row(db, "M", phase="AWAITING_SETTLEMENT")
                db.record_trade(
                    market_id="M",
                    event_id="e",
                    cycle=1,
                    side="UP",
                    mode="LIVE_TRADING",
                    entry_price=0.5,
                    size_usd=5.0,
                    shares=10.0,
                    fees_usd=0.0,
                    confidence=0.8,
                    edge=0.1,
                    status="OPEN",
                    order_ref="ref",
                )
                settlement = {
                    "market_id": "M",
                    "event_id": "e",
                    "cycle": 1,
                    "price_to_beat": 68_000.0,
                    "final_price": 68_100.0,
                    "official_outcome": "UP",
                    "prediction": "UP",
                    "result": "WIN",
                    "pnl": 5.0,
                    "source": "OFFICIAL",
                }
                fields = {
                    "phase": "SETTLED",
                    "final_price": 68_100.0,
                    "official_outcome": "UP",
                    "result": "WIN",
                    "pnl": 5.0,
                    "settle_source": "OFFICIAL",
                    "settled_et": now_et().isoformat(),
                }
                self.assertTrue(db.finalize_market_settlement(settlement, fields))
                self.assertFalse(db.finalize_market_settlement(settlement, fields))
                self.assertEqual(
                    db.query("SELECT COUNT(*) c FROM settlements")[0]["c"], 1
                )
                self.assertEqual(db.get_market("M")["phase"], "SETTLED")
                self.assertEqual(
                    db.query("SELECT status FROM trades WHERE market_id='M'")[0][
                        "status"
                    ],
                    "SETTLED",
                )
                bad = dict(settlement, market_id="MISSING")
                with self.assertRaises(RuntimeError):
                    db.finalize_market_settlement(bad, fields)
                self.assertEqual(
                    db.query("SELECT COUNT(*) c FROM settlements")[0]["c"], 1
                )
            finally:
                db.close()

    def test_startup_repairs_legacy_settled_market_open_fill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "legacy.db")
            db = Database(path)
            _market_row(db, "LEGACY", phase="SETTLED")
            db.record_trade(
                market_id="LEGACY",
                event_id="e",
                cycle=1,
                side="UP",
                mode="LIVE_TRADING",
                entry_price=0.5,
                size_usd=5.0,
                shares=10.0,
                fees_usd=0.0,
                confidence=0.8,
                edge=0.1,
                status="OPEN",
                order_ref="old",
            )
            db.close()
            reopened = Database(path)
            try:
                row = reopened.query(
                    "SELECT status FROM trades WHERE market_id='LEGACY'"
                )[0]
                self.assertEqual(row["status"], "SETTLED")
            finally:
                reopened.close()


class LiveFillRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_corrupt_market_metadata_does_not_abort_recovery_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(str(Path(tmp) / "bad-market.db"))
            try:
                db.record_market(
                    "BAD-MARKET",
                    event_id="e",
                    cycle=1,
                    price_to_beat="not-a-number",
                    up_token_id="UP",
                    down_token_id="DOWN",
                    expiry_et=now_et().isoformat(),
                    phase="DISCOVERED",
                )
                db.create_order_intent(
                    "bad-market-intent",
                    market_id="BAD-MARKET",
                    token_id="UP",
                    side="UP",
                    order_type="FOK",
                    requested_price=0.5,
                    requested_notional=2.0,
                    requested_shares=4.0,
                    attempts=1,
                    status="UNKNOWN",
                    order_ref="0x" + "2" * 64,
                )
                executor = ExecutionDepartment(MarketData())
                executor.cfg = replace(get_config(), mode=BotMode.LIVE_TRADING)
                executor.db = db
                await executor.reconcile_all_orders()
                self.assertEqual(
                    db.unresolved_order_intent("BAD-MARKET")["status"], "UNKNOWN"
                )
            finally:
                db.close()

    async def test_malformed_get_order_payload_stays_blocked_without_crash(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(str(Path(tmp) / "malformed-order.db"))
            try:
                _market_row(db, "BAD-ORDER", phase="DISCOVERED")
                db.create_order_intent(
                    "bad-order",
                    market_id="BAD-ORDER",
                    token_id="UP-TOKEN",
                    side="UP",
                    order_type="FOK",
                    requested_price=0.5,
                    requested_notional=2.0,
                    requested_shares=4.0,
                    attempts=1,
                    status="UNKNOWN",
                    order_ref="0x" + "1" * 64,
                )
                market = Market(
                    market_id="BAD-ORDER",
                    event_id="e",
                    price_to_beat=68_000.0,
                    expiration_et=now_et() + timedelta(minutes=5),
                    settlement_et=now_et() + timedelta(minutes=6),
                    cycle=1,
                    up_token_id="UP-TOKEN",
                    down_token_id="DOWN-TOKEN",
                )
                executor = ExecutionDepartment(MarketData())
                executor.cfg = replace(get_config(), mode=BotMode.LIVE_TRADING)
                executor.db = db
                executor._clob = SimpleNamespace(get_order=lambda _ref: ["bad"])
                await executor.reconcile_market_orders(market, restore_state=False)
                intent = db.unresolved_order_intent("BAD-ORDER")
                self.assertIsNotNone(intent)
                self.assertEqual(intent["status"], "PENDING")
                self.assertIn("malformed", intent["error"])
            finally:
                db.close()

    async def test_sim_market_settles_offline_but_is_quarantined_as_test(self) -> None:
        checker = object.__new__(SettlementChecker)
        checker._outcome_provider = None
        checker.data = MarketData()
        market = {
            "market_id": "SIM-TEST-1",
            "price_to_beat": 68_000.0,
            "final_price": 68_100.0,
        }
        with patch.object(settlement_module, "is_simulate", return_value=True):
            resolved = await checker._official_outcome(market)
        self.assertEqual(resolved, ("UP", 68_100.0, "TEST"))

    async def test_pending_fill_restart_recovers_scale_in_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(str(Path(tmp) / "fill.db"))
            previous = database_module._DB
            database_module._DB = db
            try:
                _market_row(db, "FILL")
                db.record_trade(
                    market_id="FILL",
                    event_id="e",
                    cycle=1,
                    side="UP",
                    mode="LIVE_TRADING",
                    entry_price=0.5,
                    size_usd=5.0,
                    shares=10.0,
                    fees_usd=0.0,
                    confidence=0.8,
                    edge=0.1,
                    status="OPEN",
                    order_ref="base",
                )
                response = {
                    "status": "matched",
                    "success": True,
                    "orderID": "add",
                    "makingAmount": "2",
                    "takingAmount": "4",
                }
                db.create_order_intent(
                    "pending-fill",
                    market_id="FILL",
                    token_id="UP-TOKEN",
                    side="UP",
                    order_type="FAK",
                    requested_price=0.5,
                    requested_notional=2.0,
                    requested_shares=4.0,
                    attempts=1,
                    status="FILLED_PENDING_LEDGER",
                    order_ref="add",
                    response_json=json.dumps(response),
                )

                market = Market(
                    market_id="FILL",
                    event_id="e",
                    price_to_beat=68_000.0,
                    expiration_et=now_et() + timedelta(minutes=5),
                    settlement_et=now_et() + timedelta(minutes=6),
                    cycle=1,
                    up_token_id="UP-TOKEN",
                    down_token_id="DOWN-TOKEN",
                )
                executor = ExecutionDepartment(MarketData())
                executor.cfg = replace(get_config(), mode=BotMode.LIVE_TRADING)
                executor.db = db
                executor._ensure_clob = lambda: (_ for _ in ()).throw(
                    AssertionError("saved fill must recover without CLOB query")
                )
                await executor.reconcile_market_orders(market, restore_state=False)

                intent = db.query(
                    "SELECT status FROM order_intents WHERE intent_key='pending-fill'"
                )[0]
                row = db.get_market("FILL")
                self.assertEqual(intent["status"], "FILLED")
                self.assertAlmostEqual(row["size_usd"], 7.0)
                self.assertAlmostEqual(row["shares"], 14.0)
                self.assertAlmostEqual(row["entry_price"], 0.5)
                self.assertEqual(
                    db.query("SELECT COUNT(*) c FROM trades WHERE market_id='FILL'")[0][
                        "c"
                    ],
                    2,
                )
            finally:
                database_module._DB = previous
                db.close()


class ArtifactBoundaryTests(unittest.TestCase):
    def test_leadlag_probe_import_is_inert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            result = subprocess.run(
                [sys.executable, "-B", "-c", "import leadlag_probe"],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")

    def test_nonfinite_model_artifact_is_rejected(self) -> None:
        width = len(FEATURE_NAMES)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "feature_version": FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "metadata": {"validated": True, "live_approved": True},
            "models": {
                "180_120": {
                    "logistic": {
                        "l2": 4.0,
                        "mean": [0.0] * width,
                        "scale": [1.0] * width,
                        "coef": [math.nan] + [0.0] * (width - 1),
                        "intercept": 0.0,
                        "covariance": [],
                        "fitted": True,
                    },
                    "boost": {
                        "rounds": 0,
                        "learning_rate": 0.05,
                        "min_leaf": 20,
                        "stumps": [],
                    },
                    "rows": 100,
                    "markets": 100,
                    "calibration_logit_error": 0.35,
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            model = ProbabilityModel(path)
            self.assertFalse(model.loaded)
            self.assertIn("non-finite", model.error)


class NetworkResilienceTests(unittest.IsolatedAsyncioTestCase):
    async def test_rest_dns_uses_direct_resolver_only_after_os_failure(self) -> None:
        import http_client

        class Resolver:
            def __init__(self, result=None, error=None):
                self.result = result
                self.error = error
                self.calls = 0
                self.closed = False

            async def resolve(self, *_args):
                self.calls += 1
                if self.error:
                    raise self.error
                return self.result

            async def close(self):
                self.closed = True

        system = Resolver(error=OSError("system DNS unavailable"))
        direct = Resolver(result=[{"host": "203.0.113.8"}])
        module = SimpleNamespace(
            ThreadedResolver=lambda: system,
            AsyncResolver=lambda **_kwargs: direct,
        )
        resolver = http_client._FallbackResolver(module, ["1.1.1.1"])
        result = await resolver.resolve("example.test", 443)
        self.assertEqual(result, [{"host": "203.0.113.8"}])
        self.assertEqual((system.calls, direct.calls), (1, 1))
        await resolver.close()
        self.assertTrue(system.closed and direct.closed)

    async def test_ws_dns_rotates_cached_addresses(self) -> None:
        import socket
        import http_client

        http_client._WS_DNS_CACHE.clear()
        http_client._WS_DNS_CURSOR.clear()
        http_client._WS_DNS_LOGGED.clear()
        fake_loop = SimpleNamespace(getaddrinfo=AsyncMock(return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.10", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.11", 0)),
        ]))
        feeds = SimpleNamespace(
            dns_nameservers="1.1.1.1", dns_force_ipv4=True, dns_cache_ttl=300)
        with (
            patch("http_client.get_config", return_value=SimpleNamespace(feeds=feeds)),
            patch("http_client.asyncio.get_running_loop", return_value=fake_loop),
        ):
            first = await http_client._resolve_ws_host("example.test")
            second = await http_client._resolve_ws_host("example.test")
        self.assertEqual((first, second), ("203.0.113.10", "203.0.113.11"))
        fake_loop.getaddrinfo.assert_awaited_once()


class MonitoringSemanticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_errors_expire_and_fresh_ticker_is_healthy(self) -> None:
        from collections import deque

        data = SimpleNamespace(
            is_stale=lambda _limit: False,
            stale_price_feeds=lambda _limit: [],
            primary_price_age=lambda: 0.1,
            price_feed_ages=lambda: {"coinbase": 0.1},
        )
        health_results = []
        state = SimpleNamespace(
            feeds=FeedHealth(coinbase=FeedStatus.STALE),
            set_feed=lambda *_args: None,
            set_health=health_results.append,
        )
        monitor = object.__new__(MonitoringDepartment)
        monitor.cfg = SimpleNamespace(feeds=SimpleNamespace(stale_feed_seconds=10.0))
        monitor.data_dept = SimpleNamespace(data=data)
        monitor.state = state
        monitor.bus = EventBus()
        monitor._running = True
        monitor._stale_alerted = False
        monitor.error_count = 50
        monitor._error_times = deque([time.monotonic() - 301.0] * 50)
        monitor.api_healthy = False
        monitor.alert = lambda *_args: None

        async def stop_after_poll(_delay):
            monitor._running = False

        with patch("monitoring_department.asyncio.sleep", side_effect=stop_after_poll):
            await monitor._loop()
        self.assertTrue(monitor.api_healthy)
        self.assertEqual(list(monitor._error_times), [])
        self.assertEqual(health_results[-1], True)

    async def test_quiet_coinbase_trade_tape_does_not_stale_fresh_ticker(self) -> None:
        department = DataDepartment()
        now = time.time()
        department.data.global_flow.add_trade(
            "coinbase", 68_000, 0.01, "buy",
            event_ts=now - 4, received_ts=now - 4)
        department.state.set_feed("coinbase", FeedStatus.LIVE)
        department._running = True

        async def stop_after_poll(_delay):
            department._running = False

        with patch("data_department.asyncio.sleep", side_effect=stop_after_poll):
            await department._global_flow_health_loop()
        self.assertEqual(department.state.feed_status("coinbase"), FeedStatus.LIVE)


class EventClockTests(unittest.TestCase):
    def test_recorder_anchors_receipt_to_server_clock(self) -> None:
        from event_recorder import EventRecorder

        class Queue:
            def __init__(self):
                self.rows = []

            def put_nowait(self, row):
                self.rows.append(row)

        recorder = object.__new__(EventRecorder)
        recorder._running = True
        recorder.state = SimpleNamespace(current_market=lambda: None)
        recorder.queue = Queue()
        recorder.dropped = 0
        with (
            patch("event_recorder.time.time", return_value=100.0),
            patch("event_recorder.get_clock_offset", return_value=50.0),
        ):
            recorder.capture("test", "tick", {}, event_ts=149.9)
        row = recorder.queue.rows[0]
        self.assertEqual(row["schema_version"], 3)
        self.assertAlmostEqual(row["received_ts"], 150.0)
        self.assertAlmostEqual(row["latency_ms"], 100.0)


if __name__ == "__main__":
    unittest.main()
