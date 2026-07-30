"""Regression coverage for cross-file synchronization and crash hardening."""
from __future__ import annotations

import asyncio
import builtins
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import conftest  # noqa: F401 - isolates direct unittest execution before project imports
del conftest  # import side effects above are the test-runtime bootstrap
from clob_auth import configure_l2_auth
from config import BotMode, get_config
from connection_check import Endpoint, probe
from data_department import MarketData
from database import Database
from dataset_builder import DatasetBuilder, _event_flow, _flow
from execution_department import ExecutionDepartment
from execution_model import CostParams, ExecutionCostModel
from event_recorder import EventRecorder
from maker_sim import _maker_fill
from model_monitor import ModelMonitor
import historical_dataset
import portfolio_check
import trade_report
from risk_department import RiskDecision
from safety import WalletAuthBlocked
from trade_guard import TradeGuard
from walkforward import WFConfig, _make_folds
from walkforward_v2 import (ValidationConfig, _execution_rows, _feature_reference,
                            bootstrap_mean_interval, purged_folds)


class PointInTimeTests(unittest.TestCase):
    def test_historical_loader_rejects_nonfinite_or_boolean_features(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "history.db"))
            try:
                for market_id, signal_value in (("GOOD", 0.2), ("BAD", True)):
                    db.record_market(
                        market_id, phase="SETTLED", official_outcome="UP",
                        settle_source="OFFICIAL", expiry_et="2026-01-01T00:00:00+00:00")
                    features = {
                        key: signal_value for key in historical_dataset.SIGNAL_KEYS
                    }
                    features.update({"bridge_p": 0.6, "market_p_up": 0.55})
                    db.record_prediction(
                        market_id=market_id, features_json=features)
                with patch.object(historical_dataset, "get_db", return_value=db):
                    records = historical_dataset.load_records(require_features=True)
                self.assertEqual([record.market_id for record in records], ["GOOD"])
            finally:
                db.close()

    def test_book_join_never_uses_a_later_snapshot(self) -> None:
        books = {("M", "UP"): [
            {"seconds_remaining": 50, "marker": "past"},
            {"seconds_remaining": 40, "marker": "future"},
        ]}
        row = DatasetBuilder._nearest_book(books, "M", "UP", 44)
        self.assertEqual(row["marker"], "past")

        timestamped = {("M", "UP"): [
            {"ts_et": "2026-01-01T12:00:00+00:00", "seconds_remaining": 50,
             "marker": "before"},
            {"ts_et": "2026-01-01T12:00:09+00:00", "seconds_remaining": 60,
             "marker": "after"},
        ]}
        row = DatasetBuilder._nearest_book(
            timestamped, "M", "UP", 44, "2026-01-01T12:00:08+00:00")
        self.assertEqual(row["marker"], "before")
        self.assertIsNone(DatasetBuilder._nearest_book(
            {("M", "UP"): timestamped[("M", "UP")][1:]},
            "M", "UP", 44, "2026-01-01T12:00:08+00:00"))

    def test_trade_labels_are_point_in_time(self) -> None:
        trades = {"M": [
            {"ts_et": "2026-01-01T12:00:00+00:00", "status": "REJECTED",
             "size_usd": 10, "entry_price": 0.5},
            {"ts_et": "2026-01-01T12:00:09+00:00", "status": "OPEN",
             "size_usd": 10, "entry_price": 0.5},
        ]}
        row = DatasetBuilder._trade_at_or_before(
            trades, "M", "2026-01-01T12:00:08+00:00")
        self.assertIsNotNone(row)
        self.assertFalse(row["filled"])

    def test_execution_join_uses_latest_shadow_before_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "join.db"
            con = sqlite3.connect(path)
            con.executescript("""
                CREATE TABLE trades (
                    market_id TEXT, ts_et TEXT, status TEXT
                );
                CREATE TABLE shadow_predictions (
                    market_id TEXT, ts_et TEXT, features_json TEXT
                );
            """)
            con.execute("INSERT INTO trades VALUES (?,?,?)", (
                "M", "2026-01-01T12:00:08+00:00", "OPEN"))
            for stamp, marker in (
                    ("2026-01-01T12:00:00+00:00", "before"),
                    ("2026-01-01T12:00:09+00:00", "after")):
                con.execute("INSERT INTO shadow_predictions VALUES (?,?,?)", (
                    "M", stamp, json.dumps({"execution": {"marker": marker}})))
            con.commit()
            con.close()
            rows = _execution_rows(path)
        self.assertEqual(rows[0]["features"]["marker"], "before")

    def test_feature_windows_drop_future_and_malformed_events(self) -> None:
        now = 100.0
        tape = [
            (101.0, 1.0, 100.0, "buy"),
            (99.0, 1.0, 2.0, "sell"),
            ("bad", 1.0, 5.0, "buy"),
        ]
        self.assertEqual(_flow(tape, 5, now), -1.0)
        self.assertEqual(_event_flow(
            [(101.0, 5.0), (99.0, -2.0), ("bad", 3.0)], 5, now), -1.0)


class MonitoringTests(unittest.TestCase):
    def _monitor_config(self, artifact: Path):
        cfg = get_config()
        return replace(cfg, learning=replace(
            cfg.learning, model_artifact=artifact))

    def test_identical_discrete_and_constant_features_have_zero_psi(self) -> None:
        for values in ([1.0, 1.0, 2.0, 3.0] * 20, [4.0] * 80):
            training = [{"features": {"spot_active_venues_5": value}}
                        for value in values]
            reference = _feature_reference(training)
            with tempfile.TemporaryDirectory() as directory:
                artifact = Path(directory) / "model.json"
                artifact.write_text(json.dumps({"metadata": {
                    "feature_reference": reference}}), encoding="utf-8")
                monitor = ModelMonitor(":memory:")
                monitor.cfg = self._monitor_config(artifact)
                live = [{"features_json": json.dumps({"outcome": {
                    "spot_active_venues_5": value}})} for value in values]
                drift = monitor._feature_drift(live)
                self.assertTrue(drift["available"])
                self.assertAlmostEqual(drift["max_psi"], 0.0, places=12)

    def test_report_isolates_current_model_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "model.json"
            artifact.write_text(json.dumps({"metadata": {
                "model_version": "candidate-v1", "model_run_id": "current-run",
                "created_utc": "2026-01-01T00:00:00+00:00",
                "feature_reference": {}}}), encoding="utf-8")
            db = Database(str(root / "monitor.db"))
            for market, run_id in (("OLD", "old-run"), ("NEW", "current-run")):
                db.record_market(
                    market, expiry_et="2026-01-02T00:00:00+00:00",
                    phase="SETTLED", official_outcome="UP",
                    settle_source="OFFICIAL", fees_enabled=0,
                    taker_fee_rate=0.0)
                db.record_shadow_prediction(
                    market_id=market, seconds_remaining=45.0,
                    horizon="60_30", model_version="candidate-v1",
                    model_run_id=run_id, market_p_up=0.5, p_up=0.6,
                    lower_up=0.55, upper_up=0.65, side="UP",
                    conservative_p=0.55, executable_price=0.5,
                    conservative_edge=0.05, fill_probability=0.9,
                    actionable=1, feature_coverage=1.0, reason="ok",
                    features_json={"outcome": {}, "execution": {}})
            db.close()
            monitor = ModelMonitor(root / "monitor.db")
            monitor.cfg = self._monitor_config(artifact)
            report = monitor.report()
        self.assertEqual(report["model_run_id"], "current-run")
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["markets"], 1)

    def test_missing_monitor_database_fails_closed_without_creating_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.db"
            report = ModelMonitor(missing).report()
            self.assertIn("database missing", report["error"])
            self.assertFalse(missing.exists())

    def test_shadow_guard_rejects_mismatched_training_runs(self) -> None:
        guard = TradeGuard(MarketData(), subscribe=False)
        guard.execution_model = SimpleNamespace(
            validated=True, model_run_id="execution-run")
        prediction = SimpleNamespace(candidate_model_run_id="probability-run")
        decision = RiskDecision(
            True, "UP", 10.0, 0.5, "test", p_win=0.7,
            fee_rate=0.0, net_edge=0.2)
        result = guard.evaluate(prediction, decision, shadow=True)
        self.assertFalse(result.allowed)
        self.assertEqual(result.stage, "MODEL")
        self.assertIn("one validated run", result.reason)


class OperationalBoundaryTests(unittest.TestCase):
    def test_database_recovers_after_a_failed_statement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "rollback.db"))
            try:
                db.execute("INSERT INTO markets (market_id) VALUES (?)", ("M",))
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute("INSERT INTO markets (market_id) VALUES (?)", ("M",))
                db.execute("INSERT INTO markets (market_id) VALUES (?)", ("M2",))
                self.assertEqual(db.query(
                    "SELECT COUNT(*) c FROM markets")[0]["c"], 2)
            finally:
                db.close()

    def test_market_identity_freezes_after_analysis_or_trade(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "identity.db"))
            try:
                db.record_market("M", phase="DISCOVERED", price_to_beat=100.0)
                db.record_market("M", price_to_beat=101.0)
                self.assertEqual(db.get_market("M")["price_to_beat"], 101.0)
                db.update_market("M", phase="ANALYZED")
                db.record_market("M", price_to_beat=999.0, up_token_id="tampered")
                row = db.get_market("M")
                self.assertEqual(row["price_to_beat"], 101.0)
                self.assertIsNone(row["up_token_id"])
                with self.assertRaises(ValueError):
                    db.record_market("", phase="DISCOVERED")
            finally:
                db.close()

    def test_offline_execution_inputs_and_fold_sizes_fail_closed(self) -> None:
        model = ExecutionCostModel(CostParams())
        for value in (float("nan"), float("inf"), "bad", None):
            result = model.simulate_buy(value, 10.0)
            self.assertFalse(result.filled)
            self.assertTrue(result.rejected)
        self.assertTrue(model.simulate_buy(0.5, float("nan")).rejected)
        with self.assertRaises(ValueError):
            _make_folds(list(range(20)), WFConfig(
                min_train=5, calib_size=5, test_size=0, notional_usd=10.0))

    def test_v2_walkforward_rejects_zero_step_and_invalid_bootstrap(self) -> None:
        rows = [{"market_id": f"M{index}", "expiry_et": str(index)}
                for index in range(20)]
        with self.assertRaisesRegex(ValueError, "test_markets"):
            list(purged_folds(rows, ValidationConfig(
                min_markets=1, min_train_markets=5, test_markets=0)))
        with self.assertRaisesRegex(ValueError, "bootstrap rounds"):
            bootstrap_mean_interval({"M": 0.1}, rounds=0)

    def test_guard_normalizes_numeric_vwap_before_reusing_it(self) -> None:
        data = MarketData()
        data.set_pm_book(
            "UP", [{"price": 0.49, "size": 100}],
            [{"price": 0.51, "size": 100}])
        data.executable_buy_vwap = lambda *_args, **_kwargs: ("0.51", "2.0", True)
        guard = TradeGuard(data, subscribe=False)
        decision = RiskDecision(
            True, "UP", 2.0, 0.51, "test", p_win=0.8,
            fee_rate=0.0, net_edge=0.29)
        result = guard._liquidity_check(decision)
        self.assertTrue(result.allowed)
        self.assertEqual(result.decision.price, 0.51)

    def test_database_json_columns_are_strict_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "strict.db"))
            try:
                db.record_prediction(
                    market_id="M", features_json={"nan": float("nan")})
                stored = db.query(
                    "SELECT features_json FROM predictions")[0]["features_json"]
                self.assertEqual(json.loads(stored), {"nan": None})
                self.assertNotIn("NaN", stored)
                with self.assertRaises(json.JSONDecodeError):
                    db.record_prediction(market_id="BROKEN", features_json="{")
                self.assertEqual(db.query(
                    "SELECT COUNT(*) c FROM predictions")[0]["c"], 1)
            finally:
                db.close()

    def test_dataset_json_export_is_strict_and_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "dataset.jsonl"
            target.write_text("previous\n", encoding="utf-8")
            with patch("dataset_builder.json.dumps", side_effect=TypeError("boom")):
                with self.assertRaises(TypeError):
                    DatasetBuilder.export(
                        [{"market_id": "M", "features": {}}], target)
            self.assertEqual(target.read_text(encoding="utf-8"), "previous\n")
            self.assertFalse(list(target.parent.glob(".*.tmp")))

            DatasetBuilder.export([{
                "market_id": "M", "bad": float("inf"), "features": {}}], target)
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertIsNone(payload["bad"])

    def test_order_intent_creation_is_atomic_across_connections(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "orders.db"
            first, second = Database(str(path)), Database(str(path))
            barrier = threading.Barrier(2)

            def create(db, key):
                barrier.wait()
                return db.create_order_intent(
                    key, market_id="M", token_id="T", side="UP",
                    order_type="FOK", requested_price=0.5,
                    requested_notional=10.0, requested_shares=20.0,
                    attempts=0, status="SUBMITTING")

            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(create, first, "A"),
                               pool.submit(create, second, "B")]
                    successes = failures = 0
                    for future in futures:
                        try:
                            future.result(timeout=10)
                            successes += 1
                        except RuntimeError:
                            failures += 1
                self.assertEqual((successes, failures), (1, 1))
                self.assertEqual(first.query(
                    "SELECT COUNT(*) c FROM order_intents")[0]["c"], 1)
                with self.assertRaises(ValueError):
                    first.record_trade(**{"status) VALUES ('OPEN'); --": "x"})
            finally:
                first.close()
                second.close()

    def test_legacy_event_manifest_schema_migrates_drop_delta(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.db"
            conn = sqlite3.connect(path)
            conn.execute("""
                CREATE TABLE event_batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_et TEXT NOT NULL,
                    path TEXT NOT NULL, format TEXT NOT NULL,
                    event_count INTEGER NOT NULL, first_ts REAL, last_ts REAL,
                    sources_json TEXT, markets_json TEXT,
                    dropped_count INTEGER DEFAULT 0)
            """)
            conn.commit()
            conn.close()
            db = Database(str(path))
            try:
                columns = {row["name"] for row in db.query(
                    "PRAGMA table_info(event_batches)")}
                self.assertIn("dropped_delta", columns)
                self.assertIn("recorder_run_id", columns)
            finally:
                db.close()

    def test_event_recorder_falls_back_atomically_when_parquet_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = object.__new__(EventRecorder)
            recorder.learning = SimpleNamespace(event_dir=Path(directory))
            recorder._batch_sequence = 0
            recorder.format = "parquet"
            recorder.dropped = 0
            real_import = builtins.__import__

            def import_with_broken_arrow(name, *args, **kwargs):
                if name == "pyarrow":
                    raise RuntimeError("simulated writer failure")
                return real_import(name, *args, **kwargs)

            rows = [{"received_ts": 1_700_000_000.0, "source": "test",
                     "market_id": "M", "payload_json": "{}"}]
            with patch("builtins.__import__", side_effect=import_with_broken_arrow):
                summary = recorder._write_batch(rows)
            target = Path(summary["path"])
            self.assertEqual(summary["format"], "jsonl")
            self.assertTrue(target.exists())
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), rows[0])
            self.assertFalse(list(target.parent.glob(".*.tmp")))

    def test_malformed_endpoint_is_reported_without_probe_crash(self) -> None:
        result = asyncio.run(probe(Endpoint(
            "bad", "REST", "https://example.com:notaport/path")))
        self.assertEqual(result.source, "BOT")
        self.assertIn("URL", result.stages)

        cfg = get_config()
        invalid = replace(cfg, feeds=replace(
            cfg.feeds,
            polymarket_clob_rest="https://example.com:notaport/path"))
        self.assertTrue(any("polymarket_clob_rest" in error
                            for error in invalid.validation_errors()))

        insecure_live = replace(
            cfg, mode=BotMode.LIVE_TRADING,
            feeds=replace(cfg.feeds, polymarket_clob_rest="http://example.com"))
        self.assertTrue(any(
            "polymarket_clob_rest" in error and "https" in error
            for error in insecure_live.validation_errors()))

    def test_credentials_and_public_portfolio_url_fail_closed(self) -> None:
        cfg = get_config()
        partial_l2 = replace(
            cfg, pm_api_key="key", pm_api_secret="", pm_api_passphrase="pass")
        self.assertTrue(any("supplied together" in error
                            for error in partial_l2.validation_errors()))
        malformed_wallet = replace(
            cfg, pm_private_key="not-a-key", pm_funder="0x123")
        errors = malformed_wallet.validation_errors()
        self.assertTrue(any("PRIVATE_KEY" in error for error in errors))
        self.assertTrue(any("FUNDER_ADDRESS" in error for error in errors))

        with patch.object(portfolio_check, "DATA_API", "file:///tmp/private"):
            with self.assertRaises(ValueError):
                portfolio_check._get_positions("0xabc")

    def test_walkforward_missing_database_returns_json_not_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = subprocess.run(
                [sys.executable, "walkforward_v2.py", "--db", str(root / "missing.db"),
                 "--artifact", str(root / "model.json"),
                 "--execution-artifact", str(root / "execution.json")],
                cwd=Path(__file__).resolve().parent,
                text=True, capture_output=True, timeout=20,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            self.assertEqual(result.returncode, 2)
            payload = json.loads(result.stdout)
            self.assertFalse(payload["validated"])
            self.assertIn("database does not exist", payload["error"])
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse((root / "missing.db").exists())

    def test_wallet_auth_is_explicit_but_preissued_l2_needs_no_signature(self) -> None:
        client = SimpleNamespace(
            create_or_derive_api_key=lambda: self.fail("must not derive"),
            set_api_creds=lambda creds: setattr(client, "creds", creds))
        cfg = SimpleNamespace(
            pm_api_key="key", pm_api_secret="secret",
            pm_api_passphrase="passphrase")
        sdk = ModuleType("py_clob_client_v2")
        clob_types = ModuleType("py_clob_client_v2.clob_types")
        clob_types.ApiCreds = lambda **kw: SimpleNamespace(**kw)
        with patch.dict(sys.modules, {"py_clob_client_v2": sdk,
                                      "py_clob_client_v2.clob_types": clob_types}), \
                patch.dict(os.environ, {
                    "QPX_ALLOW_LIVE": "0", "QPX_ALLOW_WALLET_AUTH": "0"}):
            configure_l2_auth(client, cfg, "test")
            blocked_client = SimpleNamespace(
                create_or_derive_api_key=lambda: {}, set_api_creds=lambda _creds: None)
            empty = SimpleNamespace(
                pm_api_key="", pm_api_secret="", pm_api_passphrase="")
            with self.assertRaises(WalletAuthBlocked):
                configure_l2_auth(blocked_client, empty, "test")

    def test_sdk_post_uses_deferred_response_when_supported(self) -> None:
        calls = []

        class Client:
            def post_order(self, signed, order_type, post_only=False,
                           defer_exec=False):
                calls.append((signed, order_type, post_only, defer_exec))
                return {"success": True, "status": "matched", "tradeIDs": ["T"]}

        executor = ExecutionDepartment(MarketData())
        executor._clob = Client()
        response = executor._post_order_deferred("signed", "FOK")
        self.assertTrue(response["success"])
        self.assertEqual(calls, [("signed", "FOK", False, True)])

    def test_large_order_response_stays_valid_recovery_json(self) -> None:
        encoded = ExecutionDepartment._response_json({
            "success": True, "status": "matched", "orderID": "0xabc",
            "sizeMatched": "12.5", "bad": float("nan"),
            "diagnostic": "x" * 20_000,
        })
        self.assertLessEqual(len(encoded), 8000)
        restored = json.loads(encoded)
        self.assertTrue(restored["_truncated"])
        self.assertEqual(restored["orderID"], "0xabc")
        self.assertEqual(restored["sizeMatched"], "12.5")
        self.assertNotIn("NaN", encoded)

    def test_maker_fill_requires_a_later_tick(self) -> None:
        filled, _ = _maker_fill([0.7, 0.6, 0.5, 0.6, 0.7], 0.0)
        self.assertFalse(filled)
        filled, _ = _maker_fill([0.7, 0.6, 0.5, 0.4, 0.7], 0.0)
        self.assertTrue(filled)

    def test_status_missing_database_returns_actionable_exit_code(self) -> None:
        import status
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.db"
            with patch.object(status, "DB_PATH", missing):
                self.assertEqual(status.main(), 2)

    def test_trade_report_missing_database_is_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.db"
            with patch.object(sys, "argv", ["trade_report.py", str(missing)]):
                self.assertEqual(trade_report.main(), 2)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
