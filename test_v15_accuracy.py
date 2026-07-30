"""Regression coverage for the V15 synchronized-accuracy upgrade."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import conftest  # noqa: F401 - isolate runtime state before project imports
del conftest

from config import get_config, now_et
from data_department import DataDepartment, MarketData
from database import Database
from dataset_builder import DatasetBuilder
from decision_snapshot import (
    QUALITY_VERSION,
    SNAPSHOT_VERSION,
    SampleQuality,
    assess_sample_quality,
    capture_decision_books,
    decision_timestamp_iso,
    sample_quality_valid,
)
from execution_model_v2 import build_execution_features
from live_accuracy_guard import (
    AccuracyGateResult,
    LiveAccuracyGuard,
)
from probability_model import FEATURE_NAMES, ModelPrediction, horizon_bucket
from quant_department import QuantDepartment
from scheduler import Scheduler
from state_manager import Market
from walkforward_v2 import _production_policy_rows


def _quality(score: float | None = None) -> dict:
    metrics = {
        "feature_coverage": 1.0,
        "chainlink_age_seconds": 0.05,
        "feed_latency_ms": 10.0,
        "spot_flow_coverage_5": 1.0,
        "spot_active_venues_5": 5.0,
        "pm_up_book_age_seconds": 0.05,
        "pm_down_book_age_seconds": 0.05,
        "pm_books_synchronized": True,
        "feature_count": len(FEATURE_NAMES),
        "limits": {
            "max_chainlink_age_seconds": 5.0,
            "max_book_age_seconds": 3.0,
            "max_feed_latency_ms": 1000.0,
            "min_feature_coverage": 0.80,
            "min_spot_flow_coverage": 0.35,
            "min_spot_active_venues": 3,
        },
    }
    canonical = sum((
        1.0, 1.0, 1.0,
        1.0 - 0.05 / 5.0,
        1.0 - 10.0 / 1000.0,
        1.0 - 0.05 / 3.0,
        1.0 - 0.05 / 3.0,
    )) / 7.0
    return {
        "version": QUALITY_VERSION,
        "valid": True,
        "score": canonical if score is None else score,
        "reasons": [],
        "metrics": metrics,
    }


def _quality_contract() -> dict:
    return {
        "official_settlements_only": True,
        "synchronized_decision_books": True,
        "point_in_time_snapshot_required": True,
        "production_first_strong_read_replay": True,
        "limits": dict(_quality()["metrics"]["limits"]),
    }


def _snapshot(captured: float, up_ask: float = 0.40,
              down_ask: float = 0.62) -> dict:
    return {
        "version": SNAPSHOT_VERSION,
        "captured_ts_epoch": captured,
        "synchronized": True,
        "sides": {
            "UP": {
                "best_bid": up_ask - 0.01,
                "best_ask": up_ask,
                "bid_depth_usd": 20.0,
                "ask_depth_usd": 40.0,
                "bid_levels": [[up_ask - 0.01, 50.0]],
                "ask_levels": [[up_ask, 100.0]],
                "book_age_seconds": 0.05,
            },
            "DOWN": {
                "best_bid": down_ask - 0.01,
                "best_ask": down_ask,
                "bid_depth_usd": 20.0,
                "ask_depth_usd": 40.0,
                "bid_levels": [[down_ask - 0.01, 50.0]],
                "ask_levels": [[down_ask, 100.0]],
                "book_age_seconds": 0.05,
            },
        },
    }


def _features() -> dict:
    values = {name: 0.01 for name in FEATURE_NAMES}
    values.update({
        "spot_flow_coverage_5": 1.0,
        "spot_flow_concentration_30": 0.2,
        "spot_active_venues_5": 5.0,
        "spot_trade_flow_5": 0.1,
        "spot_trade_flow_30": 0.1,
        "spot_flow_breadth_5": 0.2,
        "spot_flow_breadth_30": 0.2,
    })
    return values


class DecisionQualityTests(unittest.TestCase):
    def test_quality_requires_synchronized_oracle_and_books(self) -> None:
        data = MarketData()
        self.assertTrue(data.add_chainlink_price(68_000.0))
        self.assertTrue(data.set_pm_book(
            "UP", [["0.39", "100"]], [["0.40", "100"]]))
        self.assertTrue(data.set_pm_book(
            "DOWN", [["0.59", "100"]], [["0.60", "100"]]))
        books = capture_decision_books(data)
        rejected = assess_sample_quality(
            data, _features(), books, get_config(), latency_ms=10.0)
        self.assertFalse(rejected.valid)
        self.assertIn("not synchronized", " ".join(rejected.reasons))

        data.pm_book_synchronized = True
        books = capture_decision_books(data)
        accepted = assess_sample_quality(
            data, _features(), books, get_config(), latency_ms=10.0)
        self.assertTrue(accepted.valid, accepted.reasons)
        self.assertGreater(accepted.score, 0.8)

    def test_logged_quality_score_cannot_be_tampered(self) -> None:
        captured = time.time()
        books = _snapshot(captured)
        quality = _quality()
        self.assertTrue(sample_quality_valid(
            quality, features=_features(), books=books))
        quality["score"] = max(0.0, float(quality["score"]) - 0.10)
        self.assertFalse(sample_quality_valid(
            quality, features=_features(), books=books))

    def test_decision_timestamp_uses_snapshot_capture_time(self) -> None:
        captured = time.time() - 30.0
        recorded = decision_timestamp_iso(_snapshot(captured))
        self.assertIsNotNone(recorded)
        self.assertAlmostEqual(
            datetime.fromisoformat(recorded).timestamp(), captured, places=6)

    def test_polymarket_invalid_increment_clears_sync(self) -> None:
        department = DataDepartment()
        department.set_pm_tokens("UP_TOKEN", "DOWN_TOKEN")
        up = json.dumps({
            "event_type": "book", "asset_id": "UP_TOKEN",
            "bids": [{"price": "0.39", "size": "100"}],
            "asks": [{"price": "0.40", "size": "100"}],
        })
        down = json.dumps({
            "event_type": "book", "asset_id": "DOWN_TOKEN",
            "bids": [{"price": "0.59", "size": "100"}],
            "asks": [{"price": "0.60", "size": "100"}],
        })
        self.assertTrue(department._parse_pm(up))
        self.assertTrue(department._parse_pm(down))
        self.assertTrue(department.data.pm_book_synchronized)

        invalid = json.dumps({
            "event_type": "price_change",
            "price_changes": [{
                "asset_id": "UP_TOKEN", "side": "BUY", "price": "0.39",
            }],
        })
        self.assertFalse(department._parse_pm(invalid))
        self.assertFalse(department.data.pm_book_synchronized)
        self.assertTrue(department._pm_resync_required)


class DatasetSnapshotTests(unittest.TestCase):
    def test_training_uses_exact_decision_ladder_and_quarantines_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "dataset.db"))
            try:
                captured = time.time()
                recorded = datetime.fromtimestamp(
                    captured + 0.1, tz=timezone.utc).isoformat()
                db.record_market(
                    "M", event_id="E", cycle=1, price_to_beat=68_000.0,
                    expiry_et=recorded, phase="SETTLED",
                    official_outcome="UP", settle_source="OFFICIAL",
                    fees_enabled=0, taker_fee_rate=0.0)
                db.record_prediction_sample(
                    ts_et=recorded, market_id="M", cycle=1,
                    seconds_remaining=60.0, p_up=0.7, p_raw=0.7,
                    confidence=0.8, expected_value=0.2, prediction="UP",
                    features_json={
                        "market_p_up": 0.5,
                        "model_features": _features(),
                        "sample_quality": _quality(),
                        "decision_books": _snapshot(captured, up_ask=0.40),
                    })
                db.record_prediction_sample(
                    ts_et=recorded, market_id="M", cycle=1,
                    seconds_remaining=59.0, p_up=0.7, p_raw=0.7,
                    confidence=0.8, expected_value=0.2, prediction="UP",
                    features_json={
                        "market_p_up": 0.5,
                        "model_features": _features(),
                    })
                rows = DatasetBuilder(db.path).load_rows(
                    official_only=True, require_quality=True)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["up_ask"], 0.40)
                self.assertEqual(rows[0]["up_ask_levels"], [[0.40, 100.0]])
            finally:
                db.close()


class DecisionLoggingTests(unittest.TestCase):
    def test_scheduler_logs_capture_time_not_later_write_time(self) -> None:
        captured = time.time() - 10.0
        pred = SimpleNamespace(
            decision_books=_snapshot(captured),
            market=SimpleNamespace(market_id="M", cycle=1),
            features=SimpleNamespace(seconds_remaining=60.1),
            p_up=0.70, p_raw=0.68, confidence=0.80,
            expected_value=0.10, prediction="UP",
        )
        owner = SimpleNamespace(
            db=Mock(), shadow=Mock(),
            _feature_dict=lambda _pred: {"decision_books": pred.decision_books},
        )
        Scheduler._record_prediction_sample(owner, pred)
        written = owner.db.record_prediction_sample.call_args.kwargs
        self.assertEqual(written["seconds_remaining"], 60.1)
        self.assertAlmostEqual(
            datetime.fromisoformat(written["ts_et"]).timestamp(),
            captured, places=6)
        owner.shadow.record.assert_called_once_with(pred)

    def test_execution_features_reuse_captured_countdown(self) -> None:
        data = MarketData()
        self.assertTrue(data.set_pm_book(
            "UP", [["0.39", "100"]], [["0.40", "100"]]))
        self.assertTrue(data.set_pm_book(
            "DOWN", [["0.59", "100"]], [["0.60", "100"]]))
        pred = SimpleNamespace(
            features=SimpleNamespace(
                seconds_remaining=60.1, volatility=0.001),
            market=SimpleNamespace(seconds_remaining=lambda: 59.9),
        )
        features = build_execution_features(
            data, pred, "UP", 10.0, 0.41, 25.0)
        self.assertEqual(features["seconds_remaining"], 60.1)


def _replay_features(distance_frac: float = 0.01) -> dict:
    """Feature vector consistent with `_quality()`'s recorded metrics.

    Replay now re-derives coverage from the vector instead of trusting the
    recorded number, so a stub row must carry a real vector the way a
    dataset_builder row does.
    """
    features = {name: 0.1 for name in FEATURE_NAMES}
    features["spot_flow_coverage_5"] = 1.0
    features["spot_active_venues_5"] = 5.0
    features["distance_frac"] = distance_frac
    return features


class PolicyReplayTests(unittest.TestCase):
    @staticmethod
    def _row(seconds: float, p: float, lower: float,
             upper: float, sample_id: int) -> dict:
        return {
            "market_id": "M",
            "expiry_et": "2026-07-26T12:00:00+00:00",
            "sample_id": sample_id,
            "seconds_remaining": seconds,
            "candidate_p": p,
            "lower_up": lower,
            "upper_up": upper,
            "up_ask": 0.40,
            "down_ask": 0.62,
            "fees_enabled": False,
            "taker_fee_rate": 0.0,
            "features": _replay_features(),
            "sample_quality": _quality(),
        }

    def test_replay_waits_for_first_later_strong_read(self) -> None:
        runtime = SimpleNamespace(
            cycle=SimpleNamespace(
                planned_entry_secs=120.0, trade_window_open=180.0,
                trade_window_close=15.0),
            quant=SimpleNamespace(
                min_edge=0.03, edge_open=0.06,
                min_confidence=0.55, min_displacement_frac=0.0001),
        )
        rows = [
            self._row(120.0, 0.55, 0.51, 0.59, 1),
            self._row(90.0, 0.90, 0.85, 0.95, 2),
            self._row(60.0, 0.92, 0.88, 0.96, 3),
        ]
        with patch("walkforward_v2.get_config", return_value=runtime):
            selected = _production_policy_rows(rows)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["sample_id"], 2)


class RuntimeAccuracyGuardTests(unittest.TestCase):
    @staticmethod
    def _cfg() -> SimpleNamespace:
        return SimpleNamespace(learning=SimpleNamespace(
            runtime_guard_enabled=True,
            runtime_guard_min_markets=2,
            runtime_guard_window_markets=3,
            runtime_guard_max_brier_regression=0.005,
            runtime_guard_max_ece=0.20,
            runtime_guard_min_quality_rate=0.80,
            runtime_guard_drift_enabled=False,
            runtime_guard_cache_seconds=60.0,
        ))

    @staticmethod
    def _record_run(db: Database, run_id: str, good: bool,
                    feature_value: float | None = None) -> None:
        for index, outcome in enumerate(("UP", "DOWN", "UP")):
            market_id = f"{run_id}-{index}"
            expiry = f"2026-07-26T12:0{index}:00+00:00"
            db.record_market(
                market_id, event_id=f"E-{index}", cycle=index,
                price_to_beat=68_000.0, expiry_et=expiry, phase="SETTLED",
                official_outcome=outcome, settle_source="OFFICIAL")
            market_p = 0.80 if outcome == "UP" else 0.20
            candidate = (
                (0.85 if outcome == "UP" else 0.15) if good
                else (0.15 if outcome == "UP" else 0.85))
            outcome_features = _features()
            if feature_value is not None:
                outcome_features["distance_frac"] = feature_value
            db.record_shadow_prediction(
                market_id=market_id, seconds_remaining=45.0,
                horizon="60_30", model_version="v15",
                model_run_id=run_id, market_p_up=market_p,
                p_up=candidate, lower_up=max(0.01, candidate - 0.05),
                upper_up=min(0.99, candidate + 0.05), side="UP",
                actionable=0, feature_coverage=1.0,
                features_json={
                    "sample_quality": _quality(),
                    "outcome": outcome_features,
                    "decision_books": _snapshot(time.time()),
                })

    def test_guard_allows_calibrated_run_and_blocks_degraded_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "guard.db"))
            try:
                self._record_run(db, "good", True)
                self._record_run(db, "bad", False)
                guard = LiveAccuracyGuard(db.path, cfg=self._cfg())
                good = guard.check("good", force=True)
                bad = guard.check("bad", force=True)
                self.assertTrue(good.allowed, good.reason)
                self.assertFalse(bad.allowed)
                self.assertIn("Brier", bad.reason)
            finally:
                db.close()

    def test_guard_blocks_large_live_feature_shift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "model.json"
            artifact.write_text(json.dumps({
                "metadata": {
                    "model_run_id": "shift",
                    "feature_reference": {
                        "distance_frac": {
                            "bin_edges": [0.0],
                            "bin_proportions": [0.5, 0.5],
                        },
                    },
                },
            }), encoding="utf-8")
            db = Database(str(root / "guard.db"))
            try:
                self._record_run(
                    db, "shift", True, feature_value=10.0)
                cfg = self._cfg()
                cfg.learning.runtime_guard_drift_enabled = True
                cfg.learning.runtime_guard_max_psi = 0.25
                cfg.learning.runtime_guard_max_missing = 0.20
                cfg.learning.model_artifact = artifact
                result = LiveAccuracyGuard(
                    db.path, cfg=cfg).check("shift", force=True)
                self.assertFalse(result.allowed)
                self.assertIn("PSI", result.reason)
            finally:
                db.close()

    def test_negative_feature_bin_edges_are_valid_drift_reference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "model.json"
            artifact.write_text(json.dumps({
                "metadata": {
                    "model_run_id": "negative",
                    "feature_reference": {
                        "distance_frac": {
                            "bin_edges": [-0.10, 0.0],
                            "bin_proportions": [0.25, 0.50, 0.25],
                        },
                    },
                },
            }), encoding="utf-8")
            cfg = self._cfg()
            cfg.learning.model_artifact = artifact
            cfg.learning.runtime_guard_max_psi = 1.0
            guard = LiveAccuracyGuard(
                root / "unused.db", cfg=cfg)
            drift = guard._feature_drift("negative", [
                {"distance_frac": -0.20},
                {"distance_frac": -0.05},
                {"distance_frac": -0.04},
                {"distance_frac": 0.20},
            ])
            self.assertTrue(drift["available"])
            self.assertTrue(
                drift["max_psi"] < float("inf"), drift)


class QuantCircuitBreakerTests(unittest.TestCase):
    def test_validated_model_abstains_when_runtime_gate_is_open(self) -> None:
        data = MarketData()
        data.add_chainlink_price(68_000.0)
        quant = QuantDepartment(data)
        quant.cfg = replace(
            quant.cfg, learning=replace(
                quant.cfg.learning, model_mode="VALIDATED"))

        class ModelStub:
            live_approved = True
            model_run_id = "run"
            model_version = "v15"
            metadata = {
                "promotion_id": "promotion",
                "quality_contract": _quality_contract(),
            }
            error = ""

            @staticmethod
            def is_stale(_days):
                return False

            @staticmethod
            def predict(*_args, **_kwargs):
                return ModelPrediction(
                    True, 0.80, 0.70, 0.90, "120_60", 1.0)

        class GuardStub:
            @staticmethod
            def check(_run_id, **_kwargs):
                return AccuracyGateResult(
                    False, "rolling Brier degraded", {"candidate_brier": 0.4})

        quant._v2_model = ModelStub()
        quant._accuracy_guard = GuardStub()
        market = Market(
            "M", "E", 68_000.0, now_et() + timedelta(seconds=90),
            now_et() + timedelta(seconds=95), 1)
        with (
            patch("quant_department.build_live_features",
                  return_value=_features()),
            patch("quant_department.capture_decision_books",
                  return_value=_snapshot(time.time())),
            patch("quant_department.assess_sample_quality",
                  return_value=SampleQuality(True, 1.0, (), {})),
        ):
            prediction = quant.predict(market)
        self.assertFalse(prediction.using_validated_model)
        self.assertFalse(prediction.model_live_approved)
        self.assertIn("rolling Brier degraded", prediction.abstain_reason)
        self.assertFalse(prediction.accuracy_gate["allowed"])

    def test_validated_model_rejects_missing_quality_contract(self) -> None:
        data = MarketData()
        data.add_chainlink_price(68_000.0)
        quant = QuantDepartment(data)
        quant.cfg = replace(
            quant.cfg, learning=replace(
                quant.cfg.learning, model_mode="VALIDATED"))

        class ModelStub:
            live_approved = True
            model_run_id = "run"
            model_version = "v15"
            metadata = {"promotion_id": "promotion"}
            error = ""

            @staticmethod
            def is_stale(_days):
                return False

            @staticmethod
            def predict(*_args, **_kwargs):
                return ModelPrediction(
                    True, 0.80, 0.70, 0.90, "120_60", 1.0)

        class GuardStub:
            @staticmethod
            def check(*_args, **_kwargs):
                raise AssertionError("invalid contract must fail before DB gate")

        quant._v2_model = ModelStub()
        quant._accuracy_guard = GuardStub()
        market = Market(
            "M", "E", 68_000.0, now_et() + timedelta(seconds=90),
            now_et() + timedelta(seconds=95), 1)
        with (
            patch("quant_department.build_live_features",
                  return_value=_features()),
            patch("quant_department.capture_decision_books",
                  return_value=_snapshot(time.time())),
            patch("quant_department.assess_sample_quality",
                  return_value=SampleQuality(True, 1.0, (), {})),
        ):
            prediction = quant.predict(market)
        self.assertFalse(prediction.using_validated_model)
        self.assertFalse(prediction.model_live_approved)
        self.assertIn("quality contract", prediction.abstain_reason)

    def test_candidate_horizon_uses_feature_snapshot_countdown(self) -> None:
        data = MarketData()
        data.add_chainlink_price(68_000.0)
        quant = QuantDepartment(data)
        base_market = Market(
            "BASE", "E", 68_000.0, now_et() + timedelta(seconds=90),
            now_et() + timedelta(seconds=95), 1)
        captured_features = replace(
            quant.build_features(base_market), seconds_remaining=60.1)

        class ModelStub:
            live_approved = False
            model_run_id = "run"
            model_version = "v15"
            metadata = {}
            error = ""

            def __init__(self):
                self.seen_seconds = None

            def predict(self, _features, _market_p, seconds_remaining,
                        **_kwargs):
                self.seen_seconds = float(seconds_remaining)
                return ModelPrediction(
                    True, 0.70, 0.60, 0.80,
                    horizon_bucket(seconds_remaining), 1.0)

        model = ModelStub()
        quant._v2_model = model
        market = SimpleNamespace(
            market_id="BOUNDARY", event_id="E", cycle=1,
            price_to_beat=68_000.0, fees_enabled=False,
            taker_fee_rate=0.0, seconds_remaining=lambda: 59.9,
        )
        with (
            patch.object(quant, "build_features",
                         return_value=captured_features),
            patch("quant_department.build_live_features",
                  return_value=_features()),
            patch("quant_department.capture_decision_books",
                  return_value=_snapshot(time.time())),
            patch("quant_department.assess_sample_quality",
                  return_value=SampleQuality(True, 1.0, (), {})),
        ):
            prediction = quant.predict(market)
        self.assertEqual(model.seen_seconds, 60.1)
        self.assertEqual(prediction.candidate_model.horizon, "120_60")


if __name__ == "__main__":
    unittest.main()
