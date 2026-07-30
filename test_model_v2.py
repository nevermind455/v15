"""Focused regression tests for the event/model/shadow upgrade."""
from __future__ import annotations

import asyncio
import json
import math
import random
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import conftest  # noqa: F401 - isolates direct unittest execution before project imports
del conftest  # import side effects above are the test-runtime bootstrap
from config import BotMode, now_et
from data_department import MarketData
from dataset_builder import DatasetBuilder, build_live_features
from event_bus import EventBus
from execution_model_v2 import (EXECUTION_FEATURES, ExecutionLogistic, ExecutionModelV2,
                                execution_vector)
from probability_model import (FEATURE_NAMES, OffsetLogistic, ProbabilityModel,
                               fit_horizon_model, horizon_bucket, logit, sigmoid,
                               vectorize)
from state_manager import Market
from walkforward_v2 import ValidationConfig, purged_folds


def full_features(value: float = 0.0) -> dict:
    return {name: value for name in FEATURE_NAMES}


class ProbabilityModelTests(unittest.TestCase):
    def test_horizon_buckets_and_final_abstention(self):
        self.assertEqual(horizon_bucket(280), "300_180")
        self.assertEqual(horizon_bucket(180), "300_180")
        self.assertEqual(horizon_bucket(179), "180_120")
        self.assertEqual(horizon_bucket(119), "120_60")
        self.assertEqual(horizon_bucket(59), "60_30")
        self.assertEqual(horizon_bucket(29), "30_15")
        self.assertIsNone(horizon_bucket(14.999))

    def test_market_relative_fit_and_json_roundtrip(self):
        rng = random.Random(11)
        rows = []
        for idx in range(500):
            prior = rng.uniform(0.25, 0.75)
            signal = rng.gauss(0, 1)
            features = full_features(0.0)
            features["distance_frac"] = signal
            p = sigmoid(logit(prior) + 0.9 * signal)
            outcome = 1 if rng.random() < p else 0
            rows.append({"features": features, "outcome_up": outcome,
                         "market_p_up": prior, "market_id": f"M{idx}"})
        model = fit_horizon_model(rows, boost_rounds=6, min_leaf=15)
        probe = full_features(0.0)
        probe["distance_frac"] = 1.0
        vector, _ = vectorize(probe)
        p, lower, upper = model.predict(vector, 0.5)
        self.assertGreater(p, 0.5)
        self.assertLess(lower, p)
        self.assertGreater(upper, p)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            ProbabilityModel.save(path, {"60_30": model}, {
                "model_version": "test-v2", "validated": True,
                "live_approved": True, "created_utc": now_et().isoformat()})
            loaded = ProbabilityModel(path)
            result = loaded.predict(probe, 0.5, 45)
            self.assertTrue(result.available)
            self.assertAlmostEqual(result.p_up, p, places=10)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["metadata"]["validated"] = "false"
            path.write_text(json.dumps(payload), encoding="utf-8")
            rejected = ProbabilityModel(path)
            self.assertFalse(rejected.loaded)
            self.assertIn("must be boolean", rejected.error)

    def test_feature_coverage_is_explicit(self):
        _, coverage = vectorize({FEATURE_NAMES[0]: 1.0})
        self.assertAlmostEqual(coverage, 1 / len(FEATURE_NAMES))
        _, boolean_coverage = vectorize({FEATURE_NAMES[0]: True})
        self.assertEqual(boolean_coverage, 0.0)

    def test_model_fit_rejects_nonfinite_data_and_invalid_iterations(self):
        x = np.zeros((10, len(FEATURE_NAMES)), dtype=float)
        y = np.asarray([0.0, 1.0] * 5)
        priors = np.full(10, 0.5)
        with self.assertRaises(ValueError):
            OffsetLogistic().fit(x, y, priors, max_iter=0)
        x[0, 0] = math.nan
        with self.assertRaises(ValueError):
            OffsetLogistic().fit(x, y, priors)

    def test_declined_prediction_reports_observed_coverage(self):
        model = ProbabilityModel(Path(tempfile.gettempdir()) / "missing_model.json")
        result = model.predict(full_features(0.5), 0.5, 45)
        self.assertFalse(result.available)
        self.assertIn("no trained model", result.reason)
        self.assertAlmostEqual(result.feature_coverage, 1.0)

    def test_short_window_return_survives_sparse_ticks(self):
        from dataset_builder import _series_return
        now = time.time()
        series = [(now - gap, 100_000.0 + idx)
                  for idx, gap in enumerate((9.2, 6.9, 4.6, 2.3, 0.0))]
        ret = _series_return(series, 1, now)
        self.assertIsNotNone(ret)
        self.assertAlmostEqual(ret, math.log(100_004.0 / 100_003.0))


class FeatureBuilderTests(unittest.TestCase):
    def test_point_in_time_feature_schema(self):
        data = MarketData()
        now = time.time()
        for idx in range(80):
            ts = now - (79 - idx)
            price = 100_000 * math.exp(0.00002 * idx)
            data.chainlink_prices.append((ts, price))
            data.prices.append((ts, price + 2))
            data.cb_prices.append((ts, price - 2))
            data.trades.append((ts, price, 0.5, "buy" if idx % 2 else "sell"))
        data.last_chainlink_ts = now
        data.last_tick_ts = now
        data.book.bids = [(100_000, 2), (99_999, 3)]
        data.book.asks = [(100_001, 2), (100_002, 3)]
        data.pm_up_book.bids = [(0.51, 100), (0.50, 200)]
        data.pm_up_book.asks = [(0.52, 100), (0.53, 200)]
        data.pm_down_book.bids = [(0.47, 100), (0.46, 200)]
        data.pm_down_book.asks = [(0.48, 100), (0.49, 200)]
        data.last_pm_book_ts = {"UP": now, "DOWN": now}
        data.pm_book_events.append((now, "UP", "BUY", 0.51, 5, 0, 5))
        data.pm_trade_events.append((now, "UP", 0.52, 10, 10))
        data.perp_mark_price = 100_010
        data.perp_index_price = 100_005
        data.funding_rate = 0.0001
        data.perp_trades.append((now, 100_010, 2, "buy"))
        data.open_interest_history.extend([(now - 60, 1000), (now, 1010)])
        data.liquidations.append((now, 50_000))
        market = Market("M", "E", 100_000, now_et() + timedelta(seconds=45),
                        now_et() + timedelta(seconds=50), 1)
        features = build_live_features(data, market, latency_ms=25, now=now)
        self.assertEqual(tuple(features), FEATURE_NAMES)
        self.assertNotIn("official_outcome", features)
        _, coverage = vectorize(features)
        self.assertGreaterEqual(coverage, 0.80)
        data.last_pm_book_ts = {"UP": now - 60, "DOWN": now - 60}
        stale = build_live_features(data, market, latency_ms=25, now=now)
        self.assertIsNone(stale["pm_spread_up"])
        self.assertIsNone(stale["pm_imbalance_down_1"])

    def test_dataset_selection_never_mixes_horizon_rows(self):
        rows = [
            {"market_id": "M", "horizon": "300_180", "seconds_remaining": 295,
             "expiry_et": "1"},
            {"market_id": "M", "horizon": "300_180", "seconds_remaining": 280,
             "expiry_et": "1"},
            {"market_id": "M", "horizon": "60_30", "seconds_remaining": 58,
             "expiry_et": "1"},
            {"market_id": "M", "horizon": "60_30", "seconds_remaining": 45,
             "expiry_et": "1"},
            {"market_id": "M", "horizon": "30_15", "seconds_remaining": 22,
             "expiry_et": "1"},
        ]
        chosen = DatasetBuilder.one_row_per_market_horizon(rows)
        self.assertEqual(len(chosen), 3)
        self.assertIn(280, [row["seconds_remaining"] for row in chosen])
        self.assertIn(45, [row["seconds_remaining"] for row in chosen])


class ExecutionModelTests(unittest.TestCase):
    def test_execution_fit_rejects_nonfinite_data_and_zero_iterations(self):
        x = np.zeros((50, len(EXECUTION_FEATURES)), dtype=float)
        y = np.asarray([0.0, 1.0] * 25)
        with self.assertRaises(ValueError):
            ExecutionLogistic().fit(x, y, max_iter=0)
        x[0, 0] = math.inf
        with self.assertRaises(ValueError):
            ExecutionLogistic().fit(x, y)

    def test_execution_model_fit_and_roundtrip(self):
        rng = random.Random(7)
        rows = []
        for idx in range(300):
            ratio = rng.uniform(0.1, 2.0)
            features = {name: 0.0 for name in EXECUTION_FEATURES}
            features.update({"price": 0.55, "spread": 0.02,
                             "size_usd": 25, "visible_depth_usd": 25 / ratio,
                             "size_depth_ratio": ratio, "seconds_remaining": 60,
                             "latency_ms": rng.uniform(20, 500), "is_fok": 1,
                             "recent_fill_rate": 0.6})
            p = sigmoid(2.5 - 2.0 * ratio - features["latency_ms"] / 1000)
            rows.append({"features": features, "filled": rng.random() < p})
        model = ExecutionModelV2.fit(rows)
        low = dict(rows[0]["features"], size_depth_ratio=0.2)
        high = dict(rows[0]["features"], size_depth_ratio=1.8)
        self.assertGreater(model.predict(execution_vector(low)[0]),
                           model.predict(execution_vector(high)[0]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "execution.json"
            ExecutionModelV2.save(path, model, {
                "validated": True, "live_approved": False,
                "created_utc": now_et().isoformat()})
            loaded = ExecutionModelV2(path)
            self.assertTrue(loaded.validated)
            self.assertFalse(loaded.live_approved)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["metadata"]["live_approved"] = "false"
            path.write_text(json.dumps(payload), encoding="utf-8")
            rejected = ExecutionModelV2(path)
            self.assertFalse(rejected.validated)
            self.assertIn("must be boolean", rejected.error)


class SplitTests(unittest.TestCase):
    def test_purged_walkforward_has_market_level_gap(self):
        rows = []
        for idx in range(30):
            rows.append({"market_id": f"M{idx:02d}", "expiry_et": f"{idx:02d}",
                         "horizon": "60_30", "seconds_remaining": 45})
        cfg = ValidationConfig(min_markets=1, min_train_markets=10,
                               test_markets=5, purge_markets=2)
        folds = list(purged_folds(rows, cfg))
        self.assertTrue(folds)
        train, test = folds[0]
        train_ids = {row["market_id"] for row in train}
        test_ids = {row["market_id"] for row in test}
        self.assertFalse(train_ids & test_ids)
        self.assertEqual(min(test_ids), "M12")


class EventRecorderTests(unittest.IsolatedAsyncioTestCase):
    async def test_bounded_async_recorder_flushes_batch_manifest(self):
        class FakeDB:
            def __init__(self):
                self.rows = []

            def record_event_batch(self, **kwargs):
                self.rows.append(kwargs)

        with tempfile.TemporaryDirectory() as directory:
            fake_db = FakeDB()
            learning = SimpleNamespace(
                event_recording=True, event_dir=Path(directory), event_queue_size=1000,
                event_batch_size=100, event_flush_seconds=0.05,
                user_stream_enabled=False)
            cfg = SimpleNamespace(learning=learning, mode=BotMode.DRY_RUN)
            state = SimpleNamespace(current_market=lambda: None)
            with patch("event_recorder.get_config", return_value=cfg), \
                    patch("event_recorder.get_db", return_value=fake_db), \
                    patch("event_recorder.get_state", return_value=state), \
                    patch("event_recorder.get_bus", return_value=EventBus()):
                from event_recorder import EventRecorder
                recorder = EventRecorder()
                await recorder.start()
                for idx in range(5):
                    recorder.capture("test", "tick", {"price": idx})
                await asyncio.sleep(0.08)
                await recorder.stop()
            self.assertEqual(recorder.written, 5)
            self.assertTrue(fake_db.rows)
            self.assertEqual(fake_db.rows[0]["event_count"], 5)
            self.assertTrue(Path(fake_db.rows[0]["path"]).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
