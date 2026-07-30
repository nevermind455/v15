"""Focused tests for normalized multi-venue BTC taker flow."""
from __future__ import annotations

import json
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace

import conftest  # noqa: F401 - isolates direct unittest execution before project imports
del conftest  # import side effects above are the test-runtime bootstrap
from config import BotMode
from data_department import DataDepartment, MarketData
from global_flow import (
    GlobalFlowBook,
    epoch_seconds,
    parse_bitfinex_trades,
    parse_bitstamp_trades,
    parse_bybit_trades,
    parse_deribit_trades,
    parse_kraken_trades,
    parse_okx_trades,
)
from probability_model import (FEATURE_NAMES, REQUIRED_GLOBAL_FLOW_FEATURES,
                               has_required_global_flow)
from risk_department import RiskDecision
from trade_guard import TradeGuard


class ParserTests(unittest.TestCase):
    def test_official_spot_shapes_normalize_to_btc_and_taker_side(self):
        ts_ms = 1_700_000_000_123
        okx = parse_okx_trades({
            "arg": {"channel": "trades", "instId": "BTC-USDT"},
            "data": [{"px": "30000", "sz": "0.25", "side": "buy",
                      "ts": str(ts_ms), "tradeId": "o1"}],
        })
        bybit = parse_bybit_trades({
            "topic": "publicTrade.BTCUSDT", "ts": ts_ms,
            "data": [{"T": ts_ms, "S": "Sell", "v": "0.4",
                      "p": "30001", "i": "y1", "BT": False}],
        })
        kraken = parse_kraken_trades({
            "channel": "trade", "type": "update",
            "data": [{"symbol": "BTC/USD", "side": "buy", "qty": 0.1,
                      "price": 30002, "trade_id": 7,
                      "timestamp": "2023-11-14T22:13:20.123Z"}],
        })
        bitfinex = parse_bitfinex_trades(
            [42, "te", [88, ts_ms, -0.3, 30003]], 42)
        bitstamp = parse_bitstamp_trades({
            "event": "trade", "channel": "live_trades_btcusd",
            "data": {"id": 99, "microtimestamp": str(ts_ms * 1000),
                     "amount": "0.2", "price": "30004", "type": 0},
        })

        rows = okx + bybit + kraken + bitfinex + bitstamp
        self.assertEqual([row.venue for row in rows],
                         ["okx", "bybit", "kraken", "bitfinex", "bitstamp"])
        self.assertEqual([row.side for row in rows],
                         ["buy", "sell", "buy", "sell", "buy"])
        self.assertEqual([row.qty_btc for row in rows], [0.25, 0.4, 0.1, 0.3, 0.2])
        self.assertTrue(all(row.event_ts is not None for row in rows))

    def test_deribit_inverse_contract_is_converted_from_usd_to_btc(self):
        rows = parse_deribit_trades({
            "jsonrpc": "2.0", "method": "subscription",
            "params": {"channel": "trades.BTC-PERPETUAL.raw", "data": [{
                "trade_id": "d1", "timestamp": 1_700_000_000_000,
                "direction": "buy", "price": 25_000, "amount": 5_000,
            }]},
        })
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].market_type, "perp")
        self.assertAlmostEqual(rows[0].qty_btc, 0.2)

    def test_snapshots_blocks_unknown_sides_and_malformed_json_are_ignored(self):
        self.assertEqual(parse_okx_trades("not-json"), [])
        self.assertEqual(parse_kraken_trades({
            "channel": "trade", "type": "snapshot", "data": []}), [])
        self.assertEqual(parse_bybit_trades({
            "topic": "publicTrade.BTCUSDT", "data": [{
                "T": 1_700_000_000_000, "S": "Buy", "v": "2", "p": "3",
                "i": "block", "BT": True,
            }]}), [])
        self.assertEqual(parse_bitstamp_trades({
            "event": "trade", "data": {"timestamp": 1_700_000_000,
                                           "price": 3, "amount": 1,
                                           "type": 9}}), [])

    def test_structurally_invalid_frames_never_raise(self):
        malformed = [None, 7, True, [], "[]", {"data": 7}, {"data": [7]}]
        parsers = [parse_okx_trades, parse_bybit_trades, parse_kraken_trades,
                   parse_bitstamp_trades, parse_deribit_trades]
        for parser in parsers:
            for payload in malformed:
                with self.subTest(parser=parser.__name__, payload=payload):
                    self.assertEqual(parser(payload), [])

    def test_epoch_normalization_handles_ms_and_microseconds(self):
        self.assertEqual(epoch_seconds(1_700_000_000_000), 1_700_000_000)
        self.assertEqual(epoch_seconds(1_700_000_000_000_000), 1_700_000_000)


class AggregationTests(unittest.TestCase):
    NOW = 1_700_000_000.0

    def _book(self, **kwargs) -> GlobalFlowBook:
        defaults = dict(
            spot_weights={"binance": 1, "okx": 1, "bybit": 1},
            perp_weights={"binance_futures": 1, "deribit": 1},
            stale_seconds=3, max_event_lag_seconds=10,
            min_spot_venues=3, min_perp_venues=2, min_coverage=0.5,
        )
        defaults.update(kwargs)
        return GlobalFlowBook(**defaults)

    def test_venue_balancing_prevents_one_reported_volume_from_dominating(self):
        book = self._book()
        book.add_trade("binance", 30_000, 100, "buy", event_ts=self.NOW,
                       received_ts=self.NOW, trade_id="b")
        book.add_trade("okx", 30_001, 1, "sell", event_ts=self.NOW,
                       received_ts=self.NOW, trade_id="o")
        book.add_trade("bybit", 29_999, 1, "sell", event_ts=self.NOW,
                       received_ts=self.NOW, trade_id="y")
        snap = book.snapshot(5, now=self.NOW)

        self.assertTrue(snap.trusted)
        self.assertAlmostEqual(snap.imbalance, -1 / 3, places=6)
        self.assertLess(snap.signal, 0)
        self.assertGreater(snap.buy_btc, snap.sell_btc)  # raw diagnostic differs
        self.assertGreater(snap.concentration, 0.9)

    def test_quorum_dedup_stale_future_and_price_outlier_gates(self):
        book = self._book()
        self.assertTrue(book.add_trade("binance", 100, 1, "buy",
                                      event_ts=self.NOW, received_ts=self.NOW,
                                      trade_id="same"))
        self.assertFalse(book.add_trade("binance", 100, 1, "buy",
                                       event_ts=self.NOW, received_ts=self.NOW,
                                       trade_id="same"))
        self.assertTrue(book.add_trade("okx", 100.1, 1, "buy",
                                      event_ts=self.NOW, received_ts=self.NOW))
        self.assertFalse(book.add_trade("bybit", 150, 1, "buy",
                                       event_ts=self.NOW, received_ts=self.NOW))
        self.assertFalse(book.add_trade("bybit", 100, 1, "buy",
                                       event_ts=self.NOW - 11, received_ts=self.NOW))
        self.assertFalse(book.add_trade("bybit", 100, 1, "buy",
                                       event_ts=self.NOW + 3, received_ts=self.NOW))
        self.assertFalse(book.snapshot(5, now=self.NOW).trusted)
        self.assertEqual(book.rejections["duplicate"], 1)
        self.assertEqual(book.rejections["price_outlier"], 1)
        self.assertEqual(book.rejections["stale_event"], 1)
        self.assertEqual(book.rejections["future_timestamp"], 1)

    def test_stale_and_disabled_venues_do_not_count_toward_coverage(self):
        book = self._book(
            spot_weights={"binance": 1, "okx": 1, "bybit": 0},
            min_spot_venues=3)
        for index, venue in enumerate(("binance", "okx", "bybit")):
            book.add_trade(venue, 30_000 + index, 1, "buy",
                           event_ts=self.NOW, received_ts=self.NOW)
        snap = book.snapshot(5, now=self.NOW)
        self.assertEqual(snap.active_venues, ("binance", "okx"))
        self.assertFalse(snap.trusted)
        self.assertEqual(len(book.combined_tape("spot", now=self.NOW)), 2)
        self.assertEqual(book.combined_tape("spot", now=self.NOW + 4), [])

    def test_latency_quality_downweights_delayed_venue(self):
        book = self._book(latency_half_life_ms=100)
        book.add_trade("binance", 30_000, 1, "buy", event_ts=self.NOW,
                       received_ts=self.NOW)
        book.add_trade("okx", 30_000, 1, "sell", event_ts=self.NOW - 2,
                       received_ts=self.NOW)
        book.add_trade("bybit", 30_000, 1, "buy", event_ts=self.NOW,
                       received_ts=self.NOW)
        snap = book.snapshot(5, now=self.NOW)
        self.assertTrue(snap.trusted)
        self.assertGreater(snap.imbalance, 0.9)
        self.assertLess(snap.venues["okx"].effective_weight,
                        snap.venues["binance"].effective_weight / 1_000)

    def test_connected_but_delayed_venues_cannot_satisfy_quality_gate(self):
        book = self._book(latency_half_life_ms=100)
        for venue in ("binance", "okx", "bybit"):
            book.add_trade(venue, 30_000, 1, "buy", event_ts=self.NOW - 2,
                           received_ts=self.NOW)
        snap = book.snapshot(5, now=self.NOW)
        self.assertEqual(len(snap.active_venues), 3)
        self.assertEqual(snap.nominal_coverage, 1.0)
        self.assertLess(snap.coverage, 0.01)
        self.assertFalse(snap.trusted)

    def test_v3_training_cannot_treat_legacy_missing_flow_as_zero(self):
        features = {name: 0.0 for name in FEATURE_NAMES}
        self.assertTrue(has_required_global_flow(features))
        features[REQUIRED_GLOBAL_FLOW_FEATURES[0]] = None
        self.assertFalse(has_required_global_flow(features))


class ConnectorBehaviorTests(unittest.IsolatedAsyncioTestCase):
    async def test_ack_is_not_accepted_as_flow_but_valid_trade_is(self):
        dept = DataDepartment()
        self.assertFalse(await dept._on_okx(json.dumps({
            "event": "subscribe", "arg": {"channel": "trades"},
        })))
        now_ms = int(time.time() * 1000)
        self.assertTrue(await dept._on_okx(json.dumps({
            "arg": {"channel": "trades", "instId": "BTC-USDT"},
            "data": [{"px": "60000", "sz": "0.01", "side": "buy",
                      "ts": str(now_ms), "tradeId": "live-1"}],
        })))

    async def test_bitstamp_pusher_ping_receives_pong(self):
        class Socket:
            def __init__(self):
                self.sent = []

            async def send(self, payload):
                self.sent.append(json.loads(payload))

        ws = Socket()
        dept = DataDepartment()
        consumed = await dept._bitstamp_control(
            ws, json.dumps({"event": "pusher:ping", "data": {}}))
        self.assertTrue(consumed)
        self.assertEqual(ws.sent[0]["event"], "pusher:pong")


class LiveSafetyTests(unittest.TestCase):
    def test_stale_or_crossed_spot_book_is_not_a_live_signal(self):
        data = MarketData()
        self.assertTrue(data.set_book([[100, 2]], [[101, 3]]))
        self.assertTrue(data.book_is_fresh())
        data.last_book_ts = time.time() - 10
        data.last_book_monotonic = time.monotonic() - 10
        self.assertFalse(data.book_is_fresh())
        self.assertFalse(data.set_book([[102, 2]], [[101, 3]]))

    def test_stale_pm_book_fails_closed_in_paper_modes(self):
        data = MarketData()
        data.set_pm_book(
            "UP", [{"price": 0.49, "size": 100}],
            [{"price": 0.51, "size": 100}])
        data.last_pm_book_ts["UP"] = time.time() - 60
        data.last_pm_book_monotonic["UP"] = time.monotonic() - 60
        guard = TradeGuard(data, subscribe=False)
        guard.cfg = replace(guard.cfg, mode=BotMode.PAPER_TRADING)
        decision = RiskDecision(
            True, "UP", 2.0, 0.51, "test", p_win=0.8, net_edge=0.29)
        result = guard._liquidity_check(decision)
        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "Polymarket order book is stale")

    def test_live_guard_fails_closed_without_trusted_global_flow(self):
        data = MarketData()
        guard = TradeGuard(data, subscribe=False)
        guard.cfg = replace(
            guard.cfg, mode=BotMode.LIVE_TRADING,
            learning=replace(
                guard.cfg.learning,
                require_validated_live_model=False,
                require_validated_live_execution=False))
        market = SimpleNamespace(price_to_beat=60_000.0,
                                 seconds_remaining=lambda: 60.0)
        pred = SimpleNamespace(market=market, current_btc=60_100.0)
        decision = RiskDecision(True, "UP", 10.0, 0.50, "test")
        result = guard.evaluate(pred, decision)
        self.assertFalse(result.allowed)
        self.assertEqual(result.stage, "FLOW")


if __name__ == "__main__":
    unittest.main(verbosity=2)
