"""
data_department.py — Live market data ingestion for QUANTUM PRIME X.

Owns the primary BTC/Polymarket feeds plus normalized public taker-trade streams
from seven spot venues and two perpetual venues. A shared `MarketData` store is
consumed by the quant department. Feed validation, timestamp alignment,
deduplication, latency monitoring, auto-reconnect, gap/staleness detection, and
health tracking all happen before global flow can become a model feature.

A synthetic mode (env QPX_SIMULATE=1, or no network) drives a realistic random
walk so the full pipeline runs end-to-end without external connectivity. Real
exchange domains are not in the sandbox allow-list; synthetic mode is what runs
here, while the live WS paths are used in production.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Optional

from config import FeedConfig, clock_status, get_clock_offset, get_config
from event_bus import EventType, get_bus
from global_flow import (
    DEFAULT_PERP_WEIGHTS,
    DEFAULT_SPOT_WEIGHTS,
    GlobalFlowBook,
    GlobalFlowSnapshot,
    ParsedTrade,
    epoch_seconds,
    parse_bitfinex_trades,
    parse_bitstamp_trades,
    parse_bybit_trades,
    parse_deribit_trades,
    parse_kraken_trades,
    parse_okx_trades,
    parse_weights,
)
from logger import get_logger
from latency_metrics import (
    begin_ws_frame,
    end_ws_frame,
    event_loop_lag_monitor,
    get_latency_registry,
    mark_json_decoded,
    mark_malformed_frame,
    mark_normalized,
    mark_shared_state_updated,
)
from state_manager import FeedStatus, get_state
from ws_runtime import (
    ReconnectBackoff,
    SequenceTracker,
    finite_timestamp_relation,
    get_ws_runtime,
    validate_text_frame,
)

log = get_logger("websocket")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value}")


_STRICT_JSON_DECODER = json.JSONDecoder(parse_constant=_reject_json_constant)


def _decode_json(raw: Any) -> Any:
    try:
        # Reuse one immutable decoder: ``json.loads`` constructs a decoder for
        # every call when parse_constant is customized. This keeps fail-closed
        # NaN/Infinity handling without that hot-path allocation.
        payload = _STRICT_JSON_DECODER.decode(raw)
    except (TypeError, ValueError):
        mark_malformed_frame()
        raise
    mark_json_decoded()
    return payload


def is_simulate() -> bool:
    return os.getenv("QPX_SIMULATE", "0") == "1"


def _iso_to_ms(ts: Optional[str]) -> Optional[float]:
    """Parse an ISO-8601 timestamp (e.g. Coinbase '…Z') to epoch milliseconds."""
    if not ts:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp() * 1000.0
    except (ValueError, TypeError):
        return None


# ----------------------------------------------------------------------------
# Shared market-data store (single event loop -> plain attributes are safe)
# ----------------------------------------------------------------------------
@dataclass
class OrderBook:
    bids: list[tuple[float, float]] = field(default_factory=list)  # (price, size)
    asks: list[tuple[float, float]] = field(default_factory=list)

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0][0] if self.asks else None

    @property
    def mid(self) -> Optional[float]:
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / 2
        return None

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid and self.best_ask:
            return self.best_ask - self.best_bid
        return None

    def imbalance(self, depth: int = 10) -> float:
        bid_vol = sum(s for _, s in self.bids[:depth])
        ask_vol = sum(s for _, s in self.asks[:depth])
        tot = bid_vol + ask_vol
        return ((bid_vol - ask_vol) / tot) if tot else 0.0

    def liquidity_usd(self, depth: int = 10) -> float:
        return sum(p * s for p, s in self.bids[:depth] + self.asks[:depth])


class MarketData:
    """Rolling buffers shared with the quant department."""

    def __init__(self, maxlen: int = 4000) -> None:
        feed_cfg = get_config().feeds
        self.global_flow_enabled = bool(feed_cfg.global_flow_enabled)
        spot_weights = parse_weights(
            feed_cfg.global_flow_spot_weights, DEFAULT_SPOT_WEIGHTS)
        perp_weights = parse_weights(
            feed_cfg.global_flow_perp_weights, DEFAULT_PERP_WEIGHTS)
        if not feed_cfg.global_flow_enabled:
            spot_weights = {name: 0.0 for name in spot_weights}
            perp_weights = {name: 0.0 for name in perp_weights}
        self.global_flow = GlobalFlowBook(
            maxlen=maxlen,
            spot_weights=spot_weights,
            perp_weights=perp_weights,
            stale_seconds=feed_cfg.global_flow_stale_seconds,
            max_event_lag_seconds=feed_cfg.global_flow_max_event_lag_seconds,
            max_future_skew_seconds=feed_cfg.global_flow_max_future_skew_seconds,
            max_price_deviation=feed_cfg.global_flow_max_price_deviation,
            min_spot_venues=feed_cfg.global_flow_min_spot_venues,
            min_perp_venues=feed_cfg.global_flow_min_perp_venues,
            min_coverage=feed_cfg.global_flow_min_coverage,
            latency_half_life_ms=feed_cfg.global_flow_latency_half_life_ms,
        )
        self.prices: Deque[tuple[float, float]] = deque(maxlen=maxlen)   # (ts, binance price)
        self.chainlink_prices: Deque[tuple[float, float]] = deque(maxlen=maxlen)
        self.cb_prices: Deque[tuple[float, float]] = deque(maxlen=maxlen)  # coinbase
        # Parallel receipt clocks preserve public wall-timestamp tuple schemas
        # while every live age/window calculation uses monotonic time.
        self._prices_monotonic: Deque[float] = deque(maxlen=maxlen)
        self._chainlink_prices_monotonic: Deque[float] = deque(maxlen=maxlen)
        self._cb_prices_monotonic: Deque[float] = deque(maxlen=maxlen)
        self.cb_bid: Optional[float] = None      # coinbase best bid/ask (top of book)
        self.cb_ask: Optional[float] = None
        # Coinbase aggressor-tagged trade tape (ts, price, qty, side) — keeps
        # order flow / volume / delta / VWAP / whale detection alive when the
        # Binance trade feed is geo-blocked (Binance is US-blocked; Coinbase isn't).
        self.cb_trades: Deque[tuple[float, float, float, str]] = deque(maxlen=maxlen)
        self._cb_trades_monotonic: Deque[float] = deque(maxlen=maxlen)
        # rolling Binance-vs-Coinbase basis, used to z-score the cross-exchange
        # signal so a persistent venue basis (or a stale feed) cancels out and
        # only a transient dislocation registers.
        self._skew_hist: Deque[float] = deque(maxlen=180)
        self.trades: Deque[tuple[float, float, float, str]] = deque(maxlen=maxlen)  # ts,price,qty,side
        self._trades_monotonic: Deque[float] = deque(maxlen=maxlen)
        self.book = OrderBook()
        self.last_book_ts: float = 0.0
        self.last_book_monotonic: float = 0.0
        self.price_stale_seconds = max(
            1.0, float(feed_cfg.stale_feed_seconds))
        self._spot_book_stale_seconds = max(
            1.0, float(feed_cfg.global_flow_stale_seconds))
        # Point-in-time order-flow changes. Each row's final value is a signed
        # directional pressure so the live feature builder can aggregate without
        # reconstructing old books from the current snapshot.
        self.spot_book_events: Deque[tuple[float, float]] = deque(maxlen=maxlen)
        self._spot_book_events_monotonic: Deque[float] = deque(maxlen=maxlen)
        self.pm_up_price: Optional[float] = None
        self.pm_down_price: Optional[float] = None
        # Polymarket per-side books (the market we actually trade) — used for the
        # liquidity guard and a real (non-synthesized) DOWN quote for slippage.
        self.pm_up_book = OrderBook()
        self.pm_down_book = OrderBook()
        self.last_pm_book_ts: dict[str, float] = {"UP": 0.0, "DOWN": 0.0}
        self.last_pm_book_monotonic: dict[str, float] = {"UP": 0.0, "DOWN": 0.0}
        self.pm_book_stale_seconds = self.price_stale_seconds
        # True only after both outcome tokens received authoritative full-book
        # snapshots on the current connection. Any resync condition clears it.
        self.pm_book_synchronized: bool = False
        self.pm_down_is_real: bool = False   # True once a genuine DOWN quote is seen
        # (ts, outcome_side, book_side, price, raw_delta, depletion_pressure,
        #  directional_pressure). UP pressure is positive; DOWN pressure negative.
        self.pm_book_events: Deque[tuple] = deque(maxlen=maxlen)
        self._pm_book_events_monotonic: Deque[float] = deque(maxlen=maxlen)
        # (ts, outcome_side, price, size, signed directional notional)
        self.pm_trade_events: Deque[tuple] = deque(maxlen=maxlen)
        self._pm_trade_events_monotonic: Deque[float] = deque(maxlen=maxlen)
        # Optional read-only derivatives context.
        self.perp_mark_price: Optional[float] = None
        self.perp_index_price: Optional[float] = None
        self.funding_rate: Optional[float] = None
        self.perp_trades: Deque[tuple[float, float, float, str]] = deque(maxlen=maxlen)
        self._perp_trades_monotonic: Deque[float] = deque(maxlen=maxlen)
        # (ts, signed liquidation notional): forced BUY is positive, SELL negative.
        self.liquidations: Deque[tuple[float, float]] = deque(maxlen=maxlen)
        self.open_interest_history: Deque[tuple[float, float]] = deque(maxlen=maxlen)
        self._liquidations_monotonic: Deque[float] = deque(maxlen=maxlen)
        self._open_interest_monotonic: Deque[float] = deque(maxlen=maxlen)
        self.last_tick_ts: float = 0.0
        self.last_chainlink_ts: float = 0.0
        self.last_tick_monotonic: float = 0.0
        self.last_chainlink_monotonic: float = 0.0
        self.last_cb_monotonic: float = 0.0
        # validation / gap tracking
        self.gap_count: int = 0
        self.reject_count: int = 0
        self.last_gap_seconds: float = 0.0
        self._gap_threshold: float = 5.0     # trade-sparsity gap flagged for the dashboard;
                                             # genuine silence is caught by stale_feed_seconds (10s)
        self._max_jump: float = 0.10         # reject ticks that jump >10% vs last
        self._chainlink_stale_seconds: float = 15.0

    # -- writers -------------------------------------------------------------
    def _local_event_ts(self, value: Any) -> Optional[float]:
        event = epoch_seconds(value)
        if event is None:
            return None
        local_event = event - get_clock_offset()
        # Permit a small host-clock lag for collection only. Every connected
        # execution mode independently blocks until the clock is corroborated.
        safe, _detail = clock_status()
        if not safe:
            receipt = time.time()
            tolerance = max(
                self.global_flow.max_future_skew_seconds,
                min(10.0, self.global_flow.max_event_lag_seconds),
            )
            if receipt < local_event <= receipt + tolerance:
                return receipt
        return local_event

    def add_trade(self, price: float, qty: float, side: str,
                  event_ts: Any = None, trade_id: Any = None) -> bool:
        """Validate and append a trade. Returns False if rejected as invalid."""
        ts = time.time()
        receipt_monotonic = time.monotonic()
        try:
            price = float(price)
            qty = float(qty)
        except (TypeError, ValueError):
            self.reject_count += 1
            return False
        side = str(side).lower()
        # feed validation: positive price, no implausible jump
        if (not math.isfinite(price) or not math.isfinite(qty)
                or price <= 0 or qty <= 0 or side not in {"buy", "sell"}):
            self.reject_count += 1
            return False
        if self.prices:
            last = self.prices[-1][1]
            if last > 0 and abs(price / last - 1) > self._max_jump:
                self.reject_count += 1
                return False
        # The normalized tape owns timestamp validation and ID deduplication.
        # Reject there before mutating either local tape so burst/reconnect
        # duplicates can never inflate volume or order-flow features.
        if not self.global_flow.add_trade(
                "binance", price, qty, side,
                event_ts=self._local_event_ts(event_ts), trade_id=trade_id,
                received_ts=ts, received_monotonic=receipt_monotonic):
            self.reject_count += 1
            return False
        # gap detection
        if self.last_tick_monotonic:
            delta = receipt_monotonic - self.last_tick_monotonic
            if delta > self._gap_threshold:
                self.gap_count += 1
                self.last_gap_seconds = delta
        self.prices.append((ts, price))
        self._prices_monotonic.append(receipt_monotonic)
        self.trades.append((ts, price, qty, side))
        self._trades_monotonic.append(receipt_monotonic)
        self.last_tick_ts = ts
        self.last_tick_monotonic = receipt_monotonic
        return True

    def add_cb_price(self, price: float) -> bool:
        try:
            price = float(price)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(price) or price <= 0:
            return False
        receipt_monotonic = time.monotonic()
        self.cb_prices.append((time.time(), price))
        self._cb_prices_monotonic.append(receipt_monotonic)
        self.last_cb_monotonic = receipt_monotonic
        return True

    def add_chainlink_price(self, price: float) -> bool:
        """Append the Chainlink BTC/USD value Polymarket uses for 5m markets."""
        ts = time.time()
        receipt_monotonic = time.monotonic()
        try:
            price = float(price)
        except (TypeError, ValueError):
            self.reject_count += 1
            return False
        if not math.isfinite(price) or price <= 0:
            self.reject_count += 1
            return False
        if self.chainlink_prices:
            last = self.chainlink_prices[-1][1]
            if last > 0 and abs(price / last - 1) > self._max_jump:
                self.reject_count += 1
                return False
        self.chainlink_prices.append((ts, price))
        self._chainlink_prices_monotonic.append(receipt_monotonic)
        self.last_chainlink_ts = ts
        self.last_chainlink_monotonic = receipt_monotonic
        return True

    def add_cb_quote(self, bid: float, ask: float) -> bool:
        try:
            bid, ask = float(bid), float(ask)
        except (TypeError, ValueError):
            return False
        if (not math.isfinite(bid) or not math.isfinite(ask)
                or bid <= 0 or ask <= 0 or bid > ask):
            return False
        self.cb_bid, self.cb_ask = bid, ask
        return True

    def add_cb_trade(self, price: float, qty: float, side: str,
                     event_ts: Any = None, trade_id: Any = None) -> bool:
        """Append a Coinbase trade tagged with the AGGRESSOR side (buy/sell).
        Mirrors add_trade's tape shape so order-flow readers are venue-agnostic."""
        try:
            price, qty = float(price), float(qty)
        except (TypeError, ValueError):
            return False
        side = str(side).lower()
        if (not math.isfinite(price) or not math.isfinite(qty)
                or price <= 0 or qty <= 0 or side not in {"buy", "sell"}):
            return False
        ts = time.time()
        receipt_monotonic = time.monotonic()
        if not self.global_flow.add_trade(
                "coinbase", price, qty, side,
                event_ts=self._local_event_ts(event_ts), trade_id=trade_id,
                received_ts=ts, received_monotonic=receipt_monotonic):
            return False
        self.cb_trades.append((ts, price, qty, side))
        self._cb_trades_monotonic.append(receipt_monotonic)
        return True

    def add_venue_trade(self, trade: ParsedTrade) -> bool:
        """Ingest a parsed public trade into the normalized global-flow tape."""
        return self.global_flow.add_trade(
            trade.venue, trade.price, trade.qty_btc, trade.side,
            market_type=trade.market_type,
            event_ts=self._local_event_ts(trade.event_ts),
            trade_id=trade.trade_id,
        )

    def cross_exchange_skew(self) -> Optional[float]:
        """Z-scored Binance-vs-Coinbase dislocation (NOT the raw level gap).

        The raw (b-c)/c is dominated by a persistent venue basis — and if the
        Binance feed is stale (e.g. the US geo-block), that basis is a CONSTANT
        that saturates the signal to ±1 forever (the bug that pinned every
        prediction). So we (a) require a FRESH Binance tick, and (b) de-mean and
        scale by the rolling basis distribution, leaving only the transient,
        mean-reverting dislocation that actually carries lead-lag information.
        Returns a z-score; None if Binance is stale or a feed is missing; 0.0
        until enough history exists to know the basis.
        """
        # Stale Binance feed -> don't compare a frozen price to a live one.
        if (not self.last_tick_ts or self._receipt_age(
                self.last_tick_monotonic, self.last_tick_ts) > 5.0):
            return None
        b = self.prices[-1][1] if self.prices else None
        if self.cb_bid is not None and self.cb_ask is not None:
            c = (self.cb_bid + self.cb_ask) / 2.0
        else:
            c = self.cb_prices[-1][1] if self.cb_prices else None
        if not b or not c:
            return None
        raw = (b - c) / c
        self._skew_hist.append(raw)
        n = len(self._skew_hist)
        if n < 20:
            return 0.0   # not enough history to separate basis from dislocation
        mean = sum(self._skew_hist) / n
        sd = (sum((x - mean) ** 2 for x in self._skew_hist) / n) ** 0.5 or 1e-9
        return (raw - mean) / sd

    @staticmethod
    def _exchange_levels(levels: Any) -> list[tuple[float, float]]:
        rows: list[tuple[float, float]] = []
        if not isinstance(levels, (list, tuple)):
            return rows
        for level in levels:
            try:
                price, size = float(level[0]), float(level[1])
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            if (math.isfinite(price) and math.isfinite(size)
                    and price > 0 and size > 0):
                rows.append((price, size))
        return rows

    def set_book(self, bids, asks) -> bool:
        old_bids = {p: s for p, s in self.book.bids[:20]}
        old_asks = {p: s for p, s in self.book.asks[:20]}
        new_bids = sorted(self._exchange_levels(bids), reverse=True)[:20]
        new_asks = sorted(self._exchange_levels(asks))[:20]
        if not new_bids or not new_asks or new_bids[0][0] >= new_asks[0][0]:
            self.reject_count += 1
            return False
        self.book.bids = new_bids
        self.book.asks = new_asks
        self.last_book_ts = time.time()
        self.last_book_monotonic = time.monotonic()
        # Snapshot OFI: bid additions/removals carry their natural sign; ask
        # additions are bearish and ask removals bullish.
        new_bid_map, new_ask_map = dict(new_bids), dict(new_asks)
        pressure = sum(new_bid_map.get(p, 0.0) - old_bids.get(p, 0.0)
                       for p in set(old_bids) | set(new_bid_map))
        pressure -= sum(new_ask_map.get(p, 0.0) - old_asks.get(p, 0.0)
                        for p in set(old_asks) | set(new_ask_map))
        if pressure:
            self.spot_book_events.append((time.time(), pressure))
            self._spot_book_events_monotonic.append(time.monotonic())
        return True

    @staticmethod
    def _receipt_age(monotonic_stamp: float, wall_stamp: float,
                     *, now_monotonic: float | None = None,
                     now_wall: float | None = None) -> float:
        """Elapsed receipt age with monotonic time as the authoritative clock.

        Wall time is retained for event datasets and legacy injected state only;
        it is never compared with monotonic age because an OS clock step must not
        alter a live freshness duration.
        """
        if not monotonic_stamp and not wall_stamp:
            return math.inf
        if monotonic_stamp:
            return ((time.monotonic() if now_monotonic is None else now_monotonic)
                    - monotonic_stamp)
        return ((time.time() if now_wall is None else now_wall) - wall_stamp)

    def book_is_fresh(self, *, now: Optional[float] = None,
                      limit: Optional[float] = None) -> bool:
        try:
            current = float(now if now is not None else time.time())
            threshold = (self._spot_book_stale_seconds if limit is None
                         else max(0.1, float(limit)))
        except (TypeError, ValueError):
            return False
        if not math.isfinite(current) or not math.isfinite(threshold):
            return False
        age = ((current - self.last_book_ts) if now is not None
               else self._receipt_age(
                   self.last_book_monotonic, self.last_book_ts))
        return math.isfinite(age) and 0.0 <= age <= threshold

    def set_pm(self, up: Optional[float], down: Optional[float]) -> None:
        def valid(value):
            if value is None:
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if math.isfinite(number) and 0.0 < number < 1.0 else None
        self.pm_up_price, self.pm_down_price = valid(up), valid(down)

    @staticmethod
    def _book_levels(levels) -> Optional[list[tuple[float, float]]]:
        """Normalize CLOB/exchange book levels into (price, size) float tuples.
        Polymarket sends {"price","size"} dicts; Binance sends [price, size]
        pairs. Malformed entries are skipped rather than killing the feed."""
        out: list[tuple[float, float]] = []
        if not isinstance(levels, (list, tuple)):
            return None
        for lvl in levels:
            try:
                if isinstance(lvl, dict):
                    row = (float(lvl["price"]), float(lvl["size"]))
                else:
                    row = (float(lvl[0]), float(lvl[1]))
                if (not math.isfinite(row[0]) or not math.isfinite(row[1])
                        or not 0 < row[0] < 1 or row[1] <= 0):
                    return None
                out.append(row)
            except (TypeError, ValueError, KeyError, IndexError):
                return None
        return out

    def set_pm_book(self, side: str, bids, asks) -> bool:
        if side not in {"UP", "DOWN"}:
            return False
        book = self.pm_up_book if side == "UP" else self.pm_down_book
        # CLOB levels are {"price","size"} dicts (not Binance's [price, size]
        # pairs) and aren't guaranteed best-first, so sort so best_bid/best_ask
        # and the [:depth] liquidity slice reflect real top-of-book.
        b = self._book_levels(bids)
        a = self._book_levels(asks)
        if b is None or a is None:
            return False
        b.sort(key=lambda lvl: lvl[0], reverse=True)   # best (highest) bid first
        a.sort(key=lambda lvl: lvl[0])                 # best (lowest) ask first
        if b and a and b[0][0] >= a[0][0]:
            return False
        old_bids, old_asks = dict(book.bids), dict(book.asks)
        book.bids = b[:20]
        book.asks = a[:20]
        self.last_pm_book_ts[side] = time.time()
        self.last_pm_book_monotonic[side] = time.monotonic()
        self._record_pm_snapshot_changes(side, old_bids, old_asks,
                                         dict(book.bids), dict(book.asks))
        return True

    def _record_pm_snapshot_changes(self, side: str, old_bids: dict,
                                    old_asks: dict, new_bids: dict,
                                    new_asks: dict) -> None:
        for book_side, old, new in (("BUY", old_bids, new_bids),
                                    ("SELL", old_asks, new_asks)):
            for price in set(old) | set(new):
                delta = float(new.get(price, 0.0)) - float(old.get(price, 0.0))
                if delta:
                    self._record_pm_change(side, book_side, float(price), delta)

    def _record_pm_change(self, side: str, book_side: str,
                          price: float, delta: float) -> None:
        outcome_sign = 1.0 if side == "UP" else -1.0
        token_pressure = delta if book_side == "BUY" else -delta
        directional = outcome_sign * token_pressure
        depletion = directional if delta < 0 else 0.0
        self.pm_book_events.append(
            (time.time(), side, book_side, price, delta, depletion, directional))
        self._pm_book_events_monotonic.append(time.monotonic())

    def update_pm_level(self, side: str, book_side: str,
                        price: float, size: float, *,
                        best_bid=None, best_ask=None) -> bool:
        """Apply one official CLOB ``price_change`` level update.

        ``BUY`` changes bids and ``SELL`` changes asks.  A zero size removes the
        level.  Re-sorting after every small update keeps best bid/ask correct
        even when the server sends changes out of price order.

        Polymarket may atomically move the complementary token and report only
        the new level plus authoritative best quotes. Levels that contradict
        those quotes are stale and can be removed without inventing liquidity.
        """
        if side not in {"UP", "DOWN"}:
            return False
        book = self.pm_up_book if side == "UP" else self.pm_down_book
        normalized_side = str(book_side).upper()
        if normalized_side not in {"BUY", "SELL"}:
            return False
        attr = "bids" if normalized_side == "BUY" else "asks"
        try:
            p, s = float(price), float(size)
        except (TypeError, ValueError):
            return False
        if (not math.isfinite(p) or not math.isfinite(s)
                or p <= 0 or p >= 1 or s < 0):
            return False
        bids = list(book.bids)
        asks = list(book.asks)
        pruned_bids = []
        pruned_asks = []
        if best_bid not in (None, "") and best_ask not in (None, ""):
            try:
                authoritative_bid = float(best_bid)
                authoritative_ask = float(best_ask)
            except (TypeError, ValueError):
                return False
            if (not math.isfinite(authoritative_bid)
                    or not math.isfinite(authoritative_ask)
                    or not 0.0 <= authoritative_bid < authoritative_ask <= 1.0):
                return False
            if (s > 0.0 and normalized_side == "BUY"
                    and p > authoritative_bid + 1e-12):
                return False
            if (s > 0.0 and normalized_side == "SELL"
                    and p < authoritative_ask - 1e-12):
                return False
            pruned_bids = [
                level for level in bids
                if level[0] > authoritative_bid + 1e-12]
            pruned_asks = [
                level for level in asks
                if level[0] < authoritative_ask - 1e-12]
            if pruned_bids:
                bids = [level for level in bids
                        if level[0] <= authoritative_bid + 1e-12]
            if pruned_asks:
                asks = [level for level in asks
                        if level[0] >= authoritative_ask - 1e-12]
        levels = {p: s for p, s in (bids if attr == "bids" else asks)}
        previous = float(levels.get(p, 0.0))
        if s == 0:
            levels.pop(p, None)
        else:
            levels[p] = s
        rows = list(levels.items())
        rows.sort(key=lambda lvl: lvl[0], reverse=(attr == "bids"))
        if attr == "bids":
            bids = rows[:20]
        else:
            asks = rows[:20]
        # Validate the complete prospective book before mutating shared state.
        candidate_bid = bids[0][0] if bids else None
        candidate_ask = asks[0][0] if asks else None
        if (candidate_bid is not None and candidate_ask is not None
                and candidate_bid >= candidate_ask):
            return False
        book.bids = bids
        book.asks = asks
        self.last_pm_book_ts[side] = time.time()
        self.last_pm_book_monotonic[side] = time.monotonic()
        for removed_price, removed_size in pruned_bids:
            self._record_pm_change(side, "BUY", removed_price, -removed_size)
        for removed_price, removed_size in pruned_asks:
            self._record_pm_change(side, "SELL", removed_price, -removed_size)
        delta = s - previous
        if delta:
            self._record_pm_change(side, normalized_side, p, delta)
        return True

    def add_pm_trade(self, side: str, price: float, size: float = 0.0,
                     aggressor: str = "buy") -> bool:
        try:
            price, size = float(price), float(size)
        except (TypeError, ValueError):
            return False
        aggressor = str(aggressor).lower()
        if (side not in {"UP", "DOWN"} or aggressor not in {"buy", "sell"}
                or not math.isfinite(price) or not 0.0 < price < 1.0
                or not math.isfinite(size) or size < 0.0):
            return False
        outcome_sign = 1.0 if side == "UP" else -1.0
        aggressor_sign = 1.0 if aggressor == "buy" else -1.0
        magnitude = size or 1.0
        self.pm_trade_events.append(
            (time.time(), side, price, size,
             outcome_sign * aggressor_sign * magnitude))
        self._pm_trade_events_monotonic.append(time.monotonic())
        return True

    def add_perp_trade(self, price: float, qty: float, side: str,
                       venue: str = "binance_futures", event_ts: Any = None,
                       trade_id: Any = None) -> bool:
        try:
            price, qty = float(price), float(qty)
        except (TypeError, ValueError):
            return False
        side = str(side).lower()
        if (math.isfinite(price) and math.isfinite(qty)
                and price > 0 and qty > 0 and side in {"buy", "sell"}):
            ts = time.time()
            receipt_monotonic = time.monotonic()
            local_event = self._local_event_ts(event_ts)
            accepted = self.global_flow.add_trade(
                venue, price, qty, side, market_type="perp",
                event_ts=local_event, trade_id=trade_id, received_ts=ts,
                received_monotonic=receipt_monotonic)
            if accepted:
                self.perp_trades.append(
                    (local_event or ts, float(price), float(qty), side))
                self._perp_trades_monotonic.append(receipt_monotonic)
            return accepted
        return False

    def add_liquidation(self, price: float, qty: float, side: str) -> bool:
        try:
            price, qty = float(price), float(qty)
        except (TypeError, ValueError):
            return False
        side = str(side).lower()
        if (not math.isfinite(price) or not math.isfinite(qty)
                or price <= 0.0 or qty <= 0.0 or side not in {"buy", "sell"}):
            return False
        sign = 1.0 if side == "buy" else -1.0
        self.liquidations.append((time.time(), sign * price * qty))
        self._liquidations_monotonic.append(time.monotonic())
        return True

    def add_open_interest(self, value: float) -> bool:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return False
        if math.isfinite(value) and value >= 0:
            self.open_interest_history.append((time.time(), value))
            self._open_interest_monotonic.append(time.monotonic())
            return True
        return False

    def executable_buy_vwap(self, side: str, notional_usd: float,
                            max_price: float = 0.999) -> tuple[Optional[float], float, bool]:
        """Visible-book VWAP for a buy and whether the whole notional fits.

        Returns ``(vwap, filled_notional, complete)``.  It never invents depth;
        callers must reject an incomplete FOK estimate or reduce the order.
        """
        if side not in {"UP", "DOWN"}:
            return None, 0.0, False
        try:
            requested = float(notional_usd)
            max_price = float(max_price)
        except (TypeError, ValueError):
            return None, 0.0, False
        if (not math.isfinite(requested) or requested <= 0.0
                or not math.isfinite(max_price) or not 0.0 < max_price < 1.0):
            return None, 0.0, False
        book = self.pm_up_book if side == "UP" else self.pm_down_book
        remaining = requested
        spent = shares = 0.0
        for raw_price, raw_shares in book.asks:
            try:
                price, available_shares = float(raw_price), float(raw_shares)
            except (TypeError, ValueError):
                continue
            if (not math.isfinite(price) or not math.isfinite(available_shares)
                    or not 0.0 < price < 1.0 or available_shares <= 0.0):
                continue
            if price > max_price + 1e-12:
                break
            level_usd = price * available_shares
            take_usd = min(remaining, level_usd)
            if take_usd > 0 and price > 0:
                spent += take_usd
                shares += take_usd / price
                remaining -= take_usd
            if remaining <= 1e-9:
                break
        return ((spent / shares) if shares > 0 else None,
                spent, remaining <= 1e-9)

    def pm_liquidity_usd(self, side: str, depth: int = 10) -> Optional[float]:
        """Executable ask-side USDC depth for a BUY of the outcome we trade.

        Bid depth cannot fill a BUY and must not make a thin ask book look
        liquid to the risk gate or its liquidity sizing damper.
        None when no book snapshot has arrived yet (caller should not gate on
        a number it doesn't have)."""
        book = self.pm_up_book if side == "UP" else self.pm_down_book
        if not book.bids and not book.asks:
            return None
        return sum(price * shares for price, shares in book.asks[:depth])

    def pm_book_is_fresh(self, side: str, limit: float) -> bool:
        if side not in {"UP", "DOWN"}:
            return False
        try:
            limit = float(limit)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(limit) or limit <= 0.0:
            return False
        stamp = self.last_pm_book_ts.get(side, 0.0)
        mono = self.last_pm_book_monotonic.get(side, 0.0)
        age = self._receipt_age(mono, stamp)
        return math.isfinite(age) and 0.0 <= age <= limit

    def pm_book_age(self, side: str) -> Optional[float]:
        if side not in {"UP", "DOWN"}:
            return None
        stamp = self.last_pm_book_ts.get(side, 0.0)
        mono = self.last_pm_book_monotonic.get(side, 0.0)
        age = self._receipt_age(mono, stamp)
        return age if math.isfinite(age) and age >= 0.0 else None

    # -- readers -------------------------------------------------------------
    def _fresh_chainlink_price(self) -> Optional[float]:
        if not self.chainlink_prices or not self.last_chainlink_ts:
            return None
        if self._receipt_age(
                self.last_chainlink_monotonic,
                self.last_chainlink_ts) > self._chainlink_stale_seconds:
            return None
        return self.chainlink_prices[-1][1]

    def current_price(self) -> Optional[float]:
        chainlink = self._fresh_chainlink_price()
        if chainlink is not None:
            return chainlink
        global_price = self.global_flow.reference_price("spot")
        if global_price is not None:
            return global_price
        if (self.cb_prices
                and 0.0 <= self._receipt_age(
                    self.last_cb_monotonic, self.cb_prices[-1][0])
                <= self.price_stale_seconds):
            return self.cb_prices[-1][1]
        if (self.prices and self.last_tick_ts
                and 0.0 <= self._receipt_age(
                    self.last_tick_monotonic, self.last_tick_ts)
                <= self.price_stale_seconds):
            return self.prices[-1][1]
        return self.book.mid if self.book_is_fresh() else None

    def price_series(self) -> list[tuple[float, float]]:
        """Primary displayed BTC series: Chainlink when fresh, else exchange."""
        if self._fresh_chainlink_price() is not None:
            return list(self.chainlink_prices)
        candidates = []
        if (self.prices and self.last_tick_ts
                and 0.0 <= self._receipt_age(
                    self.last_tick_monotonic, self.last_tick_ts)
                <= self.price_stale_seconds):
            candidates.append((self.last_tick_monotonic, self.prices))
        if (self.cb_prices
                and 0.0 <= self._receipt_age(
                    self.last_cb_monotonic, self.cb_prices[-1][0])
                <= self.price_stale_seconds):
            candidates.append((self.last_cb_monotonic, self.cb_prices))
        if not candidates:
            return []
        return list(max(candidates, key=lambda item: item[0])[1])

    def price_as_of(self, ts_epoch: float) -> Optional[float]:
        """The bot's own observed BTC price at/just before a wall-clock epoch
        second, read from the primary live buffer. Used only as a fallback when
        the market's canonical open price cannot be fetched. Returns None if the
        buffer does not reach back to that time."""
        for series in (self.chainlink_prices, self.prices):
            best = self._price_as_of_series(series, ts_epoch)
            if best is not None:
                return best
        return None

    def chainlink_price_as_of(self, ts_epoch: float) -> Optional[float]:
        """Chainlink-only price at/just before an epoch second.

        BTC 5m Polymarket markets resolve against Chainlink, so discovery can
        use this as a canonical fallback without crossing venue bases.
        """
        return self._price_as_of_series(self.chainlink_prices, ts_epoch)

    @staticmethod
    def _price_as_of_series(series: Deque[tuple[float, float]],
                            ts_epoch: float) -> Optional[float]:
        if not series or ts_epoch < series[0][0]:
            return None
        best = None
        for t, p in series:
            if t <= ts_epoch:
                best = p
            else:
                break
        return best

    def exchange_spread(self) -> Optional[float]:
        binance_age = self._receipt_age(
            self.last_tick_monotonic, self.last_tick_ts)
        coinbase_age = self._receipt_age(
            self.last_cb_monotonic, self.cb_prices[-1][0] if self.cb_prices else 0.0)
        b = (self.prices[-1][1] if self.prices
             and 0.0 <= binance_age <= self.price_stale_seconds else None)
        c = (self.cb_prices[-1][1] if self.cb_prices
             and 0.0 <= coinbase_age <= self.price_stale_seconds else None)
        if b and c:
            return abs(b - c)
        return None

    def trade_flow(self, seconds: float) -> tuple[float, float]:
        """Aggressive (buy, sell) base volume across all fresh subscribed venues."""
        snapshot = self.global_flow.snapshot(seconds, "spot")
        if snapshot.active_venues:
            return snapshot.buy_btc, snapshot.sell_btc
        src = self._trade_src(seconds)
        buy = sum(q for _, _, q, s in src if s == "buy")
        sell = sum(q for _, _, q, s in src if s == "sell")
        return buy, sell

    def volume(self, seconds: float) -> float:
        """Total traded base volume over all fresh subscribed venues."""
        return sum(q for _, _, q, _ in self._trade_src(seconds))

    def delta_volume(self, seconds: float) -> float:
        """Signed cumulative delta = aggressive buy − sell base volume."""
        buy, sell = self.trade_flow(seconds)
        return buy - sell

    def vwap(self, seconds: float) -> Optional[float]:
        """Volume-weighted average price over the window (fresh venues).
        None when no sized trades have arrived (caller falls back to last)."""
        num = den = 0.0
        for _, p, q, _ in self._trade_src(seconds):
            if p > 0 and q > 0:
                num += p * q
                den += q
        return (num / den) if den > 0 else None

    def whale_flow(self, seconds: float, min_pct: float = 0.90) -> tuple[float, int]:
        """Net direction of LARGE ('whale') trades in the window. 'Large' = size
        at/above the `min_pct` quantile of recent sizes (adaptive, so it tracks
        the venue's typical clip rather than a hard-coded notional). Returns
        (signed imbalance in [-1,1], whale_count)."""
        rows = [(q, s) for _, _, q, s in self._trade_src(seconds) if q > 0]
        if len(rows) < 5:
            return 0.0, 0
        sizes = sorted(q for q, _ in rows)
        thr = sizes[min(len(sizes) - 1, int(len(sizes) * min_pct))]
        buy = sum(q for q, s in rows if q >= thr and s == "buy")
        sell = sum(q for q, s in rows if q >= thr and s == "sell")
        tot = buy + sell
        cnt = sum(1 for q, _ in rows if q >= thr)
        return (((buy - sell) / tot) if tot else 0.0), cnt

    def tick_velocity(self, seconds: float = 1.0) -> float:
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(seconds) or seconds <= 0:
            return 0.0
        return len(self._rows_within(
            self.prices, self._prices_monotonic, seconds)) / seconds

    # -- venue-agnostic signal tape -----------------------------------------
    def _signal_tape_src(self) -> Deque[tuple[float, float]]:
        """Freshest BTC tick tape for price-derived signals (momentum / realized
        vol / velocity). Binance is preferred, but it's geo-blocked from US IPs —
        so when its feed is stale we fall back to Coinbase (US-accessible) instead
        of starving the signals. One source per call, so no venue mixing within a
        single estimate."""
        if (self.last_tick_ts and 0.0 <= self._receipt_age(
                self.last_tick_monotonic, self.last_tick_ts) <= 3.0
                and len(self.prices) >= 2):
            return self.prices
        return self.cb_prices

    def _signal_tape_with_clock(
            self) -> tuple[Deque[tuple[float, float]], Deque[float]]:
        source = self._signal_tape_src()
        if source is self.prices:
            return source, self._prices_monotonic
        return source, self._cb_prices_monotonic

    @staticmethod
    def _rows_within(rows, monotonic_rows, seconds: float):
        try:
            window = float(seconds)
        except (TypeError, ValueError):
            return []
        if window == math.inf:
            return list(rows)
        if not math.isfinite(window) or window <= 0.0:
            return []
        values = list(rows)
        clocks = list(monotonic_rows)
        if len(values) == len(clocks):
            cutoff = time.monotonic() - window
            return [row for row, stamp in zip(values, clocks)
                    if math.isfinite(stamp) and stamp >= cutoff]
        # Legacy/offline tests may inject public wall-timestamp rows directly.
        cutoff = time.time() - window
        return [row for row in values if row and row[0] >= cutoff]

    @staticmethod
    def _project_monotonic_rows(rows, monotonic_rows):
        values = list(rows)
        clocks = list(monotonic_rows)
        if len(values) != len(clocks):
            return values
        wall_anchor = time.time()
        monotonic_anchor = time.monotonic()
        return [
            (wall_anchor - max(0.0, monotonic_anchor - stamp), *row[1:])
            for row, stamp in zip(values, clocks)
            if row and math.isfinite(stamp) and stamp <= monotonic_anchor + 1e-6
        ]

    def monotonic_price_series(self) -> list[tuple[float, float]]:
        """Feature-view timestamps whose intervals come only from monotonic time."""
        source, clocks = self._signal_tape_with_clock()
        return self._project_monotonic_rows(source, clocks)

    def monotonic_event_series(self, name: str) -> list[tuple]:
        pairs = {
            "spot_book_events": (
                self.spot_book_events, self._spot_book_events_monotonic),
            "pm_book_events": (
                self.pm_book_events, self._pm_book_events_monotonic),
            "pm_trade_events": (
                self.pm_trade_events, self._pm_trade_events_monotonic),
            "perp_trades": (
                self.perp_trades, self._perp_trades_monotonic),
            "liquidations": (
                self.liquidations, self._liquidations_monotonic),
            "open_interest_history": (
                self.open_interest_history, self._open_interest_monotonic),
        }
        rows, clocks = pairs.get(str(name), ((), ()))
        return self._project_monotonic_rows(rows, clocks)

    def _trade_src(self, seconds: float | None = None) -> list[tuple[float, float, float, str]]:
        """Combined fresh trade tape for cross-venue order-flow signals.

        Binance and Coinbase are separate pools of real trading activity, so
        summing their fresh aggressor-tagged prints is more representative than
        silently discarding one venue.  Stale venues are excluded rather than
        allowed to bias the window.
        """
        global_rows = self.global_flow.combined_tape(
            "spot", max_age=seconds)
        if global_rows:
            return global_rows
        rows: list[tuple[float, float, float, str]] = []
        window = float(seconds) if seconds is not None else math.inf
        if self.trades and 0.0 <= self._receipt_age(
                self.last_tick_monotonic, self.last_tick_ts) <= 3.0:
            rows.extend(self._rows_within(
                self.trades, self._trades_monotonic, window))
        if self.cb_trades and 0.0 <= self._receipt_age(
                self.last_cb_monotonic,
                self.cb_prices[-1][0] if self.cb_prices else 0.0) <= 3.0:
            rows.extend(self._rows_within(
                self.cb_trades, self._cb_trades_monotonic, window))
        if not rows:
            # Preserve historical-window usability when both feeds have gone
            # quiet; callers still apply their own time cutoff.
            source = self.trades if self.trades else self.cb_trades
            clocks = (self._trades_monotonic if self.trades
                      else self._cb_trades_monotonic)
            rows.extend(self._rows_within(source, clocks, window))
        rows.sort(key=lambda row: row[0])
        return rows

    def global_flow_snapshot(self, seconds: float,
                             market_type: str = "spot") -> GlobalFlowSnapshot:
        return self.global_flow.snapshot(seconds, market_type)

    def global_perp_tape(self) -> list[tuple[float, float, float, str]]:
        rows = self.global_flow.combined_tape("perp")
        return rows if rows else list(self.perp_trades)

    def tape_within(self, seconds: float) -> list[tuple[float, float]]:
        """Timestamped (ts, price) ticks within the window from the freshest venue."""
        source, clocks = self._signal_tape_with_clock()
        return list(self._rows_within(source, clocks, seconds))

    def tape_velocity(self, seconds: float = 1.0) -> float:
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(seconds) or seconds <= 0:
            return 0.0
        source, clocks = self._signal_tape_with_clock()
        return len(self._rows_within(source, clocks, seconds)) / seconds

    def is_stale(self, limit: float) -> bool:
        try:
            limit = float(limit)
        except (TypeError, ValueError):
            return True
        if not math.isfinite(limit) or limit < 0.0:
            return True
        age = self.primary_price_age()
        return age is None or age > limit

    def primary_price_age(self) -> Optional[float]:
        ages = []
        for mono, wall in (
                (self.last_tick_monotonic, self.last_tick_ts),
                (self.last_chainlink_monotonic, self.last_chainlink_ts),
                (self.last_cb_monotonic,
                 self.cb_prices[-1][0] if self.cb_prices else 0.0)):
            age = self._receipt_age(mono, wall)
            if math.isfinite(age) and age >= 0.0:
                ages.append(age)
        global_age = self.global_flow.monotonic_age("spot")
        if global_age is not None:
            ages.append(global_age)
        if not ages:
            return None
        return min(ages)

    def price_feed_ages(self) -> dict[str, Optional[float]]:
        ages = {
            "chainlink": (self._receipt_age(
                self.last_chainlink_monotonic, self.last_chainlink_ts)
                if self.last_chainlink_ts else None),
            "binance": (self._receipt_age(
                self.last_tick_monotonic, self.last_tick_ts)
                if self.last_tick_ts else None),
            "coinbase": (self._receipt_age(
                self.last_cb_monotonic, self.cb_prices[-1][0])
                if self.cb_prices else None),
        }
        for venue, status in self.global_flow.health().items():
            if (status.get("market_type") == "spot" and venue != "binance"
                    and status.get("enabled")):
                flow_age = status.get("age_seconds")
                ticker_age = ages.get(venue)
                if ticker_age is None:
                    ages[venue] = flow_age
                elif flow_age is not None:
                    ages[venue] = min(ticker_age, flow_age)
        return ages

    def stale_price_feeds(self, limit: float) -> list[str]:
        return [
            feed for feed, age in self.price_feed_ages().items()
            if age is not None and age > limit
        ]

    def total_reject_count(self) -> int:
        """All validation rejects, including normalized global-flow events."""
        return self.reject_count + sum(self.global_flow.rejections.values())



# ----------------------------------------------------------------------------
# Data department
# ----------------------------------------------------------------------------
class DataDepartment:
    def __init__(self) -> None:
        self.cfg = get_config()
        self.feeds: FeedConfig = self.cfg.feeds
        self.state = get_state()
        self.bus = get_bus()
        self.data = MarketData()
        self._tasks: list[asyncio.Task] = []
        self._running = False
        self._pm_tokens: tuple[str, str] | None = None
        self._bitfinex_trade_channel: int | None = None
        self._lat_ewma: float | None = None      # smoothed excess feed lag (ms)
        self._lat_floor: float | None = None     # rolling-min baseline (skew + base delay)
        self._lat_floor_logged = False
        self._ws_runtime = get_ws_runtime()
        self._lag_stop = asyncio.Event()
        self._lag_task: asyncio.Task | None = None
        self._binance_trade_sequence = SequenceTracker()
        self._binance_depth_sequence = SequenceTracker()
        self._coinbase_trade_sequence = SequenceTracker()
        self._binance_futures_trade_sequence = SequenceTracker()
        self._pm_snapshot_ready: set[str] = set()
        self._pm_frame_hashes: Deque[bytes] = deque(maxlen=2048)
        self._pm_frame_hash_set: set[bytes] = set()
        self._pm_resync_required = False
        self._last_pm_decoded: Any = None

    def set_pm_tokens(self, up_token: str, down_token: str) -> None:
        if not up_token or not down_token:
            self.clear_pm_tokens()
            return
        tokens = (up_token, down_token)
        if self._pm_tokens != tokens:
            self.data.set_pm(None, None)
            self.data.pm_down_is_real = False
            self.data.pm_up_book = OrderBook()
            self.data.pm_down_book = OrderBook()
            self.data.last_pm_book_ts = {"UP": 0.0, "DOWN": 0.0}
            self.data.last_pm_book_monotonic = {"UP": 0.0, "DOWN": 0.0}
            self.data.pm_book_events.clear()
            self.data._pm_book_events_monotonic.clear()
            self.data.pm_trade_events.clear()
            self.data._pm_trade_events_monotonic.clear()
            self._reset_pm_book_base()
        self._pm_tokens = tokens
        self.state.set_feed("polymarket", FeedStatus.CONNECTING)

    def clear_pm_tokens(self) -> None:
        self._pm_tokens = None
        self.data.set_pm(None, None)
        self.data.pm_down_is_real = False
        self.data.pm_up_book = OrderBook()
        self.data.pm_down_book = OrderBook()
        self.data.last_pm_book_ts = {"UP": 0.0, "DOWN": 0.0}
        self.data.last_pm_book_monotonic = {"UP": 0.0, "DOWN": 0.0}
        self.data.pm_book_events.clear()
        self.data._pm_book_events_monotonic.clear()
        self.data.pm_trade_events.clear()
        self.data._pm_trade_events_monotonic.clear()
        self._reset_pm_book_base()
        self.state.set_feed("polymarket", FeedStatus.WAITING)

    def _reset_pm_book_base(self) -> None:
        self._pm_snapshot_ready.clear()
        self._pm_frame_hashes.clear()
        self._pm_frame_hash_set.clear()
        self._pm_resync_required = False
        self.data.pm_book_synchronized = False
        self._last_pm_decoded = None

    def _record_latency(self, event_ms: Optional[float]) -> None:
        """Feed lag = local receipt − the exchange's own event timestamp.

        Two corrections stop a skewed PC clock from being misread as feed lag
        (the cause of every feed reading an identical, steady 'NNNNms LAGGED'):
          1. anchor receipt to server time via the offset discovery measured
             from the API Date header; and
          2. subtract a self-calibrating floor — the rolling-minimum sample,
             which absorbs any residual constant skew plus the irreducible
             network delay — so we report the EXCESS lag above best-case. A
             steady clock offset then reads ~0ms; only genuine slippage shows.
        """
        if event_ms is None:
            return
        try:
            event_ms = float(event_ms)
        except (TypeError, ValueError):
            return
        if not math.isfinite(event_ms) or event_ms <= 0.0:
            return
        raw = (time.time() + get_clock_offset()) * 1000.0 - event_ms
        if not math.isfinite(raw):
            return
        if raw < -1000.0 or raw > 120_000.0:
            return  # gross skew / bad parse -> ignore the sample
        # Snap the floor down to a new low at once; let it creep up only slowly
        # so one lucky-low sample cannot peg it too low forever.
        if self._lat_floor is None or raw < self._lat_floor:
            self._lat_floor = raw
        else:
            self._lat_floor += 0.001 * (raw - self._lat_floor)
        if (not self._lat_floor_logged) and self._lat_floor > 250.0:
            self._lat_floor_logged = True
            log.info("[latency] baseline floor ~%.0fms (PC-clock skew or base "
                     "network delay) — reporting EXCESS lag above it", self._lat_floor)

        excess = max(0.0, raw - self._lat_floor)
        if excess <= self.feeds.latency_zero_deadband_ms:
            excess = 0.0

        # Smooth upward spikes, but recover down immediately. This keeps the
        # dashboard honest about real excess lag without leaving a stale latency
        # number hanging around after the feed has returned to the live edge.
        alpha = max(0.0, min(1.0, self.feeds.latency_ewma_alpha))
        if self._lat_ewma is None or excess <= self._lat_ewma:
            self._lat_ewma = excess
        else:
            self._lat_ewma = alpha * excess + (1.0 - alpha) * self._lat_ewma
        self.state.set_latency(self._lat_ewma)

    def _event_time_valid(self, value: Any, feed: str, *,
                          required: bool = False,
                          max_lag: float | None = None) -> bool:
        """Validate exchange wall-clock timestamps without using them as timers."""
        if value in (None, ""):
            if required:
                self._ws_runtime.count(feed, "malformed_frames")
                return False
            return True
        event = epoch_seconds(value)
        lag_limit = (self.feeds.global_flow_max_event_lag_seconds
                     if max_lag is None else max_lag)
        future_limit = self.feeds.global_flow_max_future_skew_seconds
        clock_safe, _detail = clock_status()
        if not clock_safe:
            future_limit = max(future_limit, min(10.0, lag_limit))
        relation = finite_timestamp_relation(
            event, time.time() + get_clock_offset(),
            max_lag=lag_limit, max_future=future_limit)
        if relation == "valid":
            return True
        field = {
            "stale": "stale_frames", "future": "future_frames",
        }.get(relation, "malformed_frames")
        self._ws_runtime.count(feed, field)
        return False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._lag_stop.clear()
        self._lag_task = asyncio.create_task(
            event_loop_lag_monitor(
                self._lag_stop, self.feeds.event_loop_lag_interval),
            name="qpx-event-loop-lag")
        if is_simulate():
            log.info("DataDepartment starting in SYNTHETIC mode")
            self._tasks.append(asyncio.create_task(self._synthetic_feed()))
        else:
            log.info("DataDepartment starting LIVE WebSocket feeds")
            self._tasks.append(asyncio.create_task(self._chainlink_loop()))
            # Binance is BEST-EFFORT: its WS is geo/egress-blocked from US networks
            # (TCP+TLS connect, but the stream never delivers). The bot runs fully
            # on Coinbase (price tape) + Chainlink (BTC value) + Polymarket (book /
            # liquidity), so mark these optional — a blocked Binance then can't trip
            # the DEGRADED alert or spam the logs, and self-heals if egress opens.
            self._tasks.append(asyncio.create_task(
                self._ws_loop("binance",
                              [self.feeds.binance_ws, self.feeds.binance_ws_fallback],
                              self._on_binance_trade, optional=True)))
            self._tasks.append(asyncio.create_task(
                self._ws_loop("binance_depth",
                              [self.feeds.binance_depth_ws, self.feeds.binance_depth_ws_fallback],
                              self._on_binance_depth, optional=True, coalesce=True,
                              stream_kind="snapshot")))
            self._tasks.append(asyncio.create_task(
                self._ws_loop("coinbase", self.feeds.coinbase_ws, self._on_coinbase,
                              subscribe=self._coinbase_sub())))
            if self.feeds.global_flow_enabled:
                # Secondary public feeds are best-effort. The aggregate itself
                # decides whether enough independent venues are fresh to expose a
                # directional feature; a missing venue is never replaced with data.
                self._tasks.extend([
                    asyncio.create_task(self._ws_loop(
                        "okx", [self.feeds.okx_ws, self.feeds.okx_ws_fallback],
                        self._on_okx, subscribe=self._okx_sub(), optional=True,
                        require_data=True, heartbeat="ping",
                        heartbeat_interval=self.feeds.ws_heartbeat_interval)),
                    asyncio.create_task(self._ws_loop(
                        "bybit", self.feeds.bybit_ws, self._on_bybit,
                        subscribe=self._bybit_sub(), optional=True,
                        require_data=True, heartbeat=json.dumps({"op": "ping"}),
                        heartbeat_interval=self.feeds.ws_heartbeat_interval)),
                    asyncio.create_task(self._ws_loop(
                        "kraken", self.feeds.kraken_ws, self._on_kraken,
                        subscribe=self._kraken_sub(), optional=True,
                        require_data=True)),
                    asyncio.create_task(self._ws_loop(
                        "bitfinex", self.feeds.bitfinex_ws, self._on_bitfinex,
                        subscribe=self._bitfinex_sub(), optional=True,
                        require_data=True)),
                    asyncio.create_task(self._ws_loop(
                        "bitstamp", self.feeds.bitstamp_ws, self._on_bitstamp,
                        subscribe=self._bitstamp_sub(), optional=True,
                        require_data=True, control_handler=self._bitstamp_control,
                        read_timeout=self.feeds.ws_quiet_read_timeout)),
                    asyncio.create_task(self._global_flow_health_loop()),
                ])
            self._tasks.append(asyncio.create_task(self._polymarket_loop()))
            if self.cfg.learning.derivatives_enabled:
                self._tasks.append(asyncio.create_task(
                    self._ws_loop("derivatives", self.feeds.binance_futures_ws,
                                  self._on_binance_futures, optional=True)))
                if self.feeds.global_flow_enabled:
                    self._tasks.append(asyncio.create_task(
                        self._ws_loop("deribit", self.feeds.deribit_ws,
                                      self._on_deribit, subscribe=self._deribit_sub(),
                                      optional=True, require_data=True)))
                self._tasks.append(asyncio.create_task(self._open_interest_loop()))

    async def stop(self) -> None:
        self._running = False
        self._lag_stop.set()
        for t in self._tasks:
            t.cancel()
        tasks = [*self._tasks]
        if self._lag_task is not None:
            tasks.append(self._lag_task)
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=max(1.0, float(self.feeds.ws_shutdown_timeout)))
            except asyncio.TimeoutError:
                log.error("[net] bounded shutdown expired; cancelling remaining feed tasks")
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._lag_task = None

    def ws_metrics_snapshot(self) -> dict[str, Any]:
        snapshot = self._ws_runtime.snapshot()
        snapshot["configured"] = {
            "frame_bytes": self.feeds.ws_max_frame_bytes,
            "snapshot_queue": self.feeds.ws_snapshot_queue,
            "trade_queue": self.feeds.ws_trade_queue,
            "critical_queue": self.feeds.ws_critical_queue,
            "compression": bool(self.feeds.ws_compression),
            "proxy_mode": self.feeds.proxy_mode,
        }
        snapshot["global_flow_rejections"] = dict(self.data.global_flow.rejections)
        snapshot["trade_message_loss"] = {
            "estimated_from_sequence_gaps": sum(
                int(state.get("estimated_trade_loss", 0))
                for state in snapshot.get("feeds", {}).values()),
            "transport_loss_without_sequence": "not directly observable",
        }
        return snapshot

    # -- generic resilient WS loop ------------------------------------------
    def _ws_kwargs(self, stream_kind: str = "snapshot") -> dict:
        f = self.feeds
        queues = {
            "snapshot": f.ws_snapshot_queue,
            "trade": f.ws_trade_queue,
            "critical": f.ws_critical_queue,
        }
        max_queue = queues.get(str(stream_kind), f.ws_max_queue)
        return dict(
            open_timeout=f.ws_open_timeout,
            # Disable the library's protocol-level keepalive ping. Under the high
            # message rate (Binance depth@100ms + trades) the pong can miss the
            # ping_timeout window — even while data flows fine — and the lib then
            # kills a healthy socket with ConnectionClosedError(1011, 'keepalive
            # ping timeout'). Our own read-timeout watchdog (ws_read_timeout, and
            # the app-level PING on the Polymarket loop) is the liveness check, so
            # a truly dead/silent feed is still recycled — without the false 1011s.
            ping_interval=None,
            close_timeout=f.ws_close_timeout,
            max_queue=max_queue,
            # Match or tighten websockets 15's audited 1 MiB default. Config
            # validation never permits a larger live attack surface.
            max_size=f.ws_max_frame_bytes,
            # Skip permessage-deflate: BTC trade/depth frames are tiny and arrive
            # at high rate, so per-message decompression adds CPU and event-loop
            # jitter (the p99 latency spikes) for no bandwidth win.
            compression="deflate" if f.ws_compression else None,
            write_limit=f.ws_write_limit,
        )

    async def _recv_live_edge(self, ws, timeout: float, *, coalesce: bool = False,
                              drain_ms: float | None = None,
                              feed: str = "unknown") -> str:
        """Receive one WS message, optionally coalescing queued quote/book frames.

        For feeds where only the freshest state matters (depth/book/Chainlink
        snapshots), spending a couple milliseconds draining already-buffered
        frames is better than replaying stale frames after an event-loop stall.
        Trade tapes keep coalesce=False so volume/order-flow accounting is not
        intentionally thinned.
        """
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        self._observe_ws_queue(ws, feed)
        if not coalesce:
            return raw
        budget_ms = self.feeds.ws_live_edge_drain_ms if drain_ms is None else drain_ms
        deadline = time.monotonic_ns() + int(max(0.0, budget_ms) * 1_000_000)
        coalesced = 0
        while True:
            remaining_ns = deadline - time.monotonic_ns()
            if remaining_ns <= 0:
                if coalesced:
                    self._ws_runtime.count(feed, "snapshots_coalesced", coalesced)
                return raw
            try:
                raw = await asyncio.wait_for(
                    ws.recv(), timeout=min(0.001, remaining_ns / 1e9))
                self._observe_ws_queue(ws, feed)
                coalesced += 1
            except asyncio.TimeoutError:
                if coalesced:
                    self._ws_runtime.count(feed, "snapshots_coalesced", coalesced)
                return raw

    def _observe_ws_queue(self, ws, feed: str) -> None:
        """Expose websockets 15 frame-buffer pressure without private mutation."""
        try:
            assembler = ws.recv_messages
            depth = len(assembler.frames)
            high = assembler.high
            paused = bool(assembler.paused)
        except (AttributeError, TypeError):
            return
        metrics = get_latency_registry()
        metrics.set_gauge(f"feed.{feed}.queue_depth", float(depth))
        if paused or (high is not None and depth >= int(high)):
            self._ws_runtime.count(feed, "queue_pressure_events")

    async def _ws_loop(self, feed: str, url, handler, subscribe: str | None = None,
                       read_timeout: float | None = None, optional: bool = False,
                       coalesce: bool = False, require_data: bool = False,
                       heartbeat: Any = None, heartbeat_interval: float = 20.0,
                       control_handler=None, stream_kind: str = "trade") -> None:
        from http_client import websocket_connect  # local import so synthetic mode needs no dependency

        # `url` may be a single endpoint or a preference-ordered list; we only
        # advance to the next candidate when one fails BEFORE going LIVE (likely
        # unreachable / geo-blocked), and stick with whichever connects.
        #
        # `optional`: a best-effort feed (e.g. Binance, which is WS-blocked from
        # US/egress-restricted networks — TCP+TLS connect but the upgrade/stream
        # never delivers). The bot runs fully on the other feeds (Coinbase tape +
        # Chainlink price + Polymarket book), so an optional feed that's down must
        # NOT inflate the system error_count, trip the DEGRADED alert, or spam the
        # logs. It announces its outage once, then retries quietly on the capped
        # backoff and auto-recovers if egress ever opens.
        urls = [url] if isinstance(url, str) else [u for u in url if u]
        if not urls:
            return
        idx = 0
        rt = read_timeout if read_timeout is not None else self.feeds.ws_read_timeout
        backoff = ReconnectBackoff(
            self.feeds.reconnect_base_delay,
            self.feeds.reconnect_max_delay,
            self.feeds.reconnect_jitter,
            self.feeds.reconnect_recovery_messages)
        while self._running:
            target = urls[idx % len(urls)]
            reached_live = False
            try:
                self.state.set_feed(feed, FeedStatus.CONNECTING)
                self._ws_runtime.connecting(feed, target)
                async with websocket_connect(
                        target, **self._ws_kwargs(stream_kind)) as ws:
                    backoff.connected()
                    if subscribe:
                        await ws.send(subscribe)
                    heartbeat_task = (asyncio.create_task(
                        self._ws_heartbeat(ws, heartbeat, heartbeat_interval),
                        name=f"qpx-{feed}-heartbeat")
                        if heartbeat is not None else None)
                    data_deadline_ns = time.monotonic_ns() + int(rt * 1e9)
                    try:
                        while self._running:
                            remaining = (data_deadline_ns - time.monotonic_ns()) / 1e9
                            if remaining <= 0.0:
                                raise ConnectionError(
                                    f"{feed} delivered no valid data for {rt:.0f}s")
                            raw = await self._recv_guarded(
                                ws, remaining, coalesce=coalesce, feed=feed,
                                heartbeat_task=heartbeat_task)
                            received_ns = time.monotonic_ns()
                            raw = validate_text_frame(
                                raw, self.feeds.ws_max_frame_bytes, feed,
                                self._ws_runtime)
                            if raw is None:
                                continue
                            token = begin_ws_frame(feed, received_ns)
                            try:
                                consumed = (await control_handler(ws, raw)
                                            if control_handler is not None else False)
                                accepted = False if consumed else bool(await handler(raw))
                            finally:
                                end_ws_frame(token)
                            if not accepted:
                                self._ws_runtime.control(feed)
                                continue
                            # ACKs, pongs, malformed frames and other control traffic
                            # never extend this data-health deadline.
                            data_deadline_ns = time.monotonic_ns() + int(rt * 1e9)
                            self._ws_runtime.valid(feed)
                            self.state.set_feed(feed, FeedStatus.LIVE)
                            if not reached_live:
                                reached_live = True
                                get_db_safe_ws(feed, "CONNECT", target)
                            # A TCP/TLS handshake or one lucky frame cannot reset
                            # exponential backoff. Several validated data messages can.
                            backoff.valid_data()
                    finally:
                        if heartbeat_task is not None:
                            heartbeat_task.cancel()
                            await asyncio.gather(heartbeat_task, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.state.set_feed(feed, FeedStatus.DISCONNECTED)
                self._ws_runtime.disconnected(feed)
                get_db_safe_ws(feed, "RECONNECT", repr(exc))
                # Couldn't even get data on this endpoint and we have alternates?
                # It's likely unreachable (geo-block) — fail over to the next one.
                if not reached_live and len(urls) > 1:
                    idx += 1
                    nxt = urls[idx % len(urls)]
                    if optional:
                        log.debug("[%s] endpoint unreachable, failing over -> %s", feed, nxt)
                    else:
                        log.warning("[%s] endpoint unreachable, failing over -> %s", feed, nxt)
                if optional:
                    # Quiet path: no ERROR_DETECTED (keeps error_count / DEGRADED
                    # clean), no reconnect tally. WARN once on the first outage,
                    # then DEBUG while it stays down.
                    if backoff.current <= self.feeds.reconnect_base_delay:
                        log.warning("[%s] optional feed unavailable (%r) — continuing on "
                                    "the other feeds; retrying quietly", feed, exc)
                    else:
                        log.debug("[%s] optional feed still down (%r)", feed, exc)
                else:
                    self.state.note_reconnect()
                    await self.bus.publish(EventType.ERROR_DETECTED, feed=feed, error=repr(exc))
                delay = backoff.next_delay()
                if not optional:
                    log.warning("%s feed error: %r -> reconnect in %.2fs", feed, exc, delay)
                await asyncio.sleep(delay)

    async def _recv_guarded(self, ws, timeout: float, *, coalesce: bool,
                            feed: str, heartbeat_task: asyncio.Task | None):
        """Wait for a frame while also surfacing heartbeat-task failures."""
        receive = asyncio.create_task(
            self._recv_live_edge(
                ws, timeout, coalesce=coalesce, feed=feed),
            name=f"qpx-{feed}-recv")
        try:
            waiters = {receive}
            if heartbeat_task is not None:
                waiters.add(heartbeat_task)
            done, _ = await asyncio.wait(
                waiters, timeout=max(0.001, timeout),
                return_when=asyncio.FIRST_COMPLETED)
            if receive in done:
                return receive.result()
            if heartbeat_task is not None and heartbeat_task in done:
                if heartbeat_task.cancelled():
                    raise ConnectionError(f"{feed} heartbeat task was cancelled")
                exc = heartbeat_task.exception()
                if exc is not None:
                    raise ConnectionError(f"{feed} heartbeat failed") from exc
                raise ConnectionError(f"{feed} heartbeat task stopped")
            raise ConnectionError(f"{feed} delivered no valid data for {timeout:.1f}s")
        finally:
            # If the owning feed loop is cancelled while asyncio.wait() is
            # pending, this child would otherwise outlive it and later report
            # "Task exception was never retrieved" on a normal WS close.
            if not receive.done():
                receive.cancel()
            await asyncio.gather(receive, return_exceptions=True)

    async def _ws_heartbeat(self, ws, payload: Any, interval: float) -> None:
        """Send venue-required application heartbeats without thinning trades."""
        while self._running:
            await asyncio.sleep(max(5.0, float(interval)))
            message = payload() if callable(payload) else payload
            await ws.send(message)

    async def _global_flow_health_loop(self) -> None:
        """Expose data freshness, not merely socket state, to the dashboard."""
        while self._running:
            try:
                for venue, status in self.data.global_flow.health().items():
                    # A quiet trade tape must not overwrite a fresh dedicated
                    # Coinbase/Binance ticker as STALE. Flow still excludes it.
                    if venue in {"binance", "coinbase"}:
                        continue
                    if not status.get("enabled") or status.get("age_seconds") is None:
                        continue
                    feed_name = "derivatives" if venue == "binance_futures" else venue
                    if status.get("fresh"):
                        self.state.set_feed(feed_name, FeedStatus.LIVE)
                    elif self.state.feed_status(feed_name) == FeedStatus.LIVE:
                        self.state.set_feed(feed_name, FeedStatus.STALE)
            except Exception as exc:  # freshness reporting must not stop ingestion
                log.debug("[global-flow] health refresh skipped: %r", exc)
            await asyncio.sleep(1.0)

    async def _capture(self, source: str, event_type: str, payload: Any,
                       event_ms: Any = None) -> None:
        """Publish normalized telemetry; the subscriber only enqueues it."""
        event_ts = None
        try:
            event_ts = float(event_ms)
            if event_ts > 1_000_000_000_000:
                event_ts /= 1000.0
        except (TypeError, ValueError):
            event_ts = None
        if event_ts is not None and not math.isfinite(event_ts):
            event_ts = None
        await self.bus.publish(
            EventType.DATA_CAPTURE, source=source, event_type=event_type,
            payload=payload, event_ts=event_ts,
            received_ts=time.time() + get_clock_offset())

    # -- normalized global BTC taker flow ------------------------------------
    def _okx_sub(self) -> str:
        return json.dumps({"id": "qpx-flow", "op": "subscribe", "args": [{
            "channel": "trades", "instId": self.feeds.okx_symbol,
        }]})

    def _bybit_sub(self) -> str:
        return json.dumps({"op": "subscribe", "args": [
            f"publicTrade.{self.feeds.bybit_symbol}",
        ]})

    def _kraken_sub(self) -> str:
        return json.dumps({"method": "subscribe", "params": {
            "channel": "trade", "symbol": [self.feeds.kraken_symbol],
            "snapshot": False,
        }})

    def _bitfinex_sub(self) -> str:
        return json.dumps({"event": "subscribe", "channel": "trades",
                           "symbol": self.feeds.bitfinex_symbol})

    def _bitstamp_sub(self) -> str:
        return json.dumps({"event": "bts:subscribe", "data": {
            "channel": self.feeds.bitstamp_channel,
        }})

    def _deribit_sub(self) -> str:
        return json.dumps({"jsonrpc": "2.0", "id": 73,
                           "method": "public/subscribe", "params": {
                               "channels": [
                                   f"trades.{self.feeds.deribit_instrument}.raw"
                               ]
                           }})

    async def _ingest_global(self, source: str, raw: str, parser) -> bool:
        try:
            trades = parser(raw)
        except (TypeError, ValueError, KeyError, AttributeError, IndexError,
                OverflowError, json.JSONDecodeError) as exc:
            log.debug("[%s] malformed global-flow frame: %r", source, exc)
            return False
        if not trades:
            return False
        mark_normalized()
        accepted = 0
        for trade in trades:
            if trade.market_type == "perp":
                ok = self.data.add_perp_trade(
                    trade.price, trade.qty_btc, trade.side, venue=trade.venue,
                    event_ts=trade.event_ts, trade_id=trade.trade_id)
            else:
                ok = self.data.add_venue_trade(trade)
            accepted += int(bool(ok))
        if not accepted:
            return False
        mark_shared_state_updated()
        latest_event = max((trade.event_ts or 0.0) for trade in trades) or None
        if latest_event is not None:
            self._record_latency(latest_event * 1000.0)
        try:
            payload = _decode_json(raw)
        except (TypeError, ValueError):
            payload = raw
        await self._capture(source, "trade", payload,
                            latest_event * 1000.0 if latest_event else None)
        return True

    async def _on_okx(self, raw: str) -> bool:
        return await self._ingest_global("okx_spot", raw, parse_okx_trades)

    async def _on_bybit(self, raw: str) -> bool:
        return await self._ingest_global("bybit_spot", raw, parse_bybit_trades)

    async def _on_kraken(self, raw: str) -> bool:
        return await self._ingest_global("kraken_spot", raw, parse_kraken_trades)

    async def _on_bitfinex(self, raw: str) -> bool:
        try:
            payload = _decode_json(raw)
        except (TypeError, ValueError):
            return False
        if (isinstance(payload, dict) and payload.get("event") == "subscribed"
                and payload.get("channel") == "trades"):
            try:
                self._bitfinex_trade_channel = int(payload["chanId"])
            except (KeyError, TypeError, ValueError):
                self._bitfinex_trade_channel = None
            return False
        return await self._ingest_global(
            "bitfinex_spot", raw,
            lambda message: parse_bitfinex_trades(
                message, self._bitfinex_trade_channel))

    async def _bitstamp_control(self, ws, raw: str) -> bool:
        """Pusher requires a matching pong for its application-level ping."""
        try:
            payload = _decode_json(raw)
        except (TypeError, ValueError):
            return False
        event = payload.get("event") if isinstance(payload, dict) else None
        if event == "pusher:ping":
            await ws.send(json.dumps({"event": "pusher:pong", "data": {}}))
            return True
        if event == "pusher:error":
            raise ConnectionError(f"Bitstamp Pusher error: {payload.get('data')!r}")
        return event in {"bts:subscription_succeeded", "pusher:pong"}

    async def _on_bitstamp(self, raw: str) -> bool:
        return await self._ingest_global("bitstamp_spot", raw, parse_bitstamp_trades)

    async def _on_deribit(self, raw: str) -> bool:
        return await self._ingest_global("deribit_perp", raw, parse_deribit_trades)

    # -- Binance -------------------------------------------------------------
    async def _on_binance_trade(self, raw: str) -> bool:
        try:
            msg = _decode_json(raw)
            price = float(msg["p"]); qty = float(msg["q"])
            side = "sell" if msg.get("m") else "buy"   # m=buyer is maker -> sell aggressor
        except (ValueError, TypeError, KeyError) as exc:
            # bad/partial/non-trade frame: skip this message, do NOT reconnect
            log.debug("[binance] skipped malformed trade msg: %r", exc)
            return False
        event_time = msg.get("T") or msg.get("E")
        if not self._event_time_valid(event_time, "binance", required=True):
            return False
        sequence = msg.get("t")
        previous_sequence = self._binance_trade_sequence.last
        sequence_relation, missing = "missing", 0
        if sequence not in (None, ""):
            sequence_relation, missing = self._binance_trade_sequence.check(sequence)
            if sequence_relation == "duplicate":
                self._ws_runtime.count("binance", "duplicate_frames")
                return False
            if sequence_relation == "out_of_order":
                self._ws_runtime.count("binance", "out_of_order_frames")
                return False
            if sequence_relation == "invalid":
                self._ws_runtime.count("binance", "malformed_frames")
                return False
        mark_normalized()
        self._record_latency(msg.get("E"))   # exchange event time (ms)
        gaps_before = self.data.gap_count
        accepted = self.data.add_trade(
            price, qty, side, event_ts=event_time,
            trade_id=msg.get("t"))
        if not accepted:
            self._binance_trade_sequence.last = previous_sequence
            get_db_safe_ws("binance", "GAP", f"rejected invalid tick {price}")
            return False
        if sequence_relation == "gap":
            self._ws_runtime.count("binance", "sequence_gaps")
            self._ws_runtime.count("binance", "estimated_trade_loss", missing)
        mark_shared_state_updated()
        if self.data.gap_count > gaps_before:
            # Trade sparsity, not a feed fault: record it for the dashboard but do NOT
            # publish ERROR_DETECTED. A quiet market must not inflate error_count or
            # trip the monitor's DEGRADED threshold. Real silence is handled by the
            # ws_read_timeout watchdog and stale_feed_seconds.
            get_db_safe_ws("binance", "GAP", f"{self.data.last_gap_seconds:.1f}s tick gap")
        await self.bus.publish(EventType.TICK_RECEIVED, price=price, source="binance")
        await self._capture("binance_spot", "trade", msg, msg.get("E"))
        return True

    async def _on_binance_depth(self, raw: str) -> bool:
        try:
            msg = _decode_json(raw)
            if not isinstance(msg, dict):
                return False
            bids, asks = msg.get("bids", []), msg.get("asks", [])
        except (ValueError, TypeError) as exc:
            log.debug("[binance] skipped malformed depth msg: %r", exc)
            return False
        if not self._event_time_valid(msg.get("E"), "binance_depth"):
            return False
        sequence = msg.get("lastUpdateId")
        previous_sequence = self._binance_depth_sequence.last
        sequence_relation = "missing"
        if sequence not in (None, ""):
            sequence_relation, _ = self._binance_depth_sequence.check(sequence)
            if sequence_relation == "duplicate":
                self._ws_runtime.count("binance_depth", "duplicate_frames")
                return False
            if sequence_relation == "out_of_order":
                self._ws_runtime.count("binance_depth", "out_of_order_frames")
                return False
            if sequence_relation == "invalid":
                self._ws_runtime.count("binance_depth", "malformed_frames")
                return False
        mark_normalized()
        if not self.data.set_book(bids, asks):
            self._binance_depth_sequence.last = previous_sequence
            log.debug("[binance] skipped invalid/crossed depth snapshot")
            return False
        if sequence_relation == "gap":
            # This endpoint sends complete depth20 snapshots, so a skipped update
            # is observable but doesn't require delta resynchronization.
            self._ws_runtime.count("binance_depth", "sequence_gaps")
        mark_shared_state_updated()
        await self.bus.publish(EventType.ORDERBOOK_UPDATED, source="binance")
        await self._capture("binance_spot", "depth", msg, msg.get("E"))
        return True

    # -- Coinbase ------------------------------------------------------------
    def _coinbase_sub(self) -> str:
        # ticker = price + top-of-book; matches = the live trade tape (sized,
        # with aggressor side) that powers order-flow / volume / delta / VWAP.
        return json.dumps({
            "type": "subscribe",
            "product_ids": [self.feeds.coinbase_product],
            "channels": ["ticker", "matches", "heartbeat"],
        })

    async def _on_coinbase(self, raw: str) -> bool:
        try:
            msg = _decode_json(raw)
        except (ValueError, TypeError) as exc:
            log.debug("[coinbase] skipped malformed msg: %r", exc)
            return False
        if not isinstance(msg, dict):
            return False
        mtype = msg.get("type")
        if mtype == "heartbeat":
            self._record_latency(_iso_to_ms(msg.get("time")))
            return False
        if mtype in ("match", "last_match"):
            # Coinbase `side` is the MAKER side; the aggressor (taker) is the
            # opposite — normalize to aggressor side to match the Binance tape
            # (where side already denotes the aggressor).
            try:
                price = float(msg["price"]); size = float(msg["size"])
            except (TypeError, ValueError, KeyError):
                return False
            maker = msg.get("side")
            aggressor = "buy" if maker == "sell" else "sell" if maker == "buy" else None
            if aggressor is None:
                return False
            event_ms = _iso_to_ms(msg.get("time"))
            if not self._event_time_valid(
                    event_ms, "coinbase", required=True):
                return False
            sequence = msg.get("trade_id")
            previous_sequence = self._coinbase_trade_sequence.last
            sequence_relation, missing = "missing", 0
            if sequence not in (None, ""):
                sequence_relation, missing = self._coinbase_trade_sequence.check(sequence)
                if sequence_relation == "duplicate":
                    self._ws_runtime.count("coinbase", "duplicate_frames")
                    return False
                if sequence_relation == "out_of_order":
                    self._ws_runtime.count("coinbase", "out_of_order_frames")
                    return False
                if sequence_relation == "invalid":
                    self._ws_runtime.count("coinbase", "malformed_frames")
                    return False
            mark_normalized()
            accepted = self.data.add_cb_trade(
                price, size, aggressor, event_ts=event_ms,
                trade_id=sequence)
            if not accepted:
                self._coinbase_trade_sequence.last = previous_sequence
                return False
            if sequence_relation == "gap":
                self._ws_runtime.count("coinbase", "sequence_gaps")
                self._ws_runtime.count(
                    "coinbase", "estimated_trade_loss", missing)
            mark_shared_state_updated()
            self._record_latency(event_ms)   # exchange event time
            await self._capture("coinbase", "match", msg, event_ms)
            return True
        if mtype == "ticker" and "price" in msg:
            try:
                price = float(msg["price"])
            except (ValueError, TypeError):
                log.debug("[coinbase] bad price field: %s", msg.get("price"))
                return False
            event_ms = _iso_to_ms(msg.get("time"))
            if not self._event_time_valid(
                    event_ms, "coinbase", required=True):
                return False
            mark_normalized()
            if not self.data.add_cb_price(price):
                return False
            # capture top-of-book for the cross-exchange signal, when present
            bid, ask = msg.get("best_bid"), msg.get("best_ask")
            if bid not in (None, "") and ask not in (None, ""):
                try:
                    self.data.add_cb_quote(float(bid), float(ask))
                except (ValueError, TypeError):
                    pass
            mark_shared_state_updated()
            self._record_latency(event_ms)   # exchange event time
            await self._capture("coinbase", "ticker", msg, event_ms)
            return True
        return False

    # -- Binance USD-M derivatives (optional, read-only) ---------------------
    async def _on_binance_futures(self, raw: str) -> bool:
        try:
            envelope = _decode_json(raw)
            msg = envelope.get("data", envelope) if isinstance(envelope, dict) else {}
            if not isinstance(msg, dict):
                return False
            event_type = str(msg.get("e") or "")
        except (ValueError, TypeError):
            return False
        if event_type not in {"markPriceUpdate", "aggTrade", "forceOrder"}:
            return False
        event_time = msg.get("T") or msg.get("E")
        if not self._event_time_valid(
                event_time, "derivatives", required=True):
            return False
        if event_type == "markPriceUpdate":
            try:
                mark = float(msg["p"])
                index = float(msg["i"])
                funding = float(msg.get("r") or 0.0)
            except (KeyError, TypeError, ValueError):
                return False
            if (not math.isfinite(mark) or mark <= 0.0
                    or not math.isfinite(index) or index <= 0.0
                    or not math.isfinite(funding)):
                return False
            mark_normalized()
            self.data.perp_mark_price = mark
            self.data.perp_index_price = index
            self.data.funding_rate = funding
            kind = "mark_price"
        elif event_type == "aggTrade":
            try:
                price, qty = float(msg["p"]), float(msg["q"])
            except (KeyError, TypeError, ValueError):
                return False
            side = "sell" if msg.get("m") else "buy"
            sequence = msg.get("a")
            previous_sequence = self._binance_futures_trade_sequence.last
            sequence_relation, missing = "missing", 0
            if sequence not in (None, ""):
                sequence_relation, missing = (
                    self._binance_futures_trade_sequence.check(sequence))
                if sequence_relation == "duplicate":
                    self._ws_runtime.count("derivatives", "duplicate_frames")
                    return False
                if sequence_relation == "out_of_order":
                    self._ws_runtime.count("derivatives", "out_of_order_frames")
                    return False
                if sequence_relation == "invalid":
                    self._ws_runtime.count("derivatives", "malformed_frames")
                    return False
            mark_normalized()
            if not self.data.add_perp_trade(
                price, qty, side, venue="binance_futures",
                    event_ts=event_time, trade_id=sequence):
                self._binance_futures_trade_sequence.last = previous_sequence
                return False
            if sequence_relation == "gap":
                self._ws_runtime.count("derivatives", "sequence_gaps")
                self._ws_runtime.count(
                    "derivatives", "estimated_trade_loss", missing)
            kind = "aggregate_trade"
        elif event_type == "forceOrder":
            order = msg.get("o") or {}
            if not isinstance(order, dict):
                return False
            try:
                price = float(order.get("ap") or order.get("p") or 0.0)
                qty = float(order.get("z") or order.get("q") or 0.0)
            except (TypeError, ValueError):
                return False
            # A forced BUY liquidates a short; forced SELL liquidates a long.
            mark_normalized()
            if not self.data.add_liquidation(
                    price, qty, str(order.get("S") or "").lower()):
                return False
            kind = "liquidation"
        mark_shared_state_updated()
        await self._capture("binance_futures", kind, msg, msg.get("E"))
        return True

    async def _open_interest_loop(self) -> None:
        from http_client import aiohttp_session

        interval = max(2.0, float(self.cfg.learning.open_interest_poll_seconds))
        url = f"{self.feeds.binance_futures_rest}/fapi/v1/openInterest"
        while self._running:
            try:
                async with aiohttp_session() as session:
                    async with session.get(
                            url, params={"symbol": "BTCUSDT"}, timeout=8) as response:
                        payload = await response.json()
                        if response.status >= 400:
                            raise RuntimeError(f"HTTP {response.status}")
                value = float(payload["openInterest"])
                self.data.add_open_interest(value)
                await self._capture("binance_futures", "open_interest", payload, None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # optional feature; never degrades core health
                log.debug("[derivatives] open-interest poll skipped: %r", exc)
            await asyncio.sleep(interval)

    # -- Chainlink via Polymarket -------------------------------------------
    async def _chainlink_loop(self) -> None:
        """Follow Polymarket's live Chainlink BTC/USD feed for BTC 5m markets."""
        from http_client import websocket_connect

        backoff = ReconnectBackoff(
            self.feeds.reconnect_base_delay, self.feeds.reconnect_max_delay,
            self.feeds.reconnect_jitter,
            self.feeds.reconnect_recovery_messages)
        subscription = self._chainlink_live_subscription()
        while self._running:
            try:
                self.state.set_feed("chainlink", FeedStatus.CONNECTING)
                self._ws_runtime.connecting(
                    "chainlink", self.feeds.polymarket_live_ws)
                async with websocket_connect(self.feeds.polymarket_live_ws,
                                             **self._ws_kwargs("snapshot")) as ws:
                    backoff.connected()
                    await ws.send(subscription)
                    get_db_safe_ws("chainlink", "CONNECT", self.feeds.polymarket_live_ws)
                    data_deadline_ns = time.monotonic_ns() + int(
                        self.feeds.ws_read_timeout * 1e9)
                    while self._running:
                        t0 = time.monotonic_ns()
                        try:
                            raw = await self._recv_live_edge(
                                ws, 2.0, coalesce=True, feed="chainlink")
                        except asyncio.TimeoutError:
                            if time.monotonic_ns() >= data_deadline_ns:
                                raise ConnectionError(
                                    "chainlink delivered no valid price before watchdog")
                            # The live-data service returns a fresh snapshot on
                            # subscription refresh. This keeps us aligned with
                            # Polymarket even if the server is not pushing ticks.
                            await ws.send(subscription)
                            continue
                        received_ns = time.monotonic_ns()
                        raw = validate_text_frame(
                            raw, self.feeds.ws_max_frame_bytes, "chainlink",
                            self._ws_runtime)
                        if raw is None:
                            continue
                        token = begin_ws_frame("chainlink", received_ns)
                        try:
                            parsed = self._chainlink_price_from_live_message(raw)
                            if parsed is None:
                                self._ws_runtime.control("chainlink")
                                continue
                            price, event_ms = parsed
                            if not self._event_time_valid(
                                    event_ms, "chainlink",
                                    max_lag=max(self.feeds.ws_read_timeout,
                                                self.feeds.stale_feed_seconds)):
                                continue
                            mark_normalized()
                            if self.data.add_chainlink_price(price):
                                mark_shared_state_updated()
                                data_deadline_ns = time.monotonic_ns() + int(
                                    self.feeds.ws_read_timeout * 1e9)
                                self._ws_runtime.valid("chainlink")
                                self.state.set_feed("chainlink", FeedStatus.LIVE)
                                self._record_latency(event_ms)
                                if event_ms is None:
                                    self.state.set_latency(
                                        (time.monotonic_ns() - t0) / 1_000_000.0)
                                backoff.valid_data()
                                await self.bus.publish(
                                    EventType.TICK_RECEIVED, price=price,
                                    source="chainlink")
                                await self._capture(
                                    "chainlink", "price", {"price": price}, event_ms)
                        finally:
                            end_ws_frame(token)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._ws_runtime.disconnected("chainlink")
                fallback = await self._poll_chainlink_candle_once()
                fallback_live = False
                if fallback is not None and self.data.add_chainlink_price(fallback):
                    fallback_live = True
                    self.state.set_feed("chainlink", FeedStatus.LIVE)
                    await self.bus.publish(
                        EventType.TICK_RECEIVED, price=fallback, source="chainlink")
                    await self._capture(
                        "chainlink", "candle_fallback", {"price": fallback}, None)
                # The socket is down, but a validated fresh REST candle still
                # provides usable Chainlink data. Do not immediately overwrite
                # that LIVE data-health state with a transport-health state.
                if not fallback_live:
                    self.state.set_feed("chainlink", FeedStatus.DISCONNECTED)
                self.state.note_reconnect()
                get_db_safe_ws("chainlink", "RECONNECT", repr(exc))
                delay = backoff.next_delay()
                log.warning("chainlink feed error: %r -> reconnect in %.1fs", exc, delay)
                await self.bus.publish(EventType.ERROR_DETECTED, feed="chainlink",
                                       error=repr(exc))
                await asyncio.sleep(delay)

    @staticmethod
    def _chainlink_live_subscription() -> str:
        return json.dumps({
            "action": "subscribe",
            "subscriptions": [{
                "topic": "crypto_prices_chainlink",
                "type": "*",
                "filters": json.dumps({"symbol": "btc/usd"}),
            }],
        })

    @staticmethod
    def _chainlink_price_from_live_message(raw: str) -> Optional[tuple[float, Optional[float]]]:
        if not raw or not str(raw).strip():
            return None
        try:
            msg = _decode_json(raw)
        except (TypeError, ValueError):
            return None
        if not isinstance(msg, dict):
            return None
        payload = msg.get("payload")
        if not isinstance(payload, dict):
            return None

        point = payload
        data = payload.get("data")
        if isinstance(data, list):
            point = {}
            for item in reversed(data):
                if isinstance(item, dict) and item.get("value") not in (None, ""):
                    point = item
                    break
        if not point:
            return None

        symbol = str(payload.get("symbol") or point.get("symbol") or "").lower()
        if symbol and symbol not in ("btc", "btc/usd"):
            return None

        value = point.get("value")
        if value in (None, ""):
            value = point.get("price")
        if value in (None, ""):
            return None
        try:
            price = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(price) or price <= 0.0:
            return None

        event_ms = point.get("timestamp")
        if event_ms in (None, ""):
            event_ms = point.get("time")
        try:
            event_ms_float = float(event_ms) if event_ms not in (None, "") else None
        except (TypeError, ValueError):
            event_ms_float = None
        if event_ms_float is not None and not math.isfinite(event_ms_float):
            event_ms_float = None
        if event_ms_float is not None and event_ms_float < 1_000_000_000_000:
            event_ms_float *= 1000.0
        return price, event_ms_float

    async def _poll_chainlink_candle_once(self) -> Optional[float]:
        """Emergency fallback: latest candle close, less fresh than live data."""
        from http_client import aiohttp_session

        url = f"{self.feeds.polymarket_site_rest}/api/chainlink-candles"
        params = {"symbol": "BTC", "interval": "5m", "limit": "30"}
        try:
            async with aiohttp_session() as s:
                async with s.get(url, params=params, timeout=10) as r:
                    payload = await r.json()
                    if r.status >= 400:
                        return None
            return self._chainlink_price_from_candles(payload)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _chainlink_price_from_candles(payload: dict) -> Optional[float]:
        candles = payload.get("candles") if isinstance(payload, dict) else None
        if not isinstance(candles, list) or not candles:
            return None
        for c in reversed(candles):
            if not isinstance(c, dict):
                continue
            val = c.get("close")
            if val not in (None, ""):
                try:
                    price = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(price) and price > 0.0:
                    return price
        return None

    # -- Polymarket ----------------------------------------------------------
    async def _polymarket_loop(self) -> None:
        from http_client import websocket_connect
        rt = self.feeds.ws_pm_read_timeout
        backoff = ReconnectBackoff(
            self.feeds.reconnect_base_delay, self.feeds.reconnect_max_delay,
            self.feeds.reconnect_jitter,
            self.feeds.reconnect_recovery_messages)
        parked_since_ns: Optional[int] = None
        parked_reported = False
        while self._running:
            if not self._pm_tokens:
                self.state.set_feed("polymarket", FeedStatus.WAITING)
                # A few seconds here is the ordinary gap between one market
                # expiring and the next being activated, so staying quiet is
                # correct. Only a park that outlives a whole market window is
                # a real fault, and that one must not be silent.
                now_ns = time.monotonic_ns()
                if parked_since_ns is None:
                    parked_since_ns = now_ns
                    parked_reported = False
                parked_seconds = (now_ns - parked_since_ns) / 1e9
                if parked_seconds >= self.cfg.cycle.market_seconds and not parked_reported:
                    parked_reported = True
                    log.error(
                        "[polymarket] parked with no CLOB token ids for %.0fs "
                        "— longer than one market window; there is no book, so "
                        "no entry is possible", parked_seconds)
                await asyncio.sleep(1.0)
                continue
            parked_since_ns = None
            parked_reported = False
            subscribed = self._pm_tokens          # tokens this connection is bound to
            try:
                self.state.set_feed("polymarket", FeedStatus.CONNECTING)
                self._ws_runtime.connecting(
                    "polymarket", self.feeds.polymarket_ws)
                async with websocket_connect(self.feeds.polymarket_ws,
                                             **self._ws_kwargs("critical")) as ws:
                    backoff.connected()
                    up_t, down_t = subscribed
                    # Never carry a pre-reconnect base into a new incremental
                    # stream. The first delta is ignored until each token receives
                    # an authoritative full book snapshot.
                    self.data.pm_up_book = OrderBook()
                    self.data.pm_down_book = OrderBook()
                    self.data.last_pm_book_ts = {"UP": 0.0, "DOWN": 0.0}
                    self.data.last_pm_book_monotonic = {"UP": 0.0, "DOWN": 0.0}
                    self._reset_pm_book_base()
                    await ws.send(json.dumps({
                        "assets_ids": [up_t, down_t],
                        "type": "market",
                        "custom_feature_enabled": True,
                        # Polymarket documents this as defaulting to true, but
                        # requesting it explicitly avoids edge/server-version
                        # ambiguity during the order-book bootstrap.
                        "initial_dump": True,
                    }))
                    data_deadline_ns = time.monotonic_ns() + int(rt * 1e9)
                    reached_live = False
                    # The market channel requires a client PING every 10 seconds,
                    # even while book messages are flowing. Sending it only after
                    # a quiet read lets an active socket get closed by the server.
                    ping_interval_ns = int(
                        self.feeds.ws_pm_heartbeat_interval * 1e9)
                    next_ping_ns = time.monotonic_ns() + ping_interval_ns
                    while self._running:
                        # Reconnect promptly when the scheduler rotates to a new
                        # market, instead of waiting for the old book to go silent.
                        if self._pm_tokens != subscribed:
                            log.info("[polymarket] market rotated -> resubscribing")
                            break
                        now_ns = time.monotonic_ns()
                        if now_ns >= next_ping_ns:
                            await ws.send("PING")
                            next_ping_ns = now_ns + ping_interval_ns
                        receive_timeout = min(
                            (data_deadline_ns - now_ns) / 1e9,
                            max(0.001, (next_ping_ns - now_ns) / 1e9),
                        )
                        try:
                            raw = await self._recv_live_edge(
                                ws, receive_timeout,
                                coalesce=False, feed="polymarket")
                        except asyncio.TimeoutError:
                            if time.monotonic_ns() >= data_deadline_ns:
                                raise ConnectionError(
                                    f"polymarket delivered no valid market data for {rt:.0f}s")
                            continue
                        received_ns = time.monotonic_ns()
                        raw = validate_text_frame(
                            raw, self.feeds.ws_max_frame_bytes, "polymarket",
                            self._ws_runtime)
                        if raw is None:
                            continue
                        if raw.strip().upper() == "PONG":
                            self._ws_runtime.control("polymarket")
                            continue
                        token = begin_ws_frame("polymarket", received_ns)
                        try:
                            accepted = self._parse_pm(raw)
                            if accepted:
                                await self._capture_pm_frame(
                                    raw, self._last_pm_decoded)
                        finally:
                            end_ws_frame(token)
                        if self._pm_resync_required:
                            raise ConnectionError(
                                "polymarket order-book sequence lost; requesting fresh snapshots")
                        if not accepted:
                            self._ws_runtime.control("polymarket")
                            continue
                        data_deadline_ns = time.monotonic_ns() + int(rt * 1e9)
                        self._ws_runtime.valid("polymarket")
                        self.state.set_feed("polymarket", FeedStatus.LIVE)
                        if not reached_live:
                            reached_live = True
                            get_db_safe_ws(
                                "polymarket", "CONNECT", self.feeds.polymarket_ws)
                        backoff.valid_data()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.data.pm_book_synchronized = False
                market = self.state.current_market()
                if (not self._pm_tokens) or (market is not None and market.is_expired()):
                    self.clear_pm_tokens()
                    backoff = ReconnectBackoff(
                        self.feeds.reconnect_base_delay,
                        self.feeds.reconnect_max_delay,
                        self.feeds.reconnect_jitter,
                        self.feeds.reconnect_recovery_messages)
                    await asyncio.sleep(0.5)
                    continue
                self.state.set_feed("polymarket", FeedStatus.DISCONNECTED)
                self._ws_runtime.disconnected("polymarket")
                self.state.note_reconnect()
                get_db_safe_ws("polymarket", "RECONNECT", repr(exc))
                delay = backoff.next_delay()
                log.warning("polymarket feed error: %r -> reconnect in %.1fs", exc, delay)
                await self.bus.publish(EventType.ERROR_DETECTED, feed="polymarket", error=repr(exc))
                await asyncio.sleep(delay)

    async def _capture_pm_frame(self, raw: str, payload: Any = None) -> None:
        if payload is None:
            try:
                payload = _decode_json(raw)
            except (TypeError, ValueError):
                return
        first = payload[0] if isinstance(payload, list) and payload else payload
        event_ms = first.get("timestamp") if isinstance(first, dict) else None
        kind = (first.get("event_type") or first.get("type") or "frame"
                if isinstance(first, dict) else "frame")
        await self._capture("polymarket_market", str(kind), payload, event_ms)

    def _parse_pm(self, raw: str) -> bool:
        self._last_pm_decoded = None
        try:
            msg = _decode_json(raw)
        except (TypeError, ValueError):
            return False
        if not isinstance(msg, (dict, list)):
            self._ws_runtime.count("polymarket", "malformed_frames")
            return False
        self._last_pm_decoded = msg
        events = msg if isinstance(msg, list) else [msg]
        if not self._pm_tokens:
            return False
        digest = hashlib.blake2s(
            raw.encode("utf-8"), digest_size=8).digest()
        if digest in self._pm_frame_hash_set:
            self._ws_runtime.count("polymarket", "duplicate_frames")
            return False
        if len(self._pm_frame_hashes) >= self._pm_frame_hashes.maxlen:
            self._pm_frame_hash_set.discard(self._pm_frame_hashes.popleft())
        self._pm_frame_hashes.append(digest)
        self._pm_frame_hash_set.add(digest)
        mark_normalized()
        up_t, down_t = self._pm_tokens
        accepted = False
        receipt = time.time() + get_clock_offset()
        for ev in events:
            if not isinstance(ev, dict):
                self._ws_runtime.count("polymarket", "malformed_frames")
                continue
            event_type = str(ev.get("event_type") or ev.get("type") or "").lower()
            event_stamp = ev.get("timestamp")
            if event_stamp not in (None, ""):
                normalized_stamp = epoch_seconds(event_stamp)
                future_limit = self.feeds.global_flow_max_future_skew_seconds
                clock_safe, _detail = clock_status()
                if not clock_safe:
                    future_limit = max(future_limit, min(
                        10.0, self.feeds.global_flow_max_event_lag_seconds))
                relation = finite_timestamp_relation(
                    normalized_stamp, receipt,
                    max_lag=max(self.feeds.global_flow_max_event_lag_seconds,
                                self.feeds.stale_feed_seconds),
                    max_future=future_limit)
                if relation == "stale":
                    self._ws_runtime.count("polymarket", "stale_frames")
                    continue
                if relation == "future":
                    self._ws_runtime.count("polymarket", "future_frames")
                    continue
                if relation == "invalid":
                    self._ws_runtime.count("polymarket", "malformed_frames")
                    continue

            # Official incremental shape: the asset id lives inside each entry,
            # not at the event top level. Ignoring this event froze the local
            # book at its initial snapshot while live prices continued moving.
            if event_type == "price_change" or isinstance(ev.get("price_changes"), list):
                changes = ev.get("price_changes")
                if not isinstance(changes, list):
                    self._pm_resync_required = True
                    self.data.pm_book_synchronized = False
                    self._ws_runtime.count("polymarket", "sequence_gaps")
                    continue
                for change in changes:
                    if not isinstance(change, dict):
                        self._pm_resync_required = True
                        self.data.pm_book_synchronized = False
                        self._ws_runtime.count("polymarket", "sequence_gaps")
                        continue
                    aid = str(change.get("asset_id") or "")
                    if aid not in (up_t, down_t):
                        continue
                    if aid not in self._pm_snapshot_ready:
                        # The live edge can race an incremental update ahead of
                        # the requested initial dump. There is no local base to
                        # mutate yet, but the subsequent full snapshot
                        # supersedes this delta, so reconnecting here can trap
                        # the client in an endless delta-first reconnect loop.
                        # Ignore only the pre-snapshot delta; post-snapshot
                        # validation below remains fail-closed.
                        continue
                    side = "UP" if aid == up_t else "DOWN"
                    try:
                        book_side = str(change.get("side") or "").upper()
                        level_price = float(change["price"])
                        level_size = float(change["size"])
                        if (book_side not in {"BUY", "SELL"}
                                or not math.isfinite(level_price)
                                or not 0.0 < level_price < 1.0
                                or not math.isfinite(level_size) or level_size < 0.0):
                            raise ValueError("invalid level")
                        if not self.data.update_pm_level(
                                side, book_side, level_price, level_size,
                                best_bid=change.get("best_bid"),
                                best_ask=change.get("best_ask")):
                            raise ValueError("invalid/crossed incremental book")
                    except (TypeError, ValueError, KeyError):
                        self._ws_runtime.count("polymarket", "malformed_frames")
                        # Missing a valid incremental update makes the local L2
                        # state unknowable. Reconnect for fresh full snapshots.
                        self._pm_resync_required = True
                        self.data.pm_book_synchronized = False
                        self._ws_runtime.count("polymarket", "sequence_gaps")
                        continue
                    accepted = True
                    self._set_pm_quote_from_book(side)
                    # Some servers include authoritative best quotes even if a
                    # previous incremental frame was missed.
                    self._set_pm_quote(
                        side, change.get("best_bid"), change.get("best_ask"))
                continue

            aid = ev.get("asset_id")
            if aid not in (up_t, down_t):
                continue
            side = "UP" if aid == up_t else "DOWN"
            if event_type == "best_bid_ask":
                accepted = self._set_pm_quote(
                    side, ev.get("best_bid"), ev.get("best_ask")) or accepted
                continue
            # capture book depth for the liquidity guard, if this is a book event
            if ev.get("event_type") == "book" or ("bids" in ev and "asks" in ev):
                if not isinstance(ev.get("bids"), list) or not isinstance(ev.get("asks"), list):
                    self._ws_runtime.count("polymarket", "malformed_frames")
                    self._pm_resync_required = True
                    self.data.pm_book_synchronized = False
                    continue
                if not self.data.set_pm_book(
                        side, ev.get("bids") or [], ev.get("asks") or []):
                    self._ws_runtime.count("polymarket", "malformed_frames")
                    self._pm_resync_required = True
                    self.data.pm_book_synchronized = False
                    continue
                self._pm_snapshot_ready.add(str(aid))
                # A snapshot later in the SAME frame must not re-assert
                # synchronization after an earlier event in that frame demanded
                # a resync. The caller only raises (and reconnects) after an
                # `await`, so a re-asserted flag is observable by a decision
                # taken in that window. Synchronization is restored solely by
                # `_reset_pm_book_base()` on the fresh connection.
                self.data.pm_book_synchronized = (
                    not self._pm_resync_required
                    and {str(up_t), str(down_t)}.issubset(
                        self._pm_snapshot_ready))
                self._set_pm_quote_from_book(side)
                accepted = True
            price = self._pm_price_from_event(ev)
            if price is None:
                continue
            if event_type in {"last_trade_price", "last_trade", "trade"}:
                try:
                    size = float(ev.get("size") or 0.0)
                except (TypeError, ValueError):
                    size = 0.0
                aggressor = str(ev.get("side") or "BUY").lower()
                accepted = self.data.add_pm_trade(
                    side, price, size, aggressor) or accepted
            accepted = self._set_pm_price(side, price) or accepted
        if accepted:
            mark_shared_state_updated()
        return accepted

    def _set_pm_quote_from_book(self, side: str) -> bool:
        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        return self._set_pm_quote(side, book.best_bid, book.best_ask)

    def _set_pm_quote(self, side: str, bid, ask) -> bool:
        if side not in {"UP", "DOWN"}:
            return False
        try:
            b = float(bid) if bid not in (None, "") else None
            a = float(ask) if ask not in (None, "") else None
        except (TypeError, ValueError):
            return False
        if b is not None and (not math.isfinite(b) or not 0.0 < b < 1.0):
            b = None
        if a is not None and (not math.isfinite(a) or not 0.0 < a < 1.0):
            a = None
        if b is not None and a is not None:
            if b > a:
                get_latency_registry().increment("crossed_pm_quotes_rejected")
                return False
            return self._set_pm_price(side, (b + a) / 2.0)
        elif b is not None:
            return self._set_pm_price(side, b)
        elif a is not None:
            return self._set_pm_price(side, a)
        return False

    def _set_pm_price(self, side: str, price: float) -> bool:
        if side not in {"UP", "DOWN"}:
            return False
        try:
            price = float(price)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(price) or not 0.0 < price < 1.0:
            return False
        price = min(max(price, 0.001), 0.999)
        if side == "UP":
            self.data.pm_up_price = round(price, 4)
            if not self.data.pm_down_is_real:
                self.data.pm_down_price = round(1 - price, 4)
        else:
            self.data.pm_down_price = round(price, 4)
            self.data.pm_down_is_real = True
            if self.data.pm_up_price is None:
                self.data.pm_up_price = round(1 - price, 4)
        return True

    @staticmethod
    def _pm_price_from_event(ev: dict) -> Optional[float]:
        """Extract an UP probability from any CLOB market-channel message shape:
        last_trade_price/price_change carry an explicit price; a `book` snapshot
        gives best-bid/best-ask whose mid is the fair price."""
        for key in ("price", "last_trade_price"):
            v = ev.get(key)
            if v not in (None, ""):
                try:
                    price = float(v)
                except (TypeError, ValueError):
                    pass
                else:
                    if math.isfinite(price) and 0.0 < price < 1.0:
                        return price
        if ev.get("event_type") == "book" or ("bids" in ev and "asks" in ev):
            def _best(side: str, pick):
                out = []
                levels = ev.get(side)
                if not isinstance(levels, (list, tuple)):
                    return None
                for lvl in levels:
                    try:
                        price = float(lvl["price"] if isinstance(lvl, dict) else lvl[0])
                    except (TypeError, ValueError, KeyError, IndexError):
                        continue
                    if math.isfinite(price) and 0.0 < price < 1.0:
                        out.append(price)
                return pick(out) if out else None
            bid = _best("bids", max)
            ask = _best("asks", min)
            if bid is not None and ask is not None:
                return (bid + ask) / 2.0
            return bid if bid is not None else ask
        return None

    # -- Synthetic feed ------------------------------------------------------
    def _synthetic_bridge_p(self, price: float,
                            per_second_vol: float = 0.0019) -> float:
        """Fair UP probability for the active synthetic market.

        Driftless log-price random walk: P(end above the price-to-beat) is the
        normal CDF of the current displacement scaled by the remaining
        volatility.  This is the same quantity the quant's bridge estimates, so
        the synthetic venue prices the contract at fair value rather than
        leaving the displacement on the table.
        """
        try:
            from state_manager import get_state

            market = get_state().market
            price_to_beat = float(market.price_to_beat)
            remaining = float(market.seconds_remaining())
        except Exception:  # noqa: BLE001 - no active market yet
            return 0.5
        if not (math.isfinite(price) and math.isfinite(price_to_beat)
                and price > 0.0 and price_to_beat > 0.0):
            return 0.5
        if remaining <= 0.0:
            return 0.99 if price > price_to_beat else 0.01
        sigma = per_second_vol * math.sqrt(remaining)
        if not (math.isfinite(sigma) and sigma > 0.0):
            return 0.5
        z = math.log(price / price_to_beat) / sigma
        p_up = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        return min(0.98, max(0.02, p_up))

    async def _synthetic_feed(self) -> None:
        """Realistic random walk so the pipeline runs without network."""
        price = 68000.0 + random.uniform(-500, 500)
        drift = random.uniform(-0.00002, 0.00002)
        vol = 0.0006
        pm_up = 0.5
        for f in ("binance", "coinbase", "chainlink", "polymarket"):
            self.state.set_feed(f, FeedStatus.LIVE)
        self.state.set_latency(random.uniform(8, 25))
        while self._running:
            shock = random.gauss(drift, vol)
            price *= (1 + shock)
            qty = abs(random.gauss(0.05, 0.04))
            side = "buy" if shock >= 0 else "sell"
            self.data.add_trade(round(price, 2), round(qty, 5), side)
            cb_mid = round(price + random.uniform(-2, 2), 2)
            self.data.add_cb_price(cb_mid)
            self.data.add_cb_quote(round(cb_mid - 0.5, 2), round(cb_mid + 0.5, 2))
            # synthetic book around mid
            spread = max(0.5, abs(random.gauss(1.0, 0.4)))
            bids = [(round(price - spread * (i + 1), 2), abs(random.gauss(0.4, 0.2))) for i in range(10)]
            asks = [(round(price + spread * (i + 1), 2), abs(random.gauss(0.4, 0.2))) for i in range(10)]
            self.data.set_book(bids, asks)
            # Synthetic Polymarket price: quote the Brownian-bridge probability
            # for the ACTIVE market instead of mean-reverting to 0.5. A book
            # that ignores displacement sells $0.88 of expected value for $0.53
            # and makes every simulated PnL unfalsifiable. Priced against the
            # same bridge the model trades on, a simulated edge has to come
            # from the model rather than from a naive venue.
            pm_up = self._synthetic_bridge_p(price)
            self.data.set_pm(round(pm_up, 3), round(1 - pm_up, 3))
            # synthetic PM books leaning with the crowd price, so the pm_flow
            # signal (UP-book vs DOWN-book pressure) is exercised end-to-end.
            up_lean, dn_lean = pm_up, 1 - pm_up
            self.data.set_pm_book(
                "UP", [{"price": round(pm_up - 0.01, 3), "size": 200 * up_lean}],
                [{"price": round(pm_up + 0.01, 3), "size": 200 * dn_lean}])
            self.data.set_pm_book(
                "DOWN", [{"price": round(dn_lean - 0.01, 3), "size": 200 * dn_lean}],
                [{"price": round(dn_lean + 0.01, 3), "size": 200 * up_lean}])
            await self.bus.publish(EventType.TICK_RECEIVED, price=price, source="synthetic")
            await asyncio.sleep(0.1)


def get_db_safe_ws(feed: str, event: str, detail: str) -> None:
    """Record a WS health event without importing the DB at module top."""
    try:
        from database import get_db
        get_db().record_ws_event(feed, event, detail[:200])
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    import tempfile
    os.environ["QPX_SIMULATE"] = "1"
    # Throwaway DB so the self-test never writes to the live trading DB.
    os.environ.setdefault("QPX_DB_PATH", os.path.join(tempfile.gettempdir(), "qpx_selftest.db"))

    async def _demo() -> None:
        dept = DataDepartment()
        await dept.start()
        await asyncio.sleep(2)
        print("current price:", round(dept.data.current_price() or 0, 2))
        print("book mid:", round(dept.data.book.mid or 0, 2),
              "imbalance:", round(dept.data.book.imbalance(), 3))
        print("trade flow (1s) buy/sell:", dept.data.trade_flow(1.0))
        print("tick velocity:", dept.data.tick_velocity())
        await dept.stop()

    asyncio.run(_demo())
