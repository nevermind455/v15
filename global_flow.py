"""Normalized, stale-aware BTC order-flow aggregation across public venues.

Every adapter emits the same unit and direction:

* ``qty_btc`` is base-currency BTC, including inverse perpetuals;
* ``side`` is the aggressor/taker side (``buy`` or ``sell``);
* ``event_ts`` is exchange time in epoch seconds; and
* ``received_ts`` is local receipt time, retained separately for freshness/lag.

The aggregate deliberately does not sum raw exchange volume into the directional
signal.  Reported volume is not equally trustworthy across venues and would let
one venue dominate.  Instead, each venue contributes its own taker imbalance,
weighted by a bounded reliability weight, freshness, latency and activity score.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Iterable, Mapping, Optional

from latency_metrics import mark_json_decoded, mark_malformed_frame


DEFAULT_SPOT_WEIGHTS: dict[str, float] = {
    "binance": 1.00,
    "coinbase": 0.90,
    "okx": 0.95,
    "bybit": 0.95,
    "kraken": 0.80,
    "bitfinex": 0.75,
    "bitstamp": 0.70,
}

DEFAULT_PERP_WEIGHTS: dict[str, float] = {
    "binance_futures": 1.00,
    "deribit": 0.90,
}


def parse_weights(raw: str | None, defaults: Mapping[str, float]) -> dict[str, float]:
    """Parse ``venue=weight`` CSV while retaining safe defaults on bad input."""
    result = {str(k).lower(): max(0.0, float(v)) for k, v in defaults.items()}
    if not raw:
        return result
    for part in str(raw).split(","):
        if "=" not in part:
            continue
        name, value = part.split("=", 1)
        try:
            weight = float(value.strip())
        except (TypeError, ValueError):
            continue
        if math.isfinite(weight) and weight >= 0:
            result[name.strip().lower()] = weight
    return result


def epoch_seconds(value: Any) -> Optional[float]:
    """Normalize seconds, milliseconds, microseconds, or ISO-8601 to seconds."""
    if value in (None, ""):
        return None
    if isinstance(value, str) and any(ch in value for ch in ("-", "T", "Z")):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError):
            return None
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return None
    magnitude = abs(ts)
    if magnitude >= 1e15:       # microseconds
        ts /= 1_000_000.0
    elif magnitude >= 1e12:     # milliseconds
        ts /= 1_000.0
    return ts if math.isfinite(ts) and ts > 0 else None


@dataclass(frozen=True)
class ParsedTrade:
    venue: str
    market_type: str
    price: float
    qty_btc: float
    side: str
    event_ts: Optional[float] = None
    trade_id: str = ""


@dataclass(frozen=True)
class NormalizedTrade:
    venue: str
    market_type: str
    event_ts: float
    received_ts: float
    received_monotonic: float
    price: float
    qty_btc: float
    side: str
    trade_id: str = ""

    @property
    def latency_ms(self) -> float:
        return max(0.0, (self.received_ts - self.event_ts) * 1000.0)


@dataclass(frozen=True)
class VenueFlow:
    venue: str
    buy_btc: float
    sell_btc: float
    imbalance: float
    volume_btc: float
    weight: float
    effective_weight: float
    age_seconds: float
    latency_ms: float
    last_price: float


@dataclass(frozen=True)
class GlobalFlowSnapshot:
    market_type: str
    window_seconds: float
    buy_btc: float = 0.0
    sell_btc: float = 0.0
    imbalance: float = 0.0
    breadth: float = 0.0
    nominal_coverage: float = 0.0
    coverage: float = 0.0
    concentration: float = 1.0
    dispersion_bps: float = 0.0
    active_venues: tuple[str, ...] = ()
    trusted: bool = False
    venues: Mapping[str, VenueFlow] = field(default_factory=dict)

    @property
    def signal(self) -> float:
        """Directional value exposed to a trading model; neutral when untrusted."""
        return self.imbalance if self.trusted else 0.0

    @property
    def buyer_pressure(self) -> float:
        return 0.5 * (1.0 + self.signal)

    @property
    def seller_pressure(self) -> float:
        return 0.5 * (1.0 - self.signal)


class GlobalFlowBook:
    """Bounded normalized tapes and robust per-venue flow aggregation."""

    def __init__(
        self,
        *,
        maxlen: int = 4000,
        spot_weights: Optional[Mapping[str, float]] = None,
        perp_weights: Optional[Mapping[str, float]] = None,
        stale_seconds: float = 3.0,
        max_event_lag_seconds: float = 10.0,
        max_future_skew_seconds: float = 2.0,
        max_price_deviation: float = 0.03,
        min_spot_venues: int = 3,
        min_perp_venues: int = 2,
        min_coverage: float = 0.35,
        latency_half_life_ms: float = 1000.0,
    ) -> None:
        self.maxlen = max(100, int(maxlen))
        self.weights = {
            "spot": dict(spot_weights or DEFAULT_SPOT_WEIGHTS),
            "perp": dict(perp_weights or DEFAULT_PERP_WEIGHTS),
        }
        self.stale_seconds = max(0.25, _finite(stale_seconds, 3.0))
        self.max_event_lag_seconds = max(1.0, _finite(max_event_lag_seconds, 10.0))
        self.max_future_skew_seconds = max(0.0, _finite(max_future_skew_seconds, 2.0))
        self.max_price_deviation = min(max(_finite(max_price_deviation, 0.03), 0.001), 0.25)
        self.min_venues = {
            "spot": max(1, int(min_spot_venues)),
            "perp": max(1, int(min_perp_venues)),
        }
        self.min_coverage = min(max(_finite(min_coverage, 0.35), 0.0), 1.0)
        self.latency_half_life_ms = max(10.0, _finite(latency_half_life_ms, 1000.0))
        self.tapes: dict[str, dict[str, Deque[NormalizedTrade]]] = {
            "spot": {}, "perp": {},
        }
        self.last_receipt: dict[tuple[str, str], float] = {}
        self.last_receipt_monotonic: dict[tuple[str, str], float] = {}
        self.last_price: dict[tuple[str, str], float] = {}
        self._seen_ids: dict[tuple[str, str], set[str]] = {}
        self._seen_order: dict[tuple[str, str], Deque[str]] = {}
        self._seen_limit = max(2000, self.maxlen * 2)
        self.rejections: dict[str, int] = {}

    def _reject(self, reason: str) -> bool:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        return False

    def add_trade(
        self,
        venue: str,
        price: float,
        qty_btc: float,
        side: str,
        *,
        market_type: str = "spot",
        event_ts: Any = None,
        trade_id: Any = None,
        received_ts: Optional[float] = None,
        received_monotonic: Optional[float] = None,
    ) -> bool:
        venue = str(venue).strip().lower()
        market_type = str(market_type).strip().lower()
        side = str(side).strip().lower()
        if market_type not in self.tapes or venue not in self.weights[market_type]:
            return self._reject("unknown_venue")
        try:
            price, qty_btc = float(price), float(qty_btc)
        except (TypeError, ValueError):
            return self._reject("non_numeric")
        if (not math.isfinite(price) or not math.isfinite(qty_btc)
                or price <= 0 or qty_btc <= 0 or side not in {"buy", "sell"}):
            return self._reject("invalid_trade")

        try:
            receipt = float(received_ts if received_ts is not None else time.time())
        except (TypeError, ValueError):
            return self._reject("invalid_timestamp")
        if not math.isfinite(receipt) or receipt <= 0:
            return self._reject("invalid_timestamp")
        try:
            receipt_monotonic = float(
                received_monotonic if received_monotonic is not None
                else time.monotonic())
        except (TypeError, ValueError):
            return self._reject("invalid_timestamp")
        if not math.isfinite(receipt_monotonic) or receipt_monotonic < 0:
            return self._reject("invalid_timestamp")
        if event_ts not in (None, ""):
            event = epoch_seconds(event_ts)
            if event is None:
                return self._reject("invalid_timestamp")
        else:
            event = receipt
        if event > receipt + self.max_future_skew_seconds:
            return self._reject("future_timestamp")
        if receipt - event > self.max_event_lag_seconds:
            return self._reject("stale_event")

        peer_prices = self.venue_prices(
            market_type, monotonic_now=receipt_monotonic)
        peer_prices.pop(venue, None)
        # Do not let the very first connected venue poison bootstrap consensus:
        # require two independent peers before enforcing the price outlier gate.
        if len(peer_prices) >= 2:
            ref = _weighted_median(
                (value, self.weights[market_type].get(name, 0.0))
                for name, value in peer_prices.items())
            if ref and abs(price / ref - 1.0) > self.max_price_deviation:
                return self._reject("price_outlier")

        identifier = "" if trade_id in (None, "") else str(trade_id)
        dedupe_key = (market_type, venue)
        if identifier:
            seen = self._seen_ids.setdefault(dedupe_key, set())
            if identifier in seen:
                return self._reject("duplicate")
            order = self._seen_order.setdefault(dedupe_key, deque())
            if len(order) >= self._seen_limit:
                seen.discard(order.popleft())
            order.append(identifier)
            seen.add(identifier)

        trade = NormalizedTrade(
            venue=venue, market_type=market_type, event_ts=event,
            received_ts=receipt, received_monotonic=receipt_monotonic,
            price=price, qty_btc=qty_btc,
            side=side, trade_id=identifier,
        )
        tape = self.tapes[market_type].setdefault(
            venue, deque(maxlen=self.maxlen))
        tape.append(trade)
        self.last_receipt[dedupe_key] = receipt
        self.last_receipt_monotonic[dedupe_key] = receipt_monotonic
        self.last_price[dedupe_key] = price
        return True

    def monotonic_age(self, market_type: str, venue: str | None = None) -> Optional[float]:
        stamps = [stamp for (kind, name), stamp in self.last_receipt_monotonic.items()
                  if kind == market_type and (venue is None or name == venue)
                  and self.weights.get(kind, {}).get(name, 0.0) > 0]
        if not stamps:
            return None
        age = time.monotonic() - max(stamps)
        return age if math.isfinite(age) and age >= 0.0 else None

    def _receipt_age(self, key: tuple[str, str], *,
                     wall_now: float | None,
                     monotonic_now: float | None) -> float | None:
        """Use wall time only for explicit offline/replay clocks."""
        if wall_now is not None:
            receipt = self.last_receipt.get(key)
            return wall_now - receipt if receipt is not None else None
        if monotonic_now is None:
            return None
        receipt = self.last_receipt_monotonic.get(key)
        return monotonic_now - receipt if receipt is not None else None

    def combined_tape(self, market_type: str = "spot", *, now: Optional[float] = None,
                      max_age: Optional[float] = None,
                      fresh_only: bool = True) -> list[tuple[float, float, float, str]]:
        market_type = market_type.lower()
        wall_now = float(now) if now is not None else None
        monotonic_now = time.monotonic() if now is None else None
        cutoff = ((wall_now - float(max_age))
                  if wall_now is not None and max_age is not None else -math.inf)
        monotonic_cutoff = ((monotonic_now - float(max_age))
                            if monotonic_now is not None and max_age is not None
                            else -math.inf)
        rows = []
        for venue, tape in self.tapes.get(market_type, {}).items():
            if self.weights.get(market_type, {}).get(venue, 0.0) <= 0:
                continue
            age = self._receipt_age(
                (market_type, venue), wall_now=wall_now,
                monotonic_now=monotonic_now)
            if fresh_only and not (
                    age is not None and 0 <= age <= self.stale_seconds):
                continue
            rows.extend((trade.event_ts, trade.price, trade.qty_btc, trade.side)
                        for trade in tape
                        if (trade.event_ts >= cutoff if wall_now is not None
                            else trade.received_monotonic >= monotonic_cutoff))
        rows.sort(key=lambda item: item[0])
        return rows

    def reference_price(self, market_type: str = "spot", *, now: Optional[float] = None,
                        monotonic_now: Optional[float] = None,
                        exclude: Optional[str] = None) -> Optional[float]:
        wall_now = float(now) if now is not None else None
        mono_now = (float(monotonic_now) if monotonic_now is not None
                    else time.monotonic() if now is None else None)
        rows = []
        for (kind, venue), price in self.last_price.items():
            if kind != market_type or venue == exclude:
                continue
            if self.weights.get(kind, {}).get(venue, 0.0) <= 0:
                continue
            age = self._receipt_age(
                (kind, venue), wall_now=wall_now, monotonic_now=mono_now)
            if (age is not None and 0 <= age <= self.stale_seconds
                    and price > 0):
                rows.append((float(price), max(0.0, self.weights[kind].get(venue, 0.0))))
        return _weighted_median(rows)

    def venue_prices(self, market_type: str = "spot", *, now: Optional[float] = None,
                     monotonic_now: Optional[float] = None) -> dict[str, float]:
        wall_now = float(now) if now is not None else None
        mono_now = (float(monotonic_now) if monotonic_now is not None
                    else time.monotonic() if now is None else None)
        result: dict[str, float] = {}
        for (kind, venue), price in self.last_price.items():
            if (kind != market_type
                    or self.weights.get(kind, {}).get(venue, 0.0) <= 0):
                continue
            age = self._receipt_age(
                (kind, venue), wall_now=wall_now, monotonic_now=mono_now)
            if age is not None and 0 <= age <= self.stale_seconds:
                result[venue] = price
        return result

    def snapshot(self, seconds: float, market_type: str = "spot",
                 *, now: Optional[float] = None) -> GlobalFlowSnapshot:
        market_type = market_type.lower()
        wall_now = float(now) if now is not None else None
        monotonic_now = time.monotonic() if now is None else None
        window = max(0.05, float(seconds))
        cutoff = wall_now - window if wall_now is not None else -math.inf
        monotonic_cutoff = (monotonic_now - window
                            if monotonic_now is not None else -math.inf)
        base: dict[str, dict[str, Any]] = {}
        for venue, tape in self.tapes.get(market_type, {}).items():
            if self.weights.get(market_type, {}).get(venue, 0.0) <= 0:
                continue
            age = self._receipt_age(
                (market_type, venue), wall_now=wall_now,
                monotonic_now=monotonic_now)
            if age is None or age < 0 or age > self.stale_seconds:
                continue
            rows = [trade for trade in tape
                    if (trade.event_ts >= cutoff if wall_now is not None
                        else trade.received_monotonic >= monotonic_cutoff)]
            if not rows:
                continue
            buy = sum(row.qty_btc for row in rows if row.side == "buy")
            sell = sum(row.qty_btc for row in rows if row.side == "sell")
            volume = buy + sell
            if volume <= 0:
                continue
            latencies = [row.latency_ms for row in rows]
            base[venue] = {
                "buy": buy, "sell": sell, "volume": volume,
                "imbalance": (buy - sell) / volume,
                "age": age,
                "latency": statistics.median(latencies) if latencies else 0.0,
                "price": rows[-1].price,
            }

        if not base:
            return GlobalFlowSnapshot(market_type=market_type, window_seconds=window)

        median_volume = statistics.median(row["volume"] for row in base.values())
        venue_rows: dict[str, VenueFlow] = {}
        weighted_sum = weight_sum = breadth_sum = breadth_weight = 0.0
        total_buy = total_sell = 0.0
        prices: list[tuple[float, float]] = []
        for venue, row in base.items():
            static = max(0.0, float(self.weights[market_type].get(venue, 0.0)))
            freshness = math.exp(-row["age"] / self.stale_seconds)
            latency_quality = math.exp(-row["latency"] / self.latency_half_life_ms)
            # Low-activity venues receive less influence; high reported volume is
            # capped at the cross-venue median so it cannot buy unlimited weight.
            relative = row["volume"] / max(median_volume, 1e-12)
            activity = 0.25 + 0.75 * math.sqrt(min(max(relative, 0.0), 1.0))
            effective = static * freshness * latency_quality * activity
            total_buy += row["buy"]
            total_sell += row["sell"]
            weighted_sum += effective * row["imbalance"]
            weight_sum += effective
            breadth_sum += static * (1.0 if row["imbalance"] > 0 else -1.0 if row["imbalance"] < 0 else 0.0)
            breadth_weight += static
            prices.append((row["price"], effective))
            venue_rows[venue] = VenueFlow(
                venue=venue, buy_btc=row["buy"], sell_btc=row["sell"],
                imbalance=row["imbalance"], volume_btc=row["volume"],
                weight=static, effective_weight=effective,
                age_seconds=row["age"], latency_ms=row["latency"],
                last_price=row["price"],
            )

        configured_weight = sum(max(0.0, float(value))
                                for value in self.weights[market_type].values())
        active_weight = sum(item.weight for item in venue_rows.values())
        nominal_coverage = (active_weight / configured_weight
                            if configured_weight else 0.0)
        # Coverage used by the trust gate is quality-adjusted: a connected but
        # old/high-latency/near-idle venue cannot satisfy quorum at full weight.
        coverage = weight_sum / configured_weight if configured_weight else 0.0
        imbalance = weighted_sum / weight_sum if weight_sum else 0.0
        breadth = breadth_sum / breadth_weight if breadth_weight else 0.0
        volumes = [item.volume_btc for item in venue_rows.values()]
        volume_total = sum(volumes)
        concentration = (sum((value / volume_total) ** 2 for value in volumes)
                         if volume_total else 1.0)
        dispersion = _weighted_dispersion_bps(prices)
        active = tuple(sorted(venue_rows))
        trusted = (len(active) >= self.min_venues[market_type]
                   and coverage + 1e-12 >= self.min_coverage
                   and weight_sum > 0)
        return GlobalFlowSnapshot(
            market_type=market_type, window_seconds=window,
            buy_btc=total_buy, sell_btc=total_sell,
            imbalance=max(-1.0, min(1.0, imbalance)),
            breadth=max(-1.0, min(1.0, breadth)),
            nominal_coverage=max(0.0, min(1.0, nominal_coverage)),
            coverage=max(0.0, min(1.0, coverage)),
            concentration=max(0.0, min(1.0, concentration)),
            dispersion_bps=max(0.0, dispersion),
            active_venues=active, trusted=trusted, venues=venue_rows,
        )

    def health(self, *, now: Optional[float] = None) -> dict[str, dict[str, Any]]:
        wall_now = float(now) if now is not None else None
        monotonic_now = time.monotonic() if now is None else None
        result: dict[str, dict[str, Any]] = {}
        for market_type, weights in self.weights.items():
            for venue, weight in weights.items():
                age = self._receipt_age(
                    (market_type, venue), wall_now=wall_now,
                    monotonic_now=monotonic_now)
                result[venue] = {
                    "market_type": market_type,
                    "enabled": weight > 0,
                    "fresh": age is not None and 0 <= age <= self.stale_seconds,
                    "age_seconds": age,
                    "last_price": self.last_price.get((market_type, venue)),
                    "weight": weight,
                }
        return result


def _finite(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _weighted_median(rows: Iterable[tuple[float, float]]) -> Optional[float]:
    values = sorted((float(value), max(0.0, float(weight)))
                    for value, weight in rows if value > 0 and weight > 0)
    if not values:
        return None
    half = sum(weight for _, weight in values) / 2.0
    running = 0.0
    for value, weight in values:
        running += weight
        if running >= half:
            return value
    return values[-1][0]


def _weighted_dispersion_bps(rows: Iterable[tuple[float, float]]) -> float:
    values = [(float(value), max(0.0, float(weight))) for value, weight in rows
              if value > 0 and weight > 0]
    total = sum(weight for _, weight in values)
    if len(values) < 2 or total <= 0:
        return 0.0
    mean = sum(value * weight for value, weight in values) / total
    variance = sum(weight * (value - mean) ** 2 for value, weight in values) / total
    return math.sqrt(max(variance, 0.0)) / mean * 10_000.0 if mean else 0.0


def _payload(raw: str | bytes | Mapping[str, Any] | list) -> Any:
    if isinstance(raw, (str, bytes, bytearray)):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            mark_malformed_frame()
            return None
        mark_json_decoded()
        return payload
    return raw


def _trade_side(value: Any) -> Optional[str]:
    side = str(value or "").strip().lower()
    return side if side in {"buy", "sell"} else None


def parse_okx_trades(raw: Any) -> list[ParsedTrade]:
    msg = _payload(raw)
    arg = msg.get("arg") if isinstance(msg, dict) else None
    if not isinstance(arg, dict) or arg.get("channel") != "trades":
        return []
    data = msg.get("data")
    if not isinstance(data, list):
        return []
    output = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            side = _trade_side(item["side"])
            event = epoch_seconds(item.get("ts"))
            if side is None or event is None:
                continue
            output.append(ParsedTrade(
                "okx", "spot", float(item["px"]), float(item["sz"]),
                side, event,
                str(item.get("tradeId") or ""),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return output


def parse_bybit_trades(raw: Any) -> list[ParsedTrade]:
    msg = _payload(raw)
    if not isinstance(msg, dict) or not str(msg.get("topic") or "").startswith("publicTrade."):
        return []
    data = msg.get("data")
    if not isinstance(data, list):
        return []
    output = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if bool(item.get("BT")):  # negotiated block trades are not public-book pressure
            continue
        try:
            side = _trade_side(item["S"])
            event = epoch_seconds(item.get("T") or msg.get("ts"))
            if side is None or event is None:
                continue
            output.append(ParsedTrade(
                "bybit", "spot", float(item["p"]), float(item["v"]),
                side, event,
                str(item.get("i") or ""),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return output


def parse_kraken_trades(raw: Any) -> list[ParsedTrade]:
    msg = _payload(raw)
    # A requested snapshot is disabled, but reject one explicitly if an endpoint
    # supplies it so historical trades never contaminate a live flow window.
    if (not isinstance(msg, dict) or msg.get("channel") != "trade"
            or msg.get("type") != "update"):
        return []
    data = msg.get("data")
    if not isinstance(data, list):
        return []
    output = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            side = _trade_side(item["side"])
            event = epoch_seconds(item.get("timestamp"))
            if side is None or event is None:
                continue
            output.append(ParsedTrade(
                "kraken", "spot", float(item["price"]), float(item["qty"]),
                side, event,
                str(item.get("trade_id") or ""),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return output


def parse_bitfinex_trades(raw: Any, channel_id: Optional[int]) -> list[ParsedTrade]:
    msg = _payload(raw)
    if not isinstance(msg, list) or len(msg) < 3 or channel_id is None:
        return []
    if msg[0] != channel_id or msg[1] != "te":
        return []  # skip heartbeats, snapshots, and duplicate "tu" updates
    trade = msg[2]
    try:
        trade_id, mts, amount, price = trade[:4]
        amount = float(amount)
        event = epoch_seconds(mts)
        if amount == 0 or event is None:
            return []
        return [ParsedTrade(
            "bitfinex", "spot", float(price), abs(amount),
            "buy" if amount > 0 else "sell", event, str(trade_id),
        )]
    except (TypeError, ValueError, IndexError):
        return []


def parse_bitstamp_trades(raw: Any) -> list[ParsedTrade]:
    msg = _payload(raw)
    if not isinstance(msg, dict) or msg.get("event") != "trade":
        return []
    item = msg.get("data") or {}
    if isinstance(item, str):
        try:
            item = json.loads(item)
        except (TypeError, ValueError):
            return []
    if not isinstance(item, dict):
        return []
    try:
        # Bitstamp public side/type convention: 0=buy, 1=sell.
        side_value = str(item.get("type", item.get("side"))).lower()
        if side_value in {"0", "buy"}:
            side = "buy"
        elif side_value in {"1", "sell"}:
            side = "sell"
        else:
            return []
        event = epoch_seconds(item.get("microtimestamp") or item.get("timestamp"))
        if event is None:
            return []
        return [ParsedTrade(
            "bitstamp", "spot", float(item["price"]), float(item["amount"]),
            side, event, str(item.get("id") or ""),
        )]
    except (KeyError, TypeError, ValueError):
        return []


def parse_deribit_trades(raw: Any) -> list[ParsedTrade]:
    msg = _payload(raw)
    if not isinstance(msg, dict) or msg.get("method") != "subscription":
        return []
    params = msg.get("params") or {}
    if not isinstance(params, dict):
        return []
    if not str(params.get("channel") or "").startswith("trades.BTC-PERPETUAL."):
        return []
    data = params.get("data")
    if not isinstance(data, list):
        return []
    output = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if item.get("block_trade_id"):
            continue
        try:
            price = float(item["price"])
            amount_usd = float(item["amount"])
            side = _trade_side(item["direction"])
            event = epoch_seconds(item.get("timestamp"))
            if price <= 0 or amount_usd <= 0 or side is None or event is None:
                continue
            # BTC-PERPETUAL is inverse: Deribit reports amount in USD, therefore
            # BTC-equivalent base size is USD amount divided by execution price.
            qty_btc = amount_usd / price
            output.append(ParsedTrade(
                "deribit", "perp", price, qty_btc,
                side, event,
                str(item.get("trade_id") or item.get("trade_seq") or ""),
            ))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    return output
