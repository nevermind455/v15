"""Point-in-time feature construction and leakage-safe dataset export.

Live inference and offline training call the same ``build_live_features``
function.  This prevents the common research/production mismatch where a
backtest quietly uses fields that were unavailable when the order was placed.

The offline builder joins per-second prediction samples only to *official*
settlements and actual order attempts.  It keeps market ids intact so the
walk-forward validator can purge every row from the same five-minute market
across train/test boundaries.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from config import DB_PATH, PROJECT_ROOT, get_config
from decision_snapshot import (
    decision_books_valid,
    decision_side,
    quality_limits_from_config,
    sample_quality_valid,
    snapshot_precedes_sample,
)
from probability_model import FEATURE_NAMES, HORIZON_TARGET_SECONDS, horizon_bucket


def _safe_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_ask_levels(value: Any) -> Optional[list[list[float]]]:
    """Return a validated ascending ``[[price, shares], ...]`` ask ladder."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    if not isinstance(value, (list, tuple)) or not value:
        return None
    output: list[list[float]] = []
    previous = 0.0
    for level in value:
        if not isinstance(level, (list, tuple)) or len(level) < 2:
            return None
        price, shares = _safe_float(level[0]), _safe_float(level[1])
        if (price is None or shares is None or not 0.0 < price < 1.0
                or shares <= 0.0 or price + 1e-12 < previous):
            return None
        output.append([price, shares])
        previous = price
    return output


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _latest_series_value(series: Iterable[tuple], now: float) -> Optional[float]:
    latest: Optional[tuple[float, float]] = None
    for row in series:
        if not isinstance(row, (tuple, list)) or len(row) < 2:
            continue
        ts, value = _safe_float(row[0]), _safe_float(row[1])
        if ts is None or value is None or value <= 0.0 or ts > now:
            continue
        if latest is None or ts > latest[0]:
            latest = (ts, value)
    return latest[1] if latest is not None else None


def _book_metrics(book: Any) -> dict[str, Optional[float]]:
    bids = list(getattr(book, "bids", []) or [])
    asks = list(getattr(book, "asks", []) or [])
    bid = bids[0][0] if bids else None
    ask = asks[0][0] if asks else None
    mid = (bid + ask) / 2.0 if bid is not None and ask is not None else None
    spread = ask - bid if bid is not None and ask is not None else None
    bid_size = bids[0][1] if bids else 0.0
    ask_size = asks[0][1] if asks else 0.0
    micro = ((ask * bid_size + bid * ask_size) / (bid_size + ask_size)
             if bid is not None and ask is not None and bid_size + ask_size > 0 else mid)

    def imbalance(depth: int) -> Optional[float]:
        bv = sum(size for _, size in bids[:depth])
        av = sum(size for _, size in asks[:depth])
        return (bv - av) / (bv + av) if bv + av > 0 else None

    def slope() -> Optional[float]:
        if mid is None or not bids or not asks:
            return None
        weighted_distance = weighted_size = 0.0
        for price, size in bids[:10] + asks[:10]:
            weighted_distance += abs(price - mid) * size
            weighted_size += size
        return weighted_distance / weighted_size if weighted_size > 0 else None

    sizes = [size for _, size in bids[:10] + asks[:10] if size > 0]
    wall = max(sizes) / sum(sizes) if sizes and sum(sizes) > 0 else None
    return {
        "bid": bid, "ask": ask, "mid": mid, "spread": spread,
        "micro_delta": (micro - mid) if micro is not None and mid is not None else None,
        "imbalance_1": imbalance(1), "imbalance_5": imbalance(5),
        "imbalance_10": imbalance(10), "slope": slope(), "wall": wall,
    }


def _series_return(series: list[tuple[float, float]], seconds: float,
                   now: float) -> Optional[float]:
    valid = sorted(
        ((float(ts), float(price)) for ts, price in series
         if _safe_float(ts) is not None and _safe_float(price) is not None
         and float(price) > 0 and float(ts) <= now),
        key=lambda row: row[0])
    if len(valid) < 2:
        return None
    target = now - seconds
    end = valid[-1]
    # The end tick is never a valid start: when tick spacing exceeds the
    # window (e.g. 1s returns on a ~2s Chainlink cadence) the newest tick is
    # always nearest to the target, which used to make short returns None.
    start = min(valid[:-1], key=lambda row: abs(row[0] - target))
    if start[0] >= end[0] or start[1] <= 0:
        return None
    return math.log(end[1] / start[1])


def _ewma_vol(series: list[tuple[float, float]], seconds: float,
              now: float) -> Optional[float]:
    rows = sorted(
        ((float(ts), float(price)) for ts, price in series
         if _safe_float(ts) is not None and _safe_float(price) is not None
         and now - seconds <= float(ts) <= now and float(price) > 0),
        key=lambda row: row[0])
    if len(rows) < 3:
        return None
    weighted_sq = weighted_time = 0.0
    half_life = max(seconds / 2.0, 1.0)
    for (t0, p0), (t1, p1) in zip(rows, rows[1:]):
        dt = t1 - t0
        if dt <= 0:
            continue
        ret = math.log(p1 / p0)
        weight = 0.5 ** ((now - t1) / half_life)
        weighted_sq += weight * ret * ret
        weighted_time += weight * dt
    return math.sqrt(weighted_sq / weighted_time) if weighted_time > 0 else None


def _flow(tape: Iterable[tuple], seconds: float, now: float) -> Optional[float]:
    buy = sell = 0.0
    for row in tape:
        if not isinstance(row, (tuple, list)) or len(row) < 4:
            continue
        ts = _safe_float(row[0])
        qty = _safe_float(row[2])
        if (ts is None or qty is None or not now - seconds <= ts <= now
                or qty <= 0.0):
            continue
        side = str(row[3]).lower()
        if side == "buy":
            buy += qty
        elif side == "sell":
            sell += qty
    return (buy - sell) / (buy + sell) if buy + sell > 0 else None


def _event_flow(events: Iterable[tuple], seconds: float, now: float,
                value_index: int = -1) -> Optional[float]:
    values = []
    for row in events:
        if not isinstance(row, (tuple, list)) or not row:
            continue
        try:
            raw_value = row[value_index]
        except IndexError:
            continue
        ts = _safe_float(row[0])
        value = _safe_float(raw_value)
        if ts is not None and value is not None and now - seconds <= ts <= now:
            values.append(value)
    total = sum(abs(value) for value in values)
    return sum(values) / total if total > 0 else None


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def build_live_features(data: Any, market: Any, latency_ms: float = 0.0,
                        now: Optional[float] = None) -> dict[str, Optional[float]]:
    """Build every v4 feature from data observed no later than ``now``."""
    explicit_wall_clock = now is not None
    now = time.time() if now is None else float(now)
    if not math.isfinite(now):
        raise ValueError("feature timestamp must be finite")
    seconds = max(float(market.seconds_remaining()), 0.0)
    strike = max(float(market.price_to_beat), 1e-9)
    current = _safe_float(data.current_price()) or strike
    distance_frac = (current - strike) / strike
    monotonic_prices = getattr(data, "monotonic_price_series", None)
    primary = list(
        monotonic_prices()
        if not explicit_wall_clock and callable(monotonic_prices)
        else data.price_series())
    returns = {window: _series_return(primary, window, now)
               for window in (1, 5, 10, 30, 60)}
    vol5 = _ewma_vol(primary, 5, now)
    vol30 = _ewma_vol(primary, 30, now)
    effective_vol = vol30 or vol5
    denom = (effective_vol * math.sqrt(max(seconds, 1.0))
             if effective_vol and effective_vol > 0 else None)
    distance_vol = math.log(current / strike) / denom if denom else None

    recent = sorted(
        ((float(ts), float(price)) for ts, price in primary
         if _safe_float(ts) is not None and _safe_float(price) is not None
         and now - 30 <= float(ts) <= now and float(price) > 0),
        key=lambda row: row[0])
    crossings = 0
    reversals = 0
    jump_score = None
    if len(recent) >= 2:
        signs = []
        jumps = []
        previous_strike_sign = math.copysign(1, recent[0][1] - strike) if recent[0][1] != strike else 0
        for (_, p0), (_, p1) in zip(recent, recent[1:]):
            strike_sign = math.copysign(1, p1 - strike) if p1 != strike else 0
            if previous_strike_sign and strike_sign and strike_sign != previous_strike_sign:
                crossings += 1
            previous_strike_sign = strike_sign or previous_strike_sign
            ret = math.log(p1 / p0)
            signs.append(1 if ret > 0 else -1 if ret < 0 else 0)
            jumps.append(abs(ret))
        reversals = sum(1 for left, right in zip(signs, signs[1:])
                        if left and right and left != right)
        if jumps and effective_vol and effective_vol > 0:
            jump_score = max(jumps) / effective_vol

    book_fresh = getattr(data, "book_is_fresh", None)
    spot_book = getattr(data, "book", None)
    if (callable(book_fresh)
            and not (book_fresh(now=now) if explicit_wall_clock
                     else book_fresh())):
        spot_book = None
    spot = _book_metrics(spot_book)
    pm_fresh = getattr(data, "pm_book_is_fresh", None)
    pm_limit = float(getattr(data, "pm_book_stale_seconds", 10.0))
    up_book = getattr(data, "pm_up_book", None)
    down_book = getattr(data, "pm_down_book", None)
    if callable(pm_fresh):
        if not pm_fresh("UP", pm_limit):
            up_book = None
        if not pm_fresh("DOWN", pm_limit):
            down_book = None
    up = _book_metrics(up_book)
    down = _book_metrics(down_book)
    snapshot_fn = getattr(data, "global_flow_snapshot", None)
    spot_flow_5 = spot_flow_30 = perp_flow_10 = None
    if callable(snapshot_fn):
        try:
            spot_flow_5 = snapshot_fn(5, "spot")
            spot_flow_30 = snapshot_fn(30, "spot")
            perp_flow_10 = snapshot_fn(10, "perp")
        except (TypeError, ValueError):
            pass
    venue_prices = []
    global_book = getattr(data, "global_flow", None)
    if global_book is not None and hasattr(global_book, "venue_prices"):
        venue_prices.extend(float(value) for value in
                            global_book.venue_prices("spot").values())
    if not venue_prices:
        for series_name in ("prices", "cb_prices", "chainlink_prices"):
            series = getattr(data, series_name, None)
            if series:
                value = _latest_series_value(series, now)
                if value is not None:
                    venue_prices.append(value)
    dispersion = (statistics.pstdev(venue_prices) / statistics.mean(venue_prices) * 1e4
                  if len(venue_prices) >= 2 and statistics.mean(venue_prices) else None)
    bprice = _latest_series_value(getattr(data, "prices", []), now)
    cbprice = _latest_series_value(getattr(data, "cb_prices", []), now)
    leadlag = ((bprice - cbprice) / cbprice * 1e4
               if bprice is not None and cbprice not in (None, 0) else None)

    monotonic_events = getattr(data, "monotonic_event_series", None)

    def event_rows(name: str) -> list[tuple]:
        if not explicit_wall_clock and callable(monotonic_events):
            return list(monotonic_events(name))
        return list(getattr(data, name, []))

    pm_events = event_rows("pm_book_events")
    spot_events = event_rows("spot_book_events")
    pm_trades = event_rows("pm_trade_events")
    if not explicit_wall_clock and callable(monotonic_events):
        perp_trades = event_rows("perp_trades")
    else:
        global_perp_tape = getattr(data, "global_perp_tape", None)
        perp_trades = (list(global_perp_tape()) if callable(global_perp_tape)
                       else list(getattr(data, "perp_trades", [])))
    liquidations = event_rows("liquidations")
    oi_hist = event_rows("open_interest_history")

    oi_change = None
    oi_rows = sorted(
        ((float(ts), value) for ts, value in oi_hist
         if _safe_float(ts) is not None and float(ts) <= now),
        key=lambda row: row[0])
    if len(oi_rows) >= 2:
        latest = _safe_float(oi_rows[-1][1])
        older = next((_safe_float(value) for ts, value in oi_rows
                      if ts >= now - 60), _safe_float(oi_rows[0][1]))
        if latest is not None and older not in (None, 0):
            oi_change = latest / older - 1.0

    market_mid = up["mid"]
    theoretical = (_normal_cdf(distance_vol) if distance_vol is not None else None)
    pm_lag = (market_mid - theoretical
              if market_mid is not None and theoretical is not None else None)
    perp_mark = _safe_float(getattr(data, "perp_mark_price", None))
    perp_index = _safe_float(getattr(data, "perp_index_price", None))
    spot_current = current if current > 0 else None

    seconds_norm = min(max(seconds / 300.0, 0.0), 1.0)
    features: dict[str, Optional[float]] = {
        "distance_frac": distance_frac,
        "distance_vol": distance_vol,
        "seconds_norm": seconds_norm,
        "sqrt_seconds_norm": math.sqrt(seconds_norm),
        "ret_1": returns[1], "ret_5": returns[5], "ret_10": returns[10],
        "ret_30": returns[30], "ret_60": returns[60],
        "velocity_1": returns[1],
        "acceleration_10": (2 * returns[5] - returns[10]
                            if returns[5] is not None and returns[10] is not None else None),
        "ewma_vol_5": vol5, "ewma_vol_30": vol30, "jump_score": jump_score,
        "crossings_30": float(crossings), "reversals_30": float(reversals),
        "spot_trade_flow_5": (spot_flow_5.imbalance
                              if spot_flow_5 is not None and spot_flow_5.trusted
                              else None),
        "spot_trade_flow_30": (spot_flow_30.imbalance
                               if spot_flow_30 is not None and spot_flow_30.trusted
                               else None),
        "spot_flow_breadth_5": (spot_flow_5.breadth
                                if spot_flow_5 is not None and spot_flow_5.active_venues
                                else None),
        "spot_flow_breadth_30": (spot_flow_30.breadth
                                 if spot_flow_30 is not None and spot_flow_30.active_venues
                                 else None),
        "spot_flow_coverage_5": (spot_flow_5.coverage if spot_flow_5 is not None else None),
        "spot_flow_concentration_30": (spot_flow_30.concentration
                                       if spot_flow_30 is not None and spot_flow_30.active_venues
                                       else None),
        "spot_active_venues_5": (float(len(spot_flow_5.active_venues))
                                 if spot_flow_5 is not None else None),
        "spot_ofi_5": _event_flow(spot_events, 5, now),
        "spot_depth_imbalance_1": spot["imbalance_1"],
        "spot_depth_imbalance_5": spot["imbalance_5"],
        "spot_depth_imbalance_10": spot["imbalance_10"],
        "spot_spread_bps": (spot["spread"] / spot["mid"] * 1e4
                            if spot["spread"] is not None and spot["mid"] else None),
        "exchange_dispersion_bps": dispersion, "cross_venue_leadlag": leadlag,
        "pm_microprice_delta_up": up["micro_delta"],
        "pm_microprice_delta_down": down["micro_delta"],
        "pm_imbalance_up_1": up["imbalance_1"], "pm_imbalance_up_5": up["imbalance_5"],
        "pm_imbalance_up_10": up["imbalance_10"],
        "pm_imbalance_down_1": down["imbalance_1"],
        "pm_imbalance_down_5": down["imbalance_5"],
        "pm_imbalance_down_10": down["imbalance_10"],
        "pm_spread_up": up["spread"], "pm_spread_down": down["spread"],
        "pm_slope_up": up["slope"], "pm_slope_down": down["slope"],
        "pm_wall_up": up["wall"], "pm_wall_down": down["wall"],
        "pm_add_cancel_imbalance_5": _event_flow(pm_events, 5, now),
        "pm_depletion_5": _event_flow(pm_events, 5, now, -2),
        "pm_trade_flow_10": _event_flow(pm_trades, 10, now),
        "pm_chainlink_lag": pm_lag,
        "parity_ask_gap": (up["ask"] + down["ask"] - 1.0
                           if up["ask"] is not None and down["ask"] is not None else None),
        "parity_bid_gap": (1.0 - up["bid"] - down["bid"]
                           if up["bid"] is not None and down["bid"] is not None else None),
        "feed_latency_ms": float(latency_ms),
        "perp_basis_bps": ((perp_mark - spot_current) / spot_current * 1e4
                           if perp_mark is not None and spot_current else None),
        "perp_premium_bps": ((perp_mark - perp_index) / perp_index * 1e4
                             if perp_mark is not None and perp_index not in (None, 0) else None),
        "perp_taker_imbalance_10": (
            perp_flow_10.imbalance
            if perp_flow_10 is not None and perp_flow_10.trusted
            else _flow(perp_trades, 10, now)),
        "perp_flow_coverage_10": (perp_flow_10.coverage
                                  if perp_flow_10 is not None else None),
        "perp_active_venues_10": (float(len(perp_flow_10.active_venues))
                                  if perp_flow_10 is not None else None),
        "open_interest_change_60": oi_change,
        "funding_rate": _safe_float(getattr(data, "funding_rate", None)),
        "liquidation_imbalance_60": _event_flow(liquidations, 60, now),
        "distance_x_time": distance_frac * math.sqrt(max(seconds, 1.0)),
        "vol_x_time": effective_vol * math.sqrt(max(seconds, 1.0)) if effective_vol else None,
        "market_extremity": abs((market_mid if market_mid is not None else 0.5) - 0.5) * 2.0,
    }
    # Guard the schema at the construction boundary.
    return {name: features.get(name) for name in FEATURE_NAMES}


class DatasetBuilder:
    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = str(db_path)

    def load_rows(self, official_only: bool = True,
                  require_quality: bool = True) -> list[dict[str, Any]]:
        if self.db_path != ":memory:" and not Path(self.db_path).is_file():
            raise FileNotFoundError(f"dataset database does not exist: {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("""
                SELECT ps.*, m.expiry_et, m.official_outcome, m.fees_enabled,
                       m.taker_fee_rate, m.settle_source
                FROM prediction_samples ps JOIN markets m ON m.market_id=ps.market_id
                WHERE m.official_outcome IN ('UP','DOWN')
                  AND (? = 0 OR m.settle_source='OFFICIAL')
                ORDER BY m.expiry_et ASC, ps.seconds_remaining DESC, ps.id ASC
            """, (int(official_only),)).fetchall()
            books = self._load_books(conn)
            trades = self._load_trades(conn)
        finally:
            conn.close()

        output: list[dict[str, Any]] = []
        required_quality = quality_limits_from_config(get_config())
        for row in rows:
            try:
                payload = json.loads(row["features_json"] or "{}")
            except (TypeError, ValueError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            features = payload.get("model_features") or {}
            sample_quality = payload.get("sample_quality")
            decision_books = payload.get("decision_books")
            exact_books = bool(
                sample_quality_valid(
                    sample_quality, features=features, books=decision_books,
                    required_limits=required_quality)
                and decision_books_valid(decision_books)
                and snapshot_precedes_sample(decision_books, row["ts_et"]))
            if require_quality and not exact_books:
                # V15 never trains by inventing quality for a legacy row or by
                # joining its decision to a nearby asynchronous book sample.
                continue
            seconds = float(row["seconds_remaining"] or 0.0)
            horizon = horizon_bucket(seconds)
            if exact_books:
                up_book = decision_side(decision_books, "UP")
                down_book = decision_side(decision_books, "DOWN")
            else:
                up_book = self._nearest_book(
                    books, row["market_id"], "UP", seconds, row["ts_et"])
                down_book = self._nearest_book(
                    books, row["market_id"], "DOWN", seconds, row["ts_et"])
            market_p = payload.get("market_p_up")
            if market_p is None and up_book:
                market_p = up_book.get("mid")
                if market_p is None:
                    bid = _safe_float(up_book.get("best_bid"))
                    ask = _safe_float(up_book.get("best_ask"))
                    market_p = ((bid + ask) / 2.0
                                if bid is not None and ask is not None else None)
            trade = self._trade_at_or_before(
                trades, row["market_id"], row["ts_et"])
            up_asks = (
                up_book.get("ask_levels")
                if exact_books and up_book else
                (up_book or {}).get("ask_levels_json"))
            down_asks = (
                down_book.get("ask_levels")
                if exact_books and down_book else
                (down_book or {}).get("ask_levels_json"))
            output.append({
                "sample_id": int(row["id"]), "ts_et": row["ts_et"],
                "expiry_et": row["expiry_et"], "market_id": row["market_id"],
                "seconds_remaining": seconds, "horizon": horizon,
                "outcome_up": 1 if row["official_outcome"] == "UP" else 0,
                "market_p_up": _safe_float(market_p),
                "bridge_p": _safe_float(payload.get("bridge_p")),
                "features": features,
                "up_bid": _safe_float((up_book or {}).get("best_bid")),
                "up_ask": _safe_float((up_book or {}).get("best_ask")),
                "down_bid": _safe_float((down_book or {}).get("best_bid")),
                "down_ask": _safe_float((down_book or {}).get("best_ask")),
                "up_depth_usd": _safe_float((up_book or {}).get("ask_depth_usd")),
                "down_depth_usd": _safe_float((down_book or {}).get("ask_depth_usd")),
                "up_ask_levels": _safe_ask_levels(up_asks),
                "down_ask_levels": _safe_ask_levels(down_asks),
                "sample_quality": sample_quality if exact_books else None,
                "decision_books": decision_books if exact_books else None,
                "fees_enabled": bool(row["fees_enabled"]),
                "taker_fee_rate": float(row["taker_fee_rate"] or 0.0),
                "order_attempted": trade is not None,
                "filled": bool(trade and trade.get("filled")),
                "actual_fill_price": (trade or {}).get("entry_price"),
                "actual_size_usd": (trade or {}).get("size_usd"),
            })
        return output

    @staticmethod
    def _load_books(conn: sqlite3.Connection) -> dict[tuple[str, str], list[dict[str, Any]]]:
        result: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in conn.execute("SELECT * FROM book_snapshots ORDER BY id ASC"):
            result[(row["market_id"], row["side"])].append(dict(row))
        return result

    @staticmethod
    def _load_trades(conn: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in conn.execute("SELECT * FROM trades ORDER BY id ASC"):
            result[str(row["market_id"])].append(dict(row))
        return result

    @staticmethod
    def _trade_at_or_before(trades: dict[str, list[dict[str, Any]]],
                            market_id: str,
                            sample_ts: Optional[str]) -> Optional[dict[str, Any]]:
        sample_epoch = DatasetBuilder._iso_epoch(sample_ts)
        if sample_epoch is None:
            return None
        eligible = []
        for row in trades.get(str(market_id), []):
            trade_epoch = DatasetBuilder._iso_epoch(row.get("ts_et"))
            if trade_epoch is not None and trade_epoch <= sample_epoch + 1e-6:
                eligible.append(row)
        if not eligible:
            return None
        item: dict[str, Any] = {
            "filled": False, "entry_price": None,
            "size_usd": 0.0, "shares": 0.0}
        for row in eligible:
            status = str(row["status"] or "").upper()
            if status in {"OPEN", "OPEN_RECOVERED", "SETTLED"}:
                item["filled"] = True
                size = _safe_float(row.get("size_usd")) or 0.0
                price = _safe_float(row.get("entry_price"))
                shares = _safe_float(row.get("shares"))
                if shares is None and price is not None and price > 0.0:
                    shares = size / price
                if size > 0.0 and shares is not None and shares > 0.0:
                    item["size_usd"] += size
                    item["shares"] += shares
                    item["entry_price"] = (
                        item["size_usd"] / item["shares"])
        return item

    @staticmethod
    def _nearest_book(books: dict, market_id: str, side: str,
                      seconds: float,
                      sample_ts: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Return the latest snapshot available at the sample decision time.

        ``seconds_remaining`` decreases as wall time advances. Therefore a
        snapshot is point-in-time eligible only when it has at least as many
        seconds remaining as the prediction sample. Absolute-nearest matching
        can select a later snapshot and leak future book state.
        """
        candidates = books.get((market_id, side), [])
        if not candidates:
            return None
        sample_epoch = DatasetBuilder._iso_epoch(sample_ts)
        timestamped = []
        saw_timestamp = False
        if sample_epoch is not None:
            for item in candidates:
                item_epoch = DatasetBuilder._snapshot_epoch(item)
                if item_epoch is not None:
                    saw_timestamp = True
                    if item_epoch <= sample_epoch + 1e-6:
                        timestamped.append((item_epoch, item))
            if saw_timestamp:
                return (max(timestamped, key=lambda pair: pair[0])[1]
                        if timestamped else None)

        eligible = []
        for item in candidates:
            remaining = _safe_float(item.get("seconds_remaining"))
            if remaining is not None and remaining + 1e-9 >= seconds:
                eligible.append((remaining, item))
        return min(eligible, key=lambda pair: pair[0])[1] if eligible else None

    @staticmethod
    def _iso_epoch(value: Optional[str]) -> Optional[float]:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                return None
            return parsed.timestamp()
        except (TypeError, ValueError, OverflowError):
            return None

    @staticmethod
    def _snapshot_epoch(item: dict[str, Any]) -> Optional[float]:
        epoch = _safe_float(item.get("ts_epoch"))
        return epoch if epoch is not None else DatasetBuilder._iso_epoch(item.get("ts_et"))

    @staticmethod
    def one_row_per_market_horizon(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Select the sample nearest each horizon midpoint for each market."""
        chosen: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            horizon = row.get("horizon")
            if horizon not in HORIZON_TARGET_SECONDS:
                continue
            key = (str(row.get("market_id")), str(horizon))
            old = chosen.get(key)
            target = HORIZON_TARGET_SECONDS[horizon]
            if old is None or abs(row["seconds_remaining"] - target) < abs(old["seconds_remaining"] - target):
                chosen[key] = row
        return sorted(chosen.values(), key=lambda item: (item.get("expiry_et") or "", item["seconds_remaining"]))

    @staticmethod
    def export(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
        records = list(rows)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        flattened = []
        for row in records:
            item = {key: value for key, value in row.items() if key != "features"}
            item.update({f"f_{name}": (row.get("features") or {}).get(name)
                         for name in FEATURE_NAMES})
            flattened.append(item)
        if target.suffix.lower() == ".parquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
                pq.write_table(
                    pa.Table.from_pylist(flattened), temporary, compression="zstd")
                temporary.replace(target)
                return target
            except ImportError as exc:
                raise RuntimeError("Parquet export requires pyarrow; install requirements.txt") from exc
            finally:
                temporary.unlink(missing_ok=True)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                for item in flattened:
                    handle.write(json.dumps(
                        _json_safe(item), sort_keys=True, allow_nan=False) + "\n")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return target


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build a synchronized QPX training dataset")
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "training" / "qpx_features.parquet"))
    parser.add_argument("--include-nonofficial", action="store_true")
    parser.add_argument(
        "--include-legacy-quality", action="store_true",
        help="audit only: include rows without synchronized V15 decision snapshots")
    args = parser.parse_args()
    builder = DatasetBuilder(args.db)
    try:
        rows = builder.one_row_per_market_horizon(
            builder.load_rows(
                official_only=not args.include_nonofficial,
                require_quality=not args.include_legacy_quality))
        path = builder.export(rows, args.output)
    except (OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
        print(f"dataset build failed: {type(exc).__name__}: {exc}")
        raise SystemExit(2) from None
    usable = sum(1 for row in rows if row.get("market_p_up") is not None
                 and sum((row.get("features") or {}).get(name) is not None for name in FEATURE_NAMES)
                 / len(FEATURE_NAMES) >= 0.80)
    print(f"wrote {len(rows)} rows ({usable} model-usable) to {path}")


if __name__ == "__main__":
    _main()
