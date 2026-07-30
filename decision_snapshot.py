"""Point-in-time decision snapshots and data-quality gates.

The probability feature vector, executable Polymarket ladders, and feed-health
facts must describe one decision instant.  Logging them together avoids joining
a prediction to a nearby (and potentially later) asynchronous book snapshot.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from config import ET, get_clock_offset
from probability_model import (
    FEATURE_NAMES,
    has_required_global_flow,
    vectorize,
)


SNAPSHOT_VERSION = "qpx-decision-snapshot-v1"
QUALITY_VERSION = "qpx-sample-quality-v1"
QUALITY_LIMIT_NAMES = (
    "max_chainlink_age_seconds",
    "max_book_age_seconds",
    "max_feed_latency_ms",
    "min_feature_coverage",
    "min_spot_flow_coverage",
    "min_spot_active_venues",
)


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _book_age(data: Any, side: str) -> Optional[float]:
    age_fn = getattr(data, "pm_book_age", None)
    if callable(age_fn):
        try:
            return _finite(age_fn(side))
        except (TypeError, ValueError):
            return None
    stamps = getattr(data, "last_pm_book_ts", {}) or {}
    stamp = _finite(stamps.get(side)) if isinstance(stamps, dict) else None
    return max(0.0, time.time() - stamp) if stamp and stamp > 0.0 else None


def _levels(rows: Any, *, reverse: bool) -> list[list[float]]:
    output: list[list[float]] = []
    if not isinstance(rows, (list, tuple)):
        return output
    previous: Optional[float] = None
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            return []
        price, shares = _finite(row[0]), _finite(row[1])
        if (price is None or shares is None or not 0.0 < price < 1.0
                or shares <= 0.0):
            return []
        if previous is not None:
            if reverse and price > previous + 1e-12:
                return []
            if not reverse and price + 1e-12 < previous:
                return []
        output.append([price, shares])
        previous = price
    return output


def _depth_usd(levels: list[list[float]]) -> Optional[float]:
    total = 0.0
    for price, shares in levels:
        total += price * shares
        if not math.isfinite(total):
            return None
    return total


def capture_decision_books(data: Any, depth: int = 20,
                           captured_ts: Optional[float] = None) -> dict[str, Any]:
    """Copy both executable books synchronously for one prediction."""
    try:
        depth = int(depth)
    except (TypeError, ValueError, OverflowError):
        depth = 20
    depth = max(1, min(depth, 50))
    captured = _finite(captured_ts)
    if captured is None or captured <= 0.0:
        captured = time.time() + get_clock_offset()
    sides: dict[str, Any] = {}
    for side, book in (
            ("UP", getattr(data, "pm_up_book", None)),
            ("DOWN", getattr(data, "pm_down_book", None))):
        bids = _levels(list(getattr(book, "bids", []) or [])[:depth], reverse=True)
        asks = _levels(list(getattr(book, "asks", []) or [])[:depth], reverse=False)
        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None
        sides[side] = {
            "best_bid": best_bid,
            "best_ask": best_ask,
            "bid_depth_usd": _depth_usd(bids),
            "ask_depth_usd": _depth_usd(asks),
            "bid_levels": bids,
            "ask_levels": asks,
            "book_age_seconds": _book_age(data, side),
        }
    return {
        "version": SNAPSHOT_VERSION,
        "captured_ts_epoch": captured,
        "synchronized": bool(getattr(data, "pm_book_synchronized", False)),
        "sides": sides,
    }


def _valid_side(snapshot: dict[str, Any], side: str) -> bool:
    sides = snapshot.get("sides")
    item = sides.get(side) if isinstance(sides, dict) else None
    if not isinstance(item, dict):
        return False
    bids = _levels(item.get("bid_levels"), reverse=True)
    asks = _levels(item.get("ask_levels"), reverse=False)
    bid, ask = _finite(item.get("best_bid")), _finite(item.get("best_ask"))
    bid_depth = _finite(item.get("bid_depth_usd"))
    ask_depth = _finite(item.get("ask_depth_usd"))
    age = _finite(item.get("book_age_seconds"))
    return bool(
        bids and asks and bid is not None and ask is not None
        and abs(bids[0][0] - bid) <= 1e-8
        and abs(asks[0][0] - ask) <= 1e-8
        and 0.0 < bid < ask < 1.0
        and bid_depth is not None and bid_depth >= 0.0
        and ask_depth is not None and ask_depth >= 0.0
        and age is not None and age >= 0.0
    )


def decision_books_valid(snapshot: Any) -> bool:
    captured = (
        _finite(snapshot.get("captured_ts_epoch"))
        if isinstance(snapshot, dict) else None)
    return bool(
        isinstance(snapshot, dict)
        and snapshot.get("version") == SNAPSHOT_VERSION
        and snapshot.get("synchronized") is True
        and captured is not None and captured > 0.0
        and _valid_side(snapshot, "UP")
        and _valid_side(snapshot, "DOWN")
    )


def snapshot_precedes_sample(snapshot: Any, sample_ts: Any,
                             max_record_delay: float = 2.0) -> bool:
    """Verify that a logged decision snapshot was captured before its DB row."""
    if not isinstance(snapshot, dict):
        return False
    captured = _finite(snapshot.get("captured_ts_epoch"))
    if captured is None:
        return False
    try:
        parsed = datetime.fromisoformat(str(sample_ts).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return False
        recorded = parsed.timestamp()
        maximum = float(max_record_delay)
    except (TypeError, ValueError, OverflowError):
        return False
    delay = recorded - captured
    return (math.isfinite(maximum) and maximum >= 0.0
            and -0.05 <= delay <= maximum)


def decision_timestamp_iso(snapshot: Any) -> Optional[str]:
    """Return the decision capture time in the database's ET timestamp format."""
    captured = (
        _finite(snapshot.get("captured_ts_epoch"))
        if isinstance(snapshot, dict) else None)
    if captured is None or captured <= 0.0:
        return None
    try:
        return datetime.fromtimestamp(captured, tz=ET).isoformat()
    except (OSError, OverflowError, ValueError):
        return None


@dataclass(frozen=True)
class SampleQuality:
    valid: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": QUALITY_VERSION,
            "valid": self.valid,
            "score": self.score,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
        }


def quality_limits_from_config(cfg: Any) -> dict[str, float]:
    return {
        "max_chainlink_age_seconds": float(
            cfg.learning.sample_max_chainlink_age_seconds),
        "max_book_age_seconds": float(
            cfg.learning.sample_max_book_age_seconds),
        "max_feed_latency_ms": float(cfg.learning.sample_max_latency_ms),
        "min_feature_coverage": float(cfg.learning.min_feature_coverage),
        "min_spot_flow_coverage": float(
            cfg.feeds.global_flow_min_coverage),
        "min_spot_active_venues": float(
            cfg.feeds.global_flow_min_spot_venues),
    }


def _valid_quality_limits(limits: Any) -> Optional[dict[str, float]]:
    if not isinstance(limits, dict):
        return None
    values = {name: _finite(limits.get(name)) for name in QUALITY_LIMIT_NAMES}
    if (any(value is None for value in values.values())
            or values["max_chainlink_age_seconds"] <= 0.0
            or values["max_book_age_seconds"] <= 0.0
            or values["max_feed_latency_ms"] <= 0.0
            or not 0.0 <= values["min_feature_coverage"] <= 1.0
            or not 0.0 <= values["min_spot_flow_coverage"] <= 1.0
            or values["min_spot_active_venues"] < 1.0):
        return None
    return {name: float(values[name]) for name in QUALITY_LIMIT_NAMES}


def quality_contract_limits(metadata: Any) -> Optional[dict[str, float]]:
    """Return validated V15 limits, or ``None`` for an incomplete contract."""
    if not isinstance(metadata, dict):
        return None
    contract = metadata.get("quality_contract")
    if not (
            isinstance(contract, dict)
            and contract.get("official_settlements_only") is True
            and contract.get("synchronized_decision_books") is True
            and contract.get("point_in_time_snapshot_required") is True
            and contract.get("production_first_strong_read_replay") is True):
        return None
    return _valid_quality_limits(contract.get("limits"))


def _quality_score_from_metrics(metrics: dict[str, Any],
                                limits: dict[str, float]) -> Optional[float]:
    coverage = _finite(metrics.get("feature_coverage"))
    chainlink_age = _finite(metrics.get("chainlink_age_seconds"))
    latency = _finite(metrics.get("feed_latency_ms"))
    flow_coverage = _finite(metrics.get("spot_flow_coverage_5"))
    active_venues = _finite(metrics.get("spot_active_venues_5"))
    up_age = _finite(metrics.get("pm_up_book_age_seconds"))
    down_age = _finite(metrics.get("pm_down_book_age_seconds"))
    values = (
        coverage, chainlink_age, latency, flow_coverage, active_venues,
        up_age, down_age,
    )
    if any(value is None for value in values):
        return None
    components = [
        coverage,
        min(1.0, flow_coverage / max(
            limits["min_spot_flow_coverage"], 1e-9)),
        min(1.0, active_venues / max(
            limits["min_spot_active_venues"], 1.0)),
        max(0.0, 1.0 - chainlink_age / max(
            limits["max_chainlink_age_seconds"], 1e-9)),
        max(0.0, 1.0 - latency / max(
            limits["max_feed_latency_ms"], 1e-9)),
        max(0.0, 1.0 - up_age / max(
            limits["max_book_age_seconds"], 1e-9)),
        max(0.0, 1.0 - down_age / max(
            limits["max_book_age_seconds"], 1e-9)),
    ]
    return max(0.0, min(1.0, sum(components) / len(components)))


def assess_sample_quality(data: Any, features: dict[str, Any],
                          books: dict[str, Any], cfg: Any,
                          latency_ms: float) -> SampleQuality:
    """Fail closed unless oracle, flow, and executable books are synchronized."""
    reasons: list[str] = []
    safe_features = features if isinstance(features, dict) else {}
    _, coverage = vectorize(safe_features)
    flow_coverage = _finite(safe_features.get("spot_flow_coverage_5"))
    active_venues = _finite(safe_features.get("spot_active_venues_5"))
    latency = _finite(latency_ms)

    ages_fn = getattr(data, "price_feed_ages", None)
    try:
        ages = ages_fn() if callable(ages_fn) else {}
    except (TypeError, ValueError):
        ages = {}
    chainlink_age = _finite(
        ages.get("chainlink")) if isinstance(ages, dict) else None

    configured_limits = quality_limits_from_config(cfg)
    max_chainlink_age = configured_limits["max_chainlink_age_seconds"]
    max_book_age = configured_limits["max_book_age_seconds"]
    max_latency = configured_limits["max_feed_latency_ms"]
    min_coverage = configured_limits["min_feature_coverage"]
    min_flow_coverage = configured_limits["min_spot_flow_coverage"]
    min_venues = int(configured_limits["min_spot_active_venues"])

    if chainlink_age is None or not 0.0 <= chainlink_age <= max_chainlink_age:
        reasons.append("Chainlink reference is missing or stale")
    if latency is None or not 0.0 <= latency <= max_latency:
        reasons.append("feed latency exceeds the decision-sample limit")
    if coverage + 1e-12 < min_coverage:
        reasons.append("feature coverage is incomplete")
    if not has_required_global_flow(safe_features):
        reasons.append("trusted global spot flow is incomplete")
    if flow_coverage is None or flow_coverage + 1e-12 < min_flow_coverage:
        reasons.append("global spot-flow coverage is too low")
    if active_venues is None or active_venues + 1e-12 < min_venues:
        reasons.append("too few fresh independent spot venues")
    if not decision_books_valid(books):
        reasons.append("UP/DOWN books are not synchronized executable snapshots")

    side_ages = []
    sides = books.get("sides") if isinstance(books, dict) else {}
    for side in ("UP", "DOWN"):
        item = sides.get(side) if isinstance(sides, dict) else None
        age = _finite(item.get("book_age_seconds")) if isinstance(item, dict) else None
        if age is None or not 0.0 <= age <= max_book_age:
            reasons.append(f"{side} book is missing or stale")
        else:
            side_ages.append(age)

    components = [
        coverage,
        min(1.0, (flow_coverage or 0.0) / max(min_flow_coverage, 1e-9)),
        min(1.0, (active_venues or 0.0) / max(float(min_venues), 1.0)),
        max(0.0, 1.0 - (
            chainlink_age if chainlink_age is not None else max_chainlink_age)
            / max(max_chainlink_age, 1e-9)),
        max(0.0, 1.0 - (
            latency if latency is not None else max_latency)
            / max(max_latency, 1e-9)),
    ]
    components.extend(
        max(0.0, 1.0 - age / max(max_book_age, 1e-9))
        for age in side_ages)
    score = max(0.0, min(1.0, sum(components) / max(len(components), 1)))
    metrics = {
        "feature_coverage": coverage,
        "chainlink_age_seconds": chainlink_age,
        "feed_latency_ms": latency,
        "spot_flow_coverage_5": flow_coverage,
        "spot_active_venues_5": active_venues,
        "pm_up_book_age_seconds": (
            _finite((sides.get("UP") or {}).get("book_age_seconds"))
            if isinstance(sides, dict) else None),
        "pm_down_book_age_seconds": (
            _finite((sides.get("DOWN") or {}).get("book_age_seconds"))
            if isinstance(sides, dict) else None),
        "pm_books_synchronized": bool(
            isinstance(books, dict) and books.get("synchronized") is True),
        "feature_count": len(FEATURE_NAMES),
        "limits": configured_limits,
    }
    return SampleQuality(not reasons, score, tuple(dict.fromkeys(reasons)), metrics)


def sample_quality_valid(payload: Any, *, features: Any = None,
                         books: Any = None,
                         required_limits: Any = None) -> bool:
    if not isinstance(payload, dict):
        return False
    score = _finite(payload.get("score"))
    reasons = payload.get("reasons")
    metrics = payload.get("metrics")
    raw_limits = metrics.get("limits") if isinstance(metrics, dict) else None
    limits = _valid_quality_limits(raw_limits)
    if not (
            payload.get("version") == QUALITY_VERSION
            and payload.get("valid") is True
            and score is not None and 0.0 <= score <= 1.0
            and isinstance(reasons, list) and not reasons
            and isinstance(metrics, dict) and limits is not None
            and metrics.get("pm_books_synchronized") is True
            and metrics.get("feature_count") == len(FEATURE_NAMES)):
        return False
    coverage = _finite(metrics.get("feature_coverage"))
    chainlink_age = _finite(metrics.get("chainlink_age_seconds"))
    latency = _finite(metrics.get("feed_latency_ms"))
    flow_coverage = _finite(metrics.get("spot_flow_coverage_5"))
    active_venues = _finite(metrics.get("spot_active_venues_5"))
    up_age = _finite(metrics.get("pm_up_book_age_seconds"))
    down_age = _finite(metrics.get("pm_down_book_age_seconds"))
    max_chainlink = limits["max_chainlink_age_seconds"]
    max_book = limits["max_book_age_seconds"]
    max_latency = limits["max_feed_latency_ms"]
    min_coverage = limits["min_feature_coverage"]
    min_flow = limits["min_spot_flow_coverage"]
    min_venues = limits["min_spot_active_venues"]
    values = (
        coverage, chainlink_age, latency, flow_coverage, active_venues,
        up_age, down_age, max_chainlink, max_book, max_latency,
        min_coverage, min_flow, min_venues,
    )
    if any(value is None for value in values):
        return False
    if (not 0.0 <= coverage <= 1.0
            or not 0.0 <= flow_coverage <= 1.0
            or active_venues < 0.0
            or min_venues < 1.0
            or not 0.0 <= min_coverage <= 1.0
            or not 0.0 <= min_flow <= 1.0
            or min_coverage > coverage + 1e-12
            or min_flow > flow_coverage + 1e-12
            or min_venues > active_venues + 1e-12
            or max_chainlink <= 0.0 or not 0.0 <= chainlink_age <= max_chainlink
            or max_book <= 0.0 or not 0.0 <= up_age <= max_book
            or not 0.0 <= down_age <= max_book
            or max_latency <= 0.0 or not 0.0 <= latency <= max_latency):
        return False
    canonical_score = _quality_score_from_metrics(metrics, limits)
    if canonical_score is None or abs(score - canonical_score) > 1e-9:
        return False
    if required_limits is not None:
        required_limits = _valid_quality_limits(required_limits)
        if required_limits is None:
            return False
        required_max_chainlink = required_limits[
            "max_chainlink_age_seconds"]
        required_max_book = required_limits["max_book_age_seconds"]
        required_max_latency = required_limits["max_feed_latency_ms"]
        required_min_coverage = required_limits["min_feature_coverage"]
        required_min_flow = required_limits["min_spot_flow_coverage"]
        required_min_venues = required_limits["min_spot_active_venues"]
        if (chainlink_age > required_max_chainlink
                or up_age > required_max_book or down_age > required_max_book
                or latency > required_max_latency
                or coverage + 1e-12 < required_min_coverage
                or flow_coverage + 1e-12 < required_min_flow
                or active_venues + 1e-12 < required_min_venues):
            return False
    if features is not None:
        if not isinstance(features, dict):
            return False
        _, observed_coverage = vectorize(features)
        observed_flow = _finite(features.get("spot_flow_coverage_5"))
        observed_venues = _finite(features.get("spot_active_venues_5"))
        if (abs(observed_coverage - coverage) > 1e-9
                or observed_flow is None or observed_venues is None
                or abs(observed_flow - flow_coverage) > 1e-9
                or abs(observed_venues - active_venues) > 1e-9
                or not has_required_global_flow(features)):
            return False
    if books is not None:
        if not decision_books_valid(books):
            return False
        sides = books.get("sides") or {}
        book_up = _finite((sides.get("UP") or {}).get("book_age_seconds"))
        book_down = _finite((sides.get("DOWN") or {}).get("book_age_seconds"))
        if (book_up is None or book_down is None
                or abs(book_up - up_age) > 1e-9
                or abs(book_down - down_age) > 1e-9):
            return False
    return True


def decision_side(snapshot: Any, side: str) -> Optional[dict[str, Any]]:
    """Return a normalized dataset row for one side of a valid snapshot."""
    if side not in {"UP", "DOWN"} or not decision_books_valid(snapshot):
        return None
    item = snapshot["sides"][side]
    return {
        "best_bid": _finite(item.get("best_bid")),
        "best_ask": _finite(item.get("best_ask")),
        "bid_depth_usd": _finite(item.get("bid_depth_usd")),
        "ask_depth_usd": _finite(item.get("ask_depth_usd")),
        "bid_levels": _levels(item.get("bid_levels"), reverse=True),
        "ask_levels": _levels(item.get("ask_levels"), reverse=False),
        "book_age_seconds": _finite(item.get("book_age_seconds")),
    }


__all__ = [
    "QUALITY_LIMIT_NAMES", "QUALITY_VERSION", "SNAPSHOT_VERSION",
    "SampleQuality",
    "assess_sample_quality", "capture_decision_books", "decision_books_valid",
    "decision_side", "decision_timestamp_iso", "quality_contract_limits",
    "quality_limits_from_config", "sample_quality_valid",
    "snapshot_precedes_sample",
]
