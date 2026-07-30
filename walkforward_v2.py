"""Purged walk-forward validation for outcome and execution models.

Promotion is intentionally difficult.  A candidate must beat the Polymarket
prior on Brier and log loss in strictly future blocks, remain calibrated, and
show positive net PnL after executable asks and market-specific fees.  PnL
confidence intervals are bootstrapped by *market*, not by per-second samples.

Running this file never enables live trading.  It writes an artifact with
``live_approved=false``; ``model_monitor.py`` handles a later, explicit shadow
promotion after enough fresh observations accumulate.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from config import DB_PATH, get_config
from database import Database
from dataset_builder import DatasetBuilder
from decision_snapshot import (
    quality_limits_from_config,
    sample_quality_valid,
)
from entry_policy import (
    entry_time_ready,
    interval_model_confidence,
    required_entry_edge,
)
from execution_model_v2 import ExecutionModelV2, execution_vector
from probability_model import (FEATURE_NAMES, HORIZONS, HorizonModel, ProbabilityModel,
                               fit_horizon_model, has_required_global_flow)
from trading_costs import (
    max_price_for_net_edge,
    taker_fee_per_share,
)


def _clip_p(value: float) -> float:
    return min(max(float(value), 1e-6), 1 - 1e-6)


def _json_safe(value: Any) -> Any:
    """Replace non-finite numbers recursively so artifacts remain strict JSON."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def brier(predictions: Iterable[float], outcomes: Iterable[int]) -> float:
    pairs = list(zip(predictions, outcomes))
    return sum((float(p) - int(y)) ** 2 for p, y in pairs) / len(pairs) if pairs else math.nan


def log_loss(predictions: Iterable[float], outcomes: Iterable[int]) -> float:
    pairs = list(zip(predictions, outcomes))
    if not pairs:
        return math.nan
    return -sum(y * math.log(_clip_p(p)) + (1 - y) * math.log(1 - _clip_p(p))
                for p, y in pairs) / len(pairs)


def calibration_error(predictions: list[float], outcomes: list[int], bins: int = 10) -> float:
    if not predictions:
        return math.nan
    total = len(predictions)
    error = 0.0
    for idx in range(bins):
        low, high = idx / bins, (idx + 1) / bins
        members = [(p, y) for p, y in zip(predictions, outcomes)
                   if low <= p < high or (idx == bins - 1 and p == 1.0)]
        if members:
            mean_p = sum(p for p, _ in members) / len(members)
            mean_y = sum(y for _, y in members) / len(members)
            error += len(members) / total * abs(mean_p - mean_y)
    return error


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    return float(np.quantile(np.asarray(values, dtype=float), q))


def bootstrap_mean_interval(values_by_market: dict[str, float], rounds: int = 1000,
                            seed: int = 23) -> tuple[float, float, float]:
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("bootstrap rounds must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("bootstrap seed must be an integer")
    values = []
    for raw in values_by_market.values():
        if isinstance(raw, bool):
            raise ValueError("bootstrap values must be finite numbers")
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("bootstrap values must be finite numbers") from exc
        if not math.isfinite(value):
            raise ValueError("bootstrap values must be finite numbers")
        values.append(value)
    if not values:
        return math.nan, math.nan, math.nan
    rng = random.Random(seed)
    means = []
    for _ in range(max(100, rounds)):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    return sum(values) / len(values), _quantile(means, 0.025), _quantile(means, 0.975)


@dataclass
class ValidationConfig:
    min_markets: int = 3000
    min_train_markets: int = 1200
    test_markets: int = 300
    purge_markets: int = 2
    bootstrap_rounds: int = 1000
    notional_usd: float = 25.0
    l2: float = 4.0
    boost_rounds: int = 24
    recency_half_life: float = 1500.0
    min_brier_improvement: float = 0.001
    min_execution_attempts: int = 200

    @classmethod
    def defaults(cls) -> "ValidationConfig":
        learning = get_config().learning
        return cls(min_markets=learning.min_training_markets)


def _validate_config(cfg: ValidationConfig) -> None:
    if not isinstance(cfg, ValidationConfig):
        raise TypeError("validation configuration must be a ValidationConfig")
    integer_limits = {
        "min_markets": (cfg.min_markets, 1),
        "min_train_markets": (cfg.min_train_markets, 1),
        "test_markets": (cfg.test_markets, 1),
        "purge_markets": (cfg.purge_markets, 0),
        "bootstrap_rounds": (cfg.bootstrap_rounds, 1),
        "boost_rounds": (cfg.boost_rounds, 0),
        "min_execution_attempts": (cfg.min_execution_attempts, 1),
    }
    for name, (value, minimum) in integer_limits.items():
        if (isinstance(value, bool) or not isinstance(value, int)
                or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    numeric_limits = {
        "notional_usd": (cfg.notional_usd, 0.0, False),
        "l2": (cfg.l2, 0.0, True),
        "recency_half_life": (cfg.recency_half_life, 0.0, False),
        "min_brier_improvement": (cfg.min_brier_improvement, 0.0, True),
    }
    for name, (raw, minimum, inclusive) in numeric_limits.items():
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be a finite number")
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        invalid = value < minimum if inclusive else value <= minimum
        if not math.isfinite(value) or invalid:
            relation = ">=" if inclusive else ">"
            raise ValueError(f"{name} must be finite and {relation} {minimum}")


def _market_order(rows: list[dict[str, Any]]) -> list[str]:
    expiry = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        market_id = str(row.get("market_id") or "")
        if not market_id:
            continue
        expiry.setdefault(market_id, str(row.get("expiry_et") or ""))
    return [market for market, _ in sorted(expiry.items(), key=lambda item: item[1])]


def purged_folds(rows: list[dict[str, Any]], cfg: ValidationConfig):
    _validate_config(cfg)
    markets = _market_order(rows)
    by_market: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        market_id = str(row.get("market_id") or "")
        if market_id:
            by_market.setdefault(market_id, []).append(row)
    position = cfg.min_train_markets
    while position + cfg.purge_markets + cfg.test_markets <= len(markets):
        train_ids = set(markets[:position])
        test_start = position + cfg.purge_markets
        test_ids = set(markets[test_start:test_start + cfg.test_markets])
        train = [row for market in train_ids for row in by_market[market]]
        test = [row for market in test_ids for row in by_market[market]]
        yield train, test
        position += cfg.test_markets


def _fit_fold_models(train: list[dict[str, Any]],
                     cfg: ValidationConfig) -> dict[str, HorizonModel]:
    models: dict[str, HorizonModel] = {}
    for horizon in HORIZONS:
        hrows = [row for row in train if row.get("horizon") == horizon]
        try:
            models[horizon] = fit_horizon_model(
                hrows, l2=cfg.l2, boost_rounds=cfg.boost_rounds,
                recency_half_life=cfg.recency_half_life,
                min_leaf=max(10, min(30, len(hrows) // 20)))
        except ValueError:
            continue
    return models


def _score_rows(models: dict[str, HorizonModel],
                rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored = []
    learning = get_config().learning
    for row in rows:
        if not isinstance(row, dict):
            continue
        horizon = row.get("horizon")
        prior = row.get("market_p_up")
        label = row.get("outcome_up")
        market_id = str(row.get("market_id") or "")
        if (horizon not in models or prior is None or not market_id
                or isinstance(label, bool) or label not in (0, 1, 0.0, 1.0)):
            continue
        from probability_model import vectorize
        features = row.get("features") or {}
        if not isinstance(features, dict) or not has_required_global_flow(features):
            continue
        vector, coverage = vectorize(features)
        if coverage < learning.min_feature_coverage:
            continue
        try:
            prior_value = float(prior)
            if not math.isfinite(prior_value) or not 0.0 < prior_value < 1.0:
                continue
            p, lower, upper = models[horizon].predict(
                vector, prior_value, learning.interval_z)
        except (TypeError, ValueError, OverflowError, FloatingPointError):
            continue
        if (not all(math.isfinite(float(value)) for value in (p, lower, upper))
                or not 0.0 < lower <= p <= upper < 1.0):
            continue
        item = dict(row)
        item.update({"market_id": market_id, "market_p_up": prior_value,
                     "outcome_up": int(label), "candidate_p": p,
                     "lower_up": lower, "upper_up": upper})
        scored.append(item)
    return scored


def _score_fold(train: list[dict[str, Any]], test: list[dict[str, Any]],
                cfg: ValidationConfig) -> list[dict[str, Any]]:
    """Compatibility wrapper for fixed-horizon calibration scoring."""
    return _score_rows(_fit_fold_models(train, cfg), test)


def _trade_return(row: dict[str, Any], cfg: ValidationConfig) -> Optional[float]:
    def finite_number(value: Any) -> Optional[float]:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    p = finite_number(row.get("candidate_p"))
    lower = finite_number(row.get("lower_up"))
    upper = finite_number(row.get("upper_up"))
    if (p is None or lower is None or upper is None
            or not 0.0 < lower <= p <= upper < 1.0):
        return None
    side = "UP" if p >= 0.5 else "DOWN"
    conservative_p = lower if side == "UP" else 1.0 - upper
    ask = row.get("up_ask" if side == "UP" else "down_ask")
    bid = row.get("up_bid" if side == "UP" else "down_bid")
    depth = row.get("up_depth_usd" if side == "UP" else "down_depth_usd")
    ladder = row.get("up_ask_levels" if side == "UP" else "down_ask_levels")
    ask_value, bid_value = finite_number(ask), finite_number(bid)
    if (ask_value is None or bid_value is None
            or not 0.0 < bid_value <= ask_value < 1.0):
        return None
    ask, bid = ask_value, bid_value
    runtime = get_config()
    seconds = finite_number(row.get("seconds_remaining"))
    if seconds is None:
        return None
    if not (runtime.cycle.trade_window_close <= seconds
            <= runtime.cycle.trade_window_open):
        return None
    if seconds <= runtime.risk.time_normal_close:
        return None
    if ask - bid > runtime.risk.max_slippage + 1e-12:
        return None
    distance = (row.get("features") or {}).get("distance_frac")
    gap_value = finite_number(distance)
    if gap_value is None:
        return None
    gap = abs(gap_value)
    gap_min = (runtime.risk.ptb_gap_late_frac
               if seconds <= runtime.risk.time_late_guard
               else runtime.risk.ptb_gap_min_frac)
    if not math.isfinite(gap) or gap + 1e-12 < gap_min:
        return None
    fees_enabled = row.get("fees_enabled") in (True, 1)
    rate = finite_number(row.get("taker_fee_rate") or 0.0) if fees_enabled else 0.0
    if rate is None or rate < 0.0:
        return None
    edge = conservative_p - ask - taker_fee_per_share(ask, rate)
    if edge < runtime.learning.conservative_edge:
        return None
    if depth is not None:
        depth_value = finite_number(depth)
        if depth_value is None or depth_value < 0.0:
            return None
    if not isinstance(ladder, (list, tuple)) or not ladder:
        return None
    levels: list[tuple[float, float]] = []
    previous_price = 0.0
    for level in ladder:
        if not isinstance(level, (list, tuple)) or len(level) < 2:
            return None
        level_price = finite_number(level[0])
        level_shares = finite_number(level[1])
        if (level_price is None or level_shares is None
                or not 0.0 < level_price < 1.0 or level_shares <= 0.0
                or level_price + 1e-12 < previous_price):
            return None
        levels.append((level_price, level_shares))
        previous_price = level_price
    if abs(levels[0][0] - ask) > 1e-5:
        return None
    affordable = max_price_for_net_edge(
        conservative_p, runtime.risk.min_execution_edge, rate)
    if affordable is None:
        return None
    limit_price = min(0.99, ask + runtime.risk.max_slippage, affordable)
    remaining = float(cfg.notional_usd)
    shares = 0.0
    cost = 0.0
    fee = 0.0
    for level_price, level_shares in levels:
        if level_price > limit_price + 1e-12:
            break
        available_usd = level_price * level_shares
        take_usd = min(remaining, available_usd)
        take_shares = take_usd / level_price
        cost += take_usd
        shares += take_shares
        fee += take_shares * taker_fee_per_share(level_price, rate)
        remaining -= take_usd
        if remaining <= 1e-9:
            break
    if remaining > 1e-9 or shares <= 0.0:
        return None  # recorded ladder cannot support a production-safe FOK
    outcome = row.get("outcome_up")
    if isinstance(outcome, bool) or outcome not in (0, 1, 0.0, 1.0):
        return None
    win = ((side == "UP" and int(outcome) == 1)
           or (side == "DOWN" and int(outcome) == 0))
    pnl = shares * (1.0 if win else 0.0) - cost - fee
    return pnl / cfg.notional_usd


def aggregate_scores(scored: list[dict[str, Any]], cfg: ValidationConfig,
                     policy_scored: Optional[list[dict[str, Any]]] = None
                     ) -> dict[str, Any]:
    _validate_config(cfg)
    usable = []
    for row in scored:
        if not isinstance(row, dict) or not str(row.get("market_id") or ""):
            continue
        label = row.get("outcome_up")
        if isinstance(label, bool) or label not in (0, 1, 0.0, 1.0):
            continue
        try:
            candidate_p = float(row["candidate_p"])
            market_p = float(row["market_p_up"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (not math.isfinite(candidate_p) or not math.isfinite(market_p)
                or not 0.0 <= candidate_p <= 1.0
                or not 0.0 <= market_p <= 1.0):
            continue
        item = dict(row)
        item.update({"outcome_up": int(label), "candidate_p": candidate_p,
                     "market_p_up": market_p})
        usable.append(item)
    outcomes = [row["outcome_up"] for row in usable]
    candidate = [row["candidate_p"] for row in usable]
    market = [row["market_p_up"] for row in usable]
    bridge_pairs = [(float(row["bridge_p"]), int(row["outcome_up"]))
                    for row in usable if row.get("bridge_p") is not None
                    and not isinstance(row.get("bridge_p"), bool)
                    and _finite_probability(row.get("bridge_p"))]
    returns_by_market: dict[str, float] = {}
    policy_rows = usable if policy_scored is None else policy_scored
    for row in _production_policy_rows(policy_rows):
        value = _trade_return(row, cfg)
        if value is not None:
            returns_by_market[str(row["market_id"])] = value
    market_returns = returns_by_market
    mean_return, pnl_low, pnl_high = bootstrap_mean_interval(
        market_returns, cfg.bootstrap_rounds)
    metrics = {
        "rows": len(usable), "markets": len({row["market_id"] for row in usable}),
        "candidate_brier": brier(candidate, outcomes),
        "market_brier": brier(market, outcomes),
        "candidate_logloss": log_loss(candidate, outcomes),
        "market_logloss": log_loss(market, outcomes),
        "candidate_ece": calibration_error(candidate, outcomes),
        "market_ece": calibration_error(market, outcomes),
        "bridge_brier": brier([p for p, _ in bridge_pairs], [y for _, y in bridge_pairs]),
        "traded_markets": len(market_returns),
        "net_return_per_traded_market": mean_return,
        "net_return_ci95_low": pnl_low, "net_return_ci95_high": pnl_high,
    }
    metrics["brier_improvement"] = metrics["market_brier"] - metrics["candidate_brier"]
    metrics["logloss_improvement"] = metrics["market_logloss"] - metrics["candidate_logloss"]
    return metrics


def _finite_probability(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(number) and 0.0 <= number <= 1.0


def _row_has_strong_candidate_signal(row: dict[str, Any]) -> bool:
    """Reconstruct the scheduler's first-strong-read gate without outcomes."""
    if not isinstance(row, dict):
        return False
    runtime = get_config()
    try:
        p = float(row.get("candidate_p"))
        lower = float(row.get("lower_up"))
        upper = float(row.get("upper_up"))
        seconds = float(row.get("seconds_remaining"))
        quality = row.get("sample_quality") or {}
        quality_score = float(quality.get("score"))
    except (TypeError, ValueError, OverflowError, AttributeError):
        return False
    # Pass the feature vector so the recorded coverage is re-derived from the
    # actual features rather than trusted. `required_limits` is deliberately
    # NOT re-applied here: dataset_builder already drops any row failing the
    # full contract at build time, and re-deriving limits from the *current*
    # runtime would silently invalidate historical rows whenever config moves.
    if (not sample_quality_valid(quality, features=row.get("features"))
            or not all(math.isfinite(value)
                       for value in (p, lower, upper, seconds, quality_score))
            or not 0.0 < lower <= p <= upper < 1.0
            or not entry_time_ready(runtime, seconds)):
        return False
    side = "UP" if p >= 0.5 else "DOWN"
    conservative_p = lower if side == "UP" else 1.0 - upper
    ask = row.get("up_ask" if side == "UP" else "down_ask")
    try:
        ask_value = float(ask)
        rate = (float(row.get("taker_fee_rate") or 0.0)
                if row.get("fees_enabled") in (True, 1) else 0.0)
        displacement = abs(float((row.get("features") or {}).get(
            "distance_frac")))
    except (TypeError, ValueError, OverflowError, AttributeError):
        return False
    if (not all(math.isfinite(value)
                for value in (ask_value, rate, displacement))
            or not 0.0 < ask_value < 1.0 or rate < 0.0):
        return False
    confidence = interval_model_confidence(p, lower, upper, quality_score)
    conservative_edge = (
        conservative_p - ask_value - taker_fee_per_share(ask_value, rate))
    return bool(
        confidence + 1e-12 >= float(runtime.quant.min_confidence)
        and conservative_edge + 1e-12
        >= required_entry_edge(runtime, seconds)
        and displacement + 1e-12
        >= float(runtime.quant.min_displacement_frac)
    )


def _production_policy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose at most one production-timed normal-entry decision per market.

    Outcome calibration is evaluated at every horizon, but PnL must not collect
    several mutually exclusive trades from one five-minute market. Production
    holds until ``planned_entry_secs`` and then can take one normal entry.
    """
    def sort_key(row: dict[str, Any]) -> tuple:
        try:
            seconds = float(row.get("seconds_remaining"))
            seconds = seconds if math.isfinite(seconds) else -math.inf
        except (TypeError, ValueError, OverflowError):
            seconds = -math.inf
        try:
            sample_id = int(row.get("sample_id") or 0)
        except (TypeError, ValueError, OverflowError):
            sample_id = 0
        return (
            str(row.get("expiry_et") or ""),
            str(row.get("market_id") or ""),
            -seconds,
            sample_id,
        )

    chosen: dict[str, dict[str, Any]] = {}
    ordered = sorted(
        (row for row in rows if isinstance(row, dict)),
        key=sort_key)
    for row in ordered:
        try:
            seconds = float(row.get("seconds_remaining"))
        except (TypeError, ValueError, OverflowError):
            continue
        if (isinstance(row.get("seconds_remaining"), bool)
                or not math.isfinite(seconds)):
            continue
        market_id = str(row.get("market_id") or "")
        if (not market_id or market_id in chosen
                or not _row_has_strong_candidate_signal(row)):
            continue
        chosen[market_id] = row
    return sorted(chosen.values(), key=lambda row: (
        str(row.get("expiry_et") or ""), str(row.get("market_id") or "")))


def validation_passed(metrics: dict[str, Any], unique_markets: int,
                      cfg: ValidationConfig) -> tuple[bool, list[str]]:
    failures = []
    if unique_markets < cfg.min_markets:
        failures.append(f"{unique_markets} markets < required {cfg.min_markets}")
    if metrics.get("brier_improvement", -math.inf) < cfg.min_brier_improvement:
        failures.append("candidate did not materially beat market Brier")
    if metrics.get("logloss_improvement", -math.inf) <= 0:
        failures.append("candidate did not beat market log loss")
    if metrics.get("candidate_ece", math.inf) > metrics.get("market_ece", math.inf) + 0.01:
        failures.append("candidate calibration error is worse than market")
    if metrics.get("traded_markets", 0) < max(100, cfg.test_markets):
        failures.append("too few executable out-of-sample trades")
    low = metrics.get("net_return_ci95_low")
    if low is None or not math.isfinite(float(low)) or float(low) <= 0:
        failures.append("net PnL 95% bootstrap lower bound is not positive")
    return not failures, failures


def _fit_final(rows: list[dict[str, Any]], cfg: ValidationConfig) -> dict[str, HorizonModel]:
    models = {}
    for horizon in HORIZONS:
        hrows = [row for row in rows if row.get("horizon") == horizon]
        if len(hrows) >= 50:
            models[horizon] = fit_horizon_model(
                hrows, l2=cfg.l2, boost_rounds=cfg.boost_rounds,
                recency_half_life=cfg.recency_half_life,
                min_leaf=max(10, min(30, len(hrows) // 20)))
    return models


def _feature_reference(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reference = {}
    for name in FEATURE_NAMES:
        values = []
        for row in rows:
            try:
                raw = (row.get("features") or {}).get(name)
                if isinstance(raw, bool):
                    continue
                value = float(raw)
            except (AttributeError, TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value):
                values.append(value)
        if not values:
            continue
        array = np.asarray(values, dtype=float)
        unique = np.unique(array)
        if len(unique) <= 20:
            edges = [float((left + right) / 2.0)
                     for left, right in zip(unique[:-1], unique[1:])]
            method = "discrete_midpoints"
        else:
            raw_edges = np.quantile(array, np.linspace(0.1, 0.9, 9))
            minimum, maximum = float(array.min()), float(array.max())
            edges = sorted({float(value) for value in raw_edges
                            if minimum < float(value) < maximum})
            method = "quantile"
        counts = [0] * (len(edges) + 1)
        for value in array:
            counts[bisect.bisect_right(edges, float(value))] += 1
        reference[name] = {
            "count": len(values), "mean": float(array.mean()),
            "std": float(max(array.std(), 1e-9)),
            "quantiles": [float(value) for value in np.quantile(
                array, np.linspace(0.0, 1.0, 11))],
            "bin_method": method,
            "bin_edges": edges,
            "bin_proportions": [count / len(array) for count in counts],
        }
    return reference


def _execution_rows(db_path: str | Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        trades = conn.execute(
            "SELECT * FROM trades WHERE status IN "
            "('OPEN','OPEN_RECOVERED','SETTLED','REJECTED','ORDER_UNKNOWN') ORDER BY ts_et ASC").fetchall()
        shadows = conn.execute(
            "SELECT market_id,ts_et,features_json FROM shadow_predictions ORDER BY ts_et ASC").fetchall()
    finally:
        conn.close()
    by_market: dict[str, list[sqlite3.Row]] = {}
    for row in shadows:
        by_market.setdefault(str(row["market_id"]), []).append(row)
    output = []
    for trade in trades:
        candidates = by_market.get(str(trade["market_id"]), [])
        if not candidates:
            continue
        trade_epoch = _iso_epoch(trade["ts_et"])
        if trade_epoch is None:
            continue
        eligible = [(epoch, item) for item in candidates
                    if (epoch := _iso_epoch(item["ts_et"])) is not None
                    and epoch <= trade_epoch + 1e-6]
        if not eligible:
            continue
        nearest = max(eligible, key=lambda pair: pair[0])[1]
        try:
            payload = json.loads(nearest["features_json"] or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        features = payload.get("execution") or {}
        if not isinstance(features, dict):
            continue
        filled = str(trade["status"]).upper() in {"OPEN", "OPEN_RECOVERED", "SETTLED"}
        output.append({"market_id": trade["market_id"], "ts_et": trade["ts_et"],
                       "features": features, "filled": filled})
    return output


def _iso_epoch(value: str) -> Optional[float]:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return None
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def validate_execution(db_path: str | Path, artifact_path: str | Path,
                       cfg: ValidationConfig,
                       model_run_id: Optional[str] = None) -> dict[str, Any]:
    _validate_config(cfg)
    rows = _execution_rows(db_path)
    model_run_id = model_run_id or uuid.uuid4().hex
    unique = len({row["market_id"] for row in rows})
    result: dict[str, Any] = {"attempts": len(rows), "markets": unique, "validated": False}
    if len(rows) < cfg.min_execution_attempts:
        result["reason"] = f"need {cfg.min_execution_attempts} actual attempts; have {len(rows)}"
        return result
    market_first: dict[str, float] = {}
    for row in rows:
        epoch = _iso_epoch(row["ts_et"])
        if epoch is not None:
            market_first.setdefault(str(row["market_id"]), epoch)
    markets = [market for market, _ in sorted(
        market_first.items(), key=lambda item: (item[1], item[0]))]
    cut = max(1, min(len(markets) - 1, int(len(markets) * 0.75)))
    train_ids = set(markets[:cut])
    test_ids = set(markets[cut:])
    train = [row for row in rows if str(row["market_id"]) in train_ids]
    test = [row for row in rows if str(row["market_id"]) in test_ids]
    result.update({"train_markets": len(train_ids), "test_markets": len(test_ids)})
    if not train or not test:
        result["reason"] = "execution holdout needs distinct train and test markets"
        return result
    try:
        model = ExecutionModelV2.fit(train)
    except ValueError as exc:
        result["reason"] = str(exc)
        return result
    pred, labels = [], []
    for row in test:
        vector, coverage = execution_vector(row["features"])
        if coverage >= 0.80:
            pred.append(model.predict(vector))
            labels.append(int(bool(row["filled"])))
    candidate_brier = brier(pred, labels)
    baseline = sum(int(bool(row["filled"])) for row in train) / len(train)
    baseline_brier = brier([baseline] * len(labels), labels)
    if (len(labels) < 50 or not math.isfinite(candidate_brier)
            or not math.isfinite(baseline_brier)):
        result.update({
            "test_attempts": len(labels),
            "candidate_brier": _json_safe(candidate_brier),
            "baseline_brier": _json_safe(baseline_brier),
            "reason": "need at least 50 complete execution holdout rows",
        })
        return result
    validated = (len(labels) >= 50 and candidate_brier + 0.002 < baseline_brier)
    result.update({"test_attempts": len(labels), "candidate_brier": candidate_brier,
                   "baseline_brier": baseline_brier, "validated": validated})
    ExecutionModelV2.save(artifact_path, model, {
        "model_version": "execution-v2", "validated": validated,
        "model_run_id": model_run_id,
        "live_approved": False, "trained_attempts": len(train),
        "test_attempts": len(labels), "validation": result,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    return result


def run_validation(db_path: str | Path = DB_PATH,
                   artifact_path: str | Path | None = None,
                   execution_artifact: str | Path | None = None,
                   cfg: Optional[ValidationConfig] = None) -> dict[str, Any]:
    cfg = cfg or ValidationConfig.defaults()
    _validate_config(cfg)
    artifact_path = artifact_path or get_config().learning.model_artifact
    execution_artifact = execution_artifact or get_config().learning.execution_artifact
    model_run_id = uuid.uuid4().hex
    builder = DatasetBuilder(db_path)
    all_rows = [
        row for row in builder.load_rows(
            official_only=True, require_quality=True)
        if has_required_global_flow(row.get("features") or {})
    ]
    rows = builder.one_row_per_market_horizon(all_rows)
    unique_markets = len({row["market_id"] for row in rows})
    scored: list[dict[str, Any]] = []
    policy_scored: list[dict[str, Any]] = []
    fold_count = 0
    for train, test in purged_folds(rows, cfg):
        fold_count += 1
        models = _fit_fold_models(train, cfg)
        scored.extend(_score_rows(models, test))
        test_ids = {str(row.get("market_id") or "") for row in test}
        policy_test = [
            row for row in all_rows
            if str(row.get("market_id") or "") in test_ids
        ]
        policy_scored.extend(_score_rows(models, policy_test))
    metrics = aggregate_scores(
        scored, cfg, policy_scored=policy_scored) if scored else {
        "rows": 0, "markets": 0, "brier_improvement": math.nan,
        "logloss_improvement": math.nan, "traded_markets": 0,
        "net_return_ci95_low": math.nan,
    }
    passed, failures = validation_passed(metrics, unique_markets, cfg)
    models = _fit_final(rows, cfg) if rows else {}
    metadata = {
        "model_version": "market-relative-v4-synchronized",
        "validated": bool(passed and models),
        "model_run_id": model_run_id,
        "live_approved": False, "shadow_approved": bool(passed and models),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_markets": unique_markets, "training_rows": len(rows),
        "training_tick_rows": len(all_rows),
        "policy_replay_rows": len(policy_scored),
        "walkforward_folds": fold_count, "validation": _json_safe(metrics),
        "feature_reference": _feature_reference(rows),
        "quality_contract": {
            "official_settlements_only": True,
            "synchronized_decision_books": True,
            "point_in_time_snapshot_required": True,
            "production_first_strong_read_replay": True,
            "limits": quality_limits_from_config(get_config()),
        },
        "validation_failures": failures,
        "note": "Live approval is intentionally separate; run shadow monitoring first.",
    }
    if models:
        ProbabilityModel.save(artifact_path, models, metadata)
    execution = validate_execution(
        db_path, execution_artifact, cfg, model_run_id=model_run_id)
    probability_validated = bool(metadata["validated"])
    execution_validated = bool(execution.get("validated"))
    result_failures = list(failures)
    if not execution_validated:
        result_failures.append(
            "execution validation failed: "
            + str(execution.get("reason") or "holdout did not beat baseline"))
    result = {"validated": probability_validated and execution_validated,
              "probability_validated": probability_validated,
              "execution_validated": execution_validated,
              "artifact": str(artifact_path),
              "models": sorted(models), "markets": unique_markets,
              "rows": len(rows), "folds": fold_count,
              "metrics": _json_safe(metrics),
              "failures": result_failures, "execution": execution,
              "audit_recorded": False}
    # Use a standalone handle so this CLI never mutates the process singleton.
    audit_db = None
    try:
        audit_db = Database(str(db_path))
        # Record the complete pair result. A probability model cannot be promoted
        # when its independently trained execution artifact failed or is absent.
        result["audit_recorded"] = True
        audit_db.record_model_validation(
            model_version="market-relative-v4-synchronized",
            model_run_id=model_run_id, artifact_path=str(artifact_path),
            status="PASSED" if result["validated"] else "FAILED",
            train_markets=unique_markets, test_markets=int(metrics.get("markets") or 0),
            metrics_json=result, notes="; ".join(result_failures))
        audit_db.close()
        audit_db = None
    except Exception as exc:
        result["audit_recorded"] = False
        result["validated"] = False
        result["failures"] = [
            *result["failures"],
            f"validation audit persistence failed: {type(exc).__name__}",
        ]
        if audit_db is not None:
            try:
                audit_db.close()
            except Exception as close_exc:
                result["failures"].append(
                    f"validation database close failed: {type(close_exc).__name__}")
    return result


def _main() -> None:
    defaults = ValidationConfig.defaults()
    parser = argparse.ArgumentParser(description="Run purged QPX v4 synchronized walk-forward validation")
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--artifact", default=str(get_config().learning.model_artifact))
    parser.add_argument("--execution-artifact", default=str(get_config().learning.execution_artifact))
    parser.add_argument("--min-markets", type=int, default=defaults.min_markets)
    parser.add_argument("--min-train", type=int, default=defaults.min_train_markets)
    parser.add_argument("--test-markets", type=int, default=defaults.test_markets)
    parser.add_argument("--bootstrap", type=int, default=defaults.bootstrap_rounds)
    args = parser.parse_args()
    cfg = ValidationConfig(
        min_markets=args.min_markets, min_train_markets=args.min_train,
        test_markets=args.test_markets, bootstrap_rounds=args.bootstrap)
    try:
        result = run_validation(args.db, args.artifact, args.execution_artifact, cfg)
    except (OSError, sqlite3.Error, RuntimeError, TypeError, ValueError) as exc:
        result = {
            "validated": False,
            "error": f"validation failed: {type(exc).__name__}: {exc}",
        }
    print(json.dumps(
        _json_safe(result), indent=2, sort_keys=True, default=str,
        allow_nan=False))
    raise SystemExit(0 if result["validated"] else 2)


if __name__ == "__main__":
    _main()
