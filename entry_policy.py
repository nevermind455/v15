"""Shared normal-entry timing and signal policy.

The scheduler and shadow evaluator must make the same decision about when a
candidate is eligible to reach risk/execution checks. Keeping these pure helpers
outside either department prevents research policy from drifting away from the
runtime loop.
"""
from __future__ import annotations

import math
from typing import Any


def interval_model_confidence(p_up: float, lower_up: float, upper_up: float,
                              data_quality: float) -> float:
    """Production candidate confidence from probability, interval, and quality."""
    try:
        p = float(p_up)
        lower = float(lower_up)
        upper = float(upper_up)
        quality = float(data_quality)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if (not all(math.isfinite(value) for value in (p, lower, upper, quality))
            or not 0.0 < lower <= p <= upper < 1.0
            or not 0.0 <= quality <= 1.0):
        return 0.0
    decisiveness = 2.0 * abs(p - 0.5)
    interval_quality = max(0.0, 1.0 - (upper - lower))
    return max(
        0.0, min(1.0, decisiveness * interval_quality
                 * (0.7 + 0.3 * quality)))


def required_entry_edge(cfg: Any, seconds_remaining: float) -> float:
    q = cfg.quant
    c = cfg.cycle
    hi, lo = float(c.trade_window_open), float(c.trade_window_close)
    if hi <= lo:
        return float(q.min_edge)
    frac = max(0.0, min(1.0, (float(seconds_remaining) - lo) / (hi - lo)))
    return float(q.min_edge) + (float(q.edge_open) - float(q.min_edge)) * frac


def displacement_fraction(pred: Any) -> float:
    try:
        current = float(pred.current_btc)
        distance = float(pred.distance)
    except (AttributeError, TypeError, ValueError):
        return math.nan
    if not math.isfinite(current) or current <= 0.0 or not math.isfinite(distance):
        return math.nan
    return abs(distance) / current


def entry_time_ready(cfg: Any, seconds_remaining: float) -> bool:
    try:
        seconds = float(seconds_remaining)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(seconds):
        return False
    planned = min(float(cfg.cycle.planned_entry_secs),
                  float(cfg.cycle.trade_window_open))
    return float(cfg.cycle.trade_window_close) <= seconds <= planned


def forced_entry_deadline_state(
        cfg: Any, seconds_remaining: float, *, eligible: bool,
        pre_deadline_ready: bool, ready_now: bool) -> str:
    """Return WAIT, DUE, MISSED, or DISABLED for a hard forced-entry deadline.

    Readiness must have passed before the configured instant and must pass again
    at the instant. Once MISSED, the scheduler latches that result for the rest
    of the market so a later recovery can never create a late entry.
    """
    try:
        seconds = float(seconds_remaining)
        market_seconds = float(cfg.cycle.market_seconds)
        force_after = float(cfg.cycle.force_entry_after_secs)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return "DISABLED"
    if (not eligible or not all(math.isfinite(value) for value in (
            seconds, market_seconds, force_after))
            or force_after <= 0.0 or force_after >= market_seconds):
        return "DISABLED"
    target_remaining = market_seconds - force_after
    if seconds > target_remaining:
        return "WAIT"
    if pre_deadline_ready and ready_now:
        return "DUE"
    return "MISSED"


def strong_entry_signal(pred: Any, cfg: Any,
                        seconds_remaining: float) -> tuple[bool, str]:
    try:
        confidence = float(pred.confidence)
        edge = float(
            pred.conservative_edge
            if getattr(pred, "using_validated_model", False)
            and getattr(pred, "conservative_edge", None) is not None
            else pred.expected_value)
        seconds = float(seconds_remaining)
    except (AttributeError, TypeError, ValueError):
        return False, "invalid entry signal"
    displacement = displacement_fraction(pred)
    required = required_entry_edge(cfg, seconds)
    if not math.isfinite(confidence) or not math.isfinite(edge):
        return False, "non-finite confidence/edge"
    if not math.isfinite(displacement):
        return False, "invalid displacement"
    if confidence < float(cfg.quant.min_confidence):
        return False, (f"confidence {confidence:.3f} < "
                       f"{float(cfg.quant.min_confidence):.3f}")
    if edge < required:
        return False, f"entry edge {edge:+.4f} < required {required:.4f}"
    if displacement < float(cfg.quant.min_displacement_frac):
        return False, (f"displacement {displacement:.5%} < "
                       f"{float(cfg.quant.min_displacement_frac):.5%}")
    return True, "entry signal ready"


__all__ = [
    "displacement_fraction", "entry_time_ready",
    "forced_entry_deadline_state", "required_entry_edge",
    "interval_model_confidence", "strong_entry_signal",
]
