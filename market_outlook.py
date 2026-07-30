"""Analysis-only projection for the contiguous next BTC five-minute market."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

from config import now_et


@dataclass(frozen=True)
class NextMarketOutlook:
    current_market_id: str
    generated_et: datetime
    current_market_ends_et: datetime
    seconds_to_current_end: float
    current_btc: float
    estimated_current_close: float
    next_market_starts_et: datetime
    next_market_ends_et: datetime
    estimated_next_ptb: float
    estimated_next_close: float
    next_prediction: str
    next_p_up: float
    confidence: float
    standby_market_id: str = ""
    standby_market_p_up: Optional[float] = None
    trusted: bool = False
    readiness_reason: str = ""

    @property
    def next_p_down(self) -> float:
        return 1.0 - self.next_p_up


def build_next_market_outlook(
        pred: Any, *, market_seconds: float, tilt_k: float,
        unvalidated_tilt_scale: float, signal_validated: bool,
        standby_market_id: str = "",
        standby_market_p_up: Optional[float] = None,
        trusted: bool = False, readiness_reason: str = "",
        generated_et: Optional[datetime] = None) -> NextMarketOutlook:
    """Project the current close and following window without trading it.

    The next official PTB does not exist until that market opens. Its estimate
    is therefore the current market's estimated terminal BTC price. The next
    direction uses only the already-computed ensemble tilt around a neutral
    50/50 prior; an unvalidated signal is heavily shrunk exactly as it is in the
    live model.
    """
    try:
        current_market = pred.market
        current_market_id = str(current_market.market_id)
        current_end = current_market.expiration_et
        seconds = max(0.0, float(pred.features.seconds_remaining))
        current_btc = float(pred.current_btc)
        estimated_current_close = float(pred.expected_resolution)
        score = float(pred.ensemble_score)
        coherence = float(pred.coherence)
        horizon = float(market_seconds)
        volatility = float(pred.features.volatility)
        tilt = float(tilt_k)
        shrink = float(unvalidated_tilt_scale)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid next-market outlook inputs") from exc
    finite = (
        seconds, current_btc, estimated_current_close, score, coherence,
        horizon, volatility, tilt, shrink,
    )
    if (not isinstance(current_end, datetime)
            or not current_market_id
            or not all(math.isfinite(value) for value in finite)
            or current_btc <= 0.0 or estimated_current_close <= 0.0
            or horizon <= 0.0 or volatility < 0.0 or tilt <= 0.0
            or not 0.0 <= shrink <= 1.0):
        raise ValueError("invalid next-market outlook inputs")

    score = max(-1.0, min(1.0, score))
    coherence = max(0.0, min(1.0, coherence))
    trust = 1.0 if signal_validated else shrink
    logit = tilt * score * coherence * trust
    next_p_up = 1.0 / (1.0 + math.exp(-logit))
    next_p_up = max(0.02, min(0.98, next_p_up))
    prediction = "UP" if next_p_up >= 0.5 else "DOWN"
    confidence = max(0.0, min(1.0, 2.0 * abs(next_p_up - 0.5)))

    estimated_next_ptb = estimated_current_close
    drift = (
        score * volatility * estimated_next_ptb
        * math.sqrt(min(horizon, 300.0)))
    band = 0.02 * estimated_next_ptb
    estimated_next_close = (
        estimated_next_ptb + max(-band, min(band, drift)))
    next_start = current_end
    next_end = next_start + timedelta(seconds=horizon)

    standby_probability = None
    if standby_market_p_up is not None:
        try:
            value = float(standby_market_p_up)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if math.isfinite(value) and 0.0 < value < 1.0:
            standby_probability = value

    return NextMarketOutlook(
        current_market_id=current_market_id,
        generated_et=generated_et or now_et(),
        current_market_ends_et=current_end,
        seconds_to_current_end=seconds,
        current_btc=current_btc,
        estimated_current_close=estimated_current_close,
        next_market_starts_et=next_start,
        next_market_ends_et=next_end,
        estimated_next_ptb=estimated_next_ptb,
        estimated_next_close=estimated_next_close,
        next_prediction=prediction,
        next_p_up=next_p_up,
        confidence=confidence,
        standby_market_id=str(standby_market_id or ""),
        standby_market_p_up=standby_probability,
        trusted=bool(trusted),
        readiness_reason=str(readiness_reason or "")[:500],
    )


__all__ = ["NextMarketOutlook", "build_next_market_outlook"]
