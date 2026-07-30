"""Regression coverage for analysis-only next-market projections."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import conftest  # noqa: F401
del conftest

from market_outlook import build_next_market_outlook


def _prediction(score: float = 0.8, coherence: float = 0.75):
    end = datetime(2026, 7, 30, 12, 5, tzinfo=timezone.utc)
    return SimpleNamespace(
        market=SimpleNamespace(market_id="current", expiration_et=end),
        current_btc=65000.0,
        expected_resolution=65025.0,
        ensemble_score=score,
        coherence=coherence,
        features=SimpleNamespace(seconds_remaining=240.0, volatility=0.0001),
    )


def test_current_close_becomes_estimated_next_ptb_and_times_are_contiguous():
    pred = _prediction()
    outlook = build_next_market_outlook(
        pred, market_seconds=300, tilt_k=1.0,
        unvalidated_tilt_scale=0.05, signal_validated=False,
        generated_et=pred.market.expiration_et - timedelta(seconds=240))
    assert outlook.estimated_next_ptb == pred.expected_resolution
    assert outlook.next_market_starts_et == pred.market.expiration_et
    assert outlook.next_market_ends_et == (
        pred.market.expiration_et + timedelta(seconds=300))


def test_positive_and_negative_signals_create_matching_next_outcomes():
    up = build_next_market_outlook(
        _prediction(score=0.8), market_seconds=300, tilt_k=1.0,
        unvalidated_tilt_scale=0.05, signal_validated=True)
    down = build_next_market_outlook(
        _prediction(score=-0.8), market_seconds=300, tilt_k=1.0,
        unvalidated_tilt_scale=0.05, signal_validated=True)
    assert up.next_prediction == "UP"
    assert up.estimated_next_close > up.estimated_next_ptb
    assert down.next_prediction == "DOWN"
    assert down.estimated_next_close < down.estimated_next_ptb
    assert abs(up.next_p_up + up.next_p_down - 1.0) < 1e-12


def test_unvalidated_next_outlook_is_shrunk_and_labelled_preliminary():
    pred = _prediction()
    preliminary = build_next_market_outlook(
        pred, market_seconds=300, tilt_k=1.0,
        unvalidated_tilt_scale=0.05, signal_validated=False,
        trusted=False, readiness_reason="global flow incomplete")
    validated = build_next_market_outlook(
        pred, market_seconds=300, tilt_k=1.0,
        unvalidated_tilt_scale=0.05, signal_validated=True)
    assert abs(preliminary.next_p_up - 0.5) < abs(validated.next_p_up - 0.5)
    assert preliminary.trusted is False
    assert preliminary.readiness_reason == "global flow incomplete"


def test_standby_identity_and_market_probability_are_advisory_metadata():
    outlook = build_next_market_outlook(
        _prediction(), market_seconds=300, tilt_k=1.0,
        unvalidated_tilt_scale=0.05, signal_validated=False,
        standby_market_id="next-market", standby_market_p_up=0.54)
    assert outlook.standby_market_id == "next-market"
    assert outlook.standby_market_p_up == 0.54
