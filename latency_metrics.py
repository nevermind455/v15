"""Bounded, monotonic latency telemetry for market data and execution.

The registry deliberately stores only durations and counters.  It never accepts
headers, credentials, signed orders, private keys, or raw payloads.  Samples are
bounded so telemetry cannot become an availability problem during a long run.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextvars import ContextVar, Token
import math
import statistics
import threading
import time
from typing import Any, Deque, Optional


# One task-local mutable timing record avoids six extra ContextVar writes per
# market frame. Each begin call allocates its own [feed, receive, decode,
# normalize] record, so concurrent feed tasks remain isolated.
_FRAME: ContextVar[list[Any] | None] = ContextVar("qpx_ws_frame", default=None)


def _percentile(values: list[int], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * min(1.0, max(0.0, quantile))
    lower = int(rank)
    upper = min(len(ordered) - 1, lower + 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


class LatencyRegistry:
    """Thread-safe bounded histograms and integer counters."""

    def __init__(self, sample_limit: int = 20_000) -> None:
        self.sample_limit = max(100, int(sample_limit))
        self._samples: dict[str, Deque[int]] = defaultdict(
            lambda: deque(maxlen=self.sample_limit))
        self._counters: dict[str, int] = defaultdict(int)
        self._gauges: dict[str, float] = {}
        self._lock = threading.RLock()
        self._last_state_update_ns: Optional[int] = None
        self._last_decision_ns: Optional[int] = None

    def observe_ns(self, name: str, duration_ns: int | float) -> None:
        try:
            value = int(duration_ns)
        except (TypeError, ValueError, OverflowError):
            return
        if value < 0:
            return
        with self._lock:
            self._samples[str(name)].append(value)

    def interval(self, name: str, start_ns: int, end_ns: Optional[int] = None) -> int:
        finish = time.monotonic_ns() if end_ns is None else int(end_ns)
        self.observe_ns(name, finish - int(start_ns))
        return finish

    def increment(self, name: str, amount: int = 1) -> None:
        try:
            value = int(amount)
        except (TypeError, ValueError, OverflowError):
            return
        with self._lock:
            self._counters[str(name)] += value

    def set_gauge(self, name: str, value: float) -> None:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return
        if math.isfinite(number):
            with self._lock:
                self._gauges[str(name)] = number

    def mark_state_update(self, when_ns: Optional[int] = None) -> int:
        stamp = time.monotonic_ns() if when_ns is None else int(when_ns)
        with self._lock:
            self._last_state_update_ns = stamp
        return stamp

    def state_update_to(self, end_ns: int, name: str = "state_update_to_features") -> None:
        with self._lock:
            start = self._last_state_update_ns
        if start is not None and end_ns >= start:
            self.observe_ns(name, end_ns - start)

    def mark_decision(self, when_ns: Optional[int] = None) -> int:
        stamp = time.monotonic_ns() if when_ns is None else int(when_ns)
        with self._lock:
            self._last_decision_ns = stamp
        return stamp

    def decision_to(self, end_ns: int, name: str = "decision_to_final_risk") -> None:
        with self._lock:
            start = self._last_decision_ns
        if start is not None and end_ns >= start:
            self.observe_ns(name, end_ns - start)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = {name: list(values) for name, values in self._samples.items()}
            counters = dict(self._counters)
            gauges = dict(self._gauges)
        stages: dict[str, dict[str, float | int]] = {}
        for name, values in samples.items():
            if not values:
                continue
            stages[name] = {
                "count": len(values),
                "median_us": round(statistics.median(values) / 1_000.0, 3),
                "p95_us": round(_percentile(values, 0.95) / 1_000.0, 3),
                "p99_us": round(_percentile(values, 0.99) / 1_000.0, 3),
                "max_us": round(max(values) / 1_000.0, 3),
            }
        return {"stages": stages, "counters": counters, "gauges": gauges}

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._counters.clear()
            self._gauges.clear()
            self._last_state_update_ns = None
            self._last_decision_ns = None


_REGISTRY = LatencyRegistry()


def get_latency_registry() -> LatencyRegistry:
    return _REGISTRY


def begin_ws_frame(feed: str, received_ns: Optional[int] = None) -> Token:
    stamp = time.monotonic_ns() if received_ns is None else int(received_ns)
    return _FRAME.set([str(feed), stamp, None, None])


def end_ws_frame(token: Token) -> None:
    _FRAME.reset(token)


def mark_json_decoded() -> int:
    now = time.monotonic_ns()
    frame = _FRAME.get()
    if frame is None:
        return now
    if frame[2] is None:
        _REGISTRY.observe_ns("socket_receive_to_json_decoded", now - frame[1])
        frame[2] = now
    return now


def mark_malformed_frame() -> None:
    frame = _FRAME.get()
    feed = frame[0] if frame else "unknown"
    _REGISTRY.increment("malformed_frames")
    _REGISTRY.increment(f"feed.{feed}.malformed_frames")


def mark_normalized() -> int:
    now = time.monotonic_ns()
    frame = _FRAME.get()
    if frame is None:
        return now
    decoded = frame[2]
    if decoded is not None and frame[3] is None:
        _REGISTRY.observe_ns("json_decoded_to_normalized", now - decoded)
    frame[3] = now
    return now


def mark_shared_state_updated() -> int:
    now = time.monotonic_ns()
    frame = _FRAME.get()
    normalized = frame[3] if frame is not None else None
    if normalized is not None:
        _REGISTRY.observe_ns("normalized_to_shared_state", now - normalized)
    return _REGISTRY.mark_state_update(now)


async def event_loop_lag_monitor(stop: asyncio.Event, interval: float = 0.05) -> None:
    """Sample scheduler lag with a monotonic deadline until ``stop`` is set."""
    cadence = min(1.0, max(0.005, float(interval)))
    target = time.monotonic_ns() + int(cadence * 1e9)
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=cadence)
        except asyncio.TimeoutError:
            now = time.monotonic_ns()
            _REGISTRY.observe_ns("event_loop_lag", max(0, now - target))
            target = now + int(cadence * 1e9)


__all__ = [
    "LatencyRegistry", "begin_ws_frame", "end_ws_frame",
    "event_loop_lag_monitor", "get_latency_registry", "mark_json_decoded",
    "mark_malformed_frame", "mark_normalized", "mark_shared_state_updated",
]
