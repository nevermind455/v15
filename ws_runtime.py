"""Reusable bounded WebSocket connection state and validation primitives."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import secrets
import time
from typing import Any, Optional

from latency_metrics import get_latency_registry


_JITTER_RNG = secrets.SystemRandom()


@dataclass
class FeedRuntimeState:
    endpoint: str = ""
    phase: str = "DISCONNECTED"
    connection_generation: int = 0
    consecutive_valid: int = 0
    reconnects: int = 0
    valid_messages: int = 0
    control_messages: int = 0
    malformed_frames: int = 0
    oversized_frames: int = 0
    stale_frames: int = 0
    future_frames: int = 0
    duplicate_frames: int = 0
    out_of_order_frames: int = 0
    sequence_gaps: int = 0
    estimated_trade_loss: int = 0
    snapshots_coalesced: int = 0
    queue_pressure_events: int = 0
    last_frame_monotonic_ns: int = 0
    last_valid_monotonic_ns: int = 0


class WebSocketRuntimeRegistry:
    def __init__(self) -> None:
        self._feeds: dict[str, FeedRuntimeState] = {}

    def state(self, feed: str) -> FeedRuntimeState:
        return self._feeds.setdefault(str(feed), FeedRuntimeState())

    def connecting(self, feed: str, endpoint: str) -> FeedRuntimeState:
        state = self.state(feed)
        state.phase = "CONNECTING"
        state.endpoint = str(endpoint)
        state.connection_generation += 1
        state.consecutive_valid = 0
        return state

    def frame(self, feed: str) -> None:
        self.state(feed).last_frame_monotonic_ns = time.monotonic_ns()

    def valid(self, feed: str) -> int:
        state = self.state(feed)
        state.phase = "LIVE"
        state.valid_messages += 1
        state.consecutive_valid += 1
        state.last_valid_monotonic_ns = time.monotonic_ns()
        return state.consecutive_valid

    def control(self, feed: str) -> None:
        self.state(feed).control_messages += 1

    def disconnected(self, feed: str) -> None:
        state = self.state(feed)
        state.phase = "DISCONNECTED"
        state.reconnects += 1
        state.consecutive_valid = 0
        get_latency_registry().increment("reconnects")
        get_latency_registry().increment(f"feed.{feed}.reconnects")

    def count(self, feed: str, field: str, amount: int = 1) -> None:
        state = self.state(feed)
        if not hasattr(state, field):
            raise AttributeError(field)
        setattr(state, field, int(getattr(state, field)) + int(amount))
        get_latency_registry().increment(field, amount)
        get_latency_registry().increment(f"feed.{feed}.{field}", amount)

    def snapshot(self) -> dict[str, Any]:
        return {
            "feeds": {name: asdict(state) for name, state in sorted(self._feeds.items())},
            "latency": get_latency_registry().snapshot(),
        }

    def reset(self) -> None:
        self._feeds.clear()


class ReconnectBackoff:
    """Bounded exponential backoff that recovers only after real data."""

    def __init__(self, base: float, maximum: float, jitter: float,
                 recovery_messages: int) -> None:
        self.base = max(0.01, float(base))
        self.maximum = max(self.base, float(maximum))
        self.jitter = min(1.0, max(0.0, float(jitter)))
        self.recovery_messages = max(2, int(recovery_messages))
        self.current = self.base
        self.valid_messages = 0

    def connected(self) -> None:
        self.valid_messages = 0

    def valid_data(self) -> bool:
        self.valid_messages += 1
        if self.valid_messages >= self.recovery_messages:
            self.current = self.base
            return True
        return False

    def next_delay(self) -> float:
        centre = self.current
        span = centre * self.jitter
        delay = _JITTER_RNG.uniform(max(0.0, centre - span), centre + span)
        self.current = min(self.maximum, centre * 2.0)
        self.valid_messages = 0
        return min(self.maximum, delay)


class SequenceTracker:
    """Monotonic sequence classifier; caller decides whether a gap needs resync."""

    def __init__(self) -> None:
        self.last: Optional[int] = None

    def reset(self) -> None:
        self.last = None

    def check(self, value: Any) -> tuple[str, int]:
        try:
            current = int(value)
        except (TypeError, ValueError, OverflowError):
            return "invalid", 0
        if current < 0:
            return "invalid", 0
        previous = self.last
        if previous is None:
            self.last = current
            return "first", 0
        if current == previous:
            return "duplicate", 0
        if current < previous:
            return "out_of_order", 0
        self.last = current
        missing = max(0, current - previous - 1)
        return ("gap" if missing else "next"), missing


def validate_text_frame(raw: Any, max_bytes: int, feed: str,
                        registry: WebSocketRuntimeRegistry) -> Optional[str]:
    """Return strict UTF-8 text within the configured cap, else ``None``."""
    if isinstance(raw, bytes):
        if len(raw) > max_bytes:
            registry.count(feed, "oversized_frames")
            return None
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            registry.count(feed, "malformed_frames")
            return None
    elif isinstance(raw, str):
        text = raw
        try:
            encoded_size = len(text.encode("utf-8", errors="strict"))
        except UnicodeError:
            registry.count(feed, "malformed_frames")
            return None
        if encoded_size > max_bytes:
            registry.count(feed, "oversized_frames")
            return None
    else:
        registry.count(feed, "malformed_frames")
        return None
    registry.frame(feed)
    return text


def finite_timestamp_relation(event_ts: Any, receipt_ts: float, *,
                              max_lag: float, max_future: float) -> str:
    try:
        event = float(event_ts)
        receipt = float(receipt_ts)
    except (TypeError, ValueError, OverflowError):
        return "invalid"
    if not math.isfinite(event) or not math.isfinite(receipt):
        return "invalid"
    if event > receipt + max(0.0, float(max_future)):
        return "future"
    if receipt - event > max(0.0, float(max_lag)):
        return "stale"
    return "valid"


_WS_RUNTIME = WebSocketRuntimeRegistry()


def get_ws_runtime() -> WebSocketRuntimeRegistry:
    return _WS_RUNTIME


__all__ = [
    "FeedRuntimeState", "ReconnectBackoff", "SequenceTracker",
    "WebSocketRuntimeRegistry", "finite_timestamp_relation", "get_ws_runtime",
    "validate_text_frame",
]
