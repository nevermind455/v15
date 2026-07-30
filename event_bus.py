"""
event_bus.py — Lightweight async pub/sub for inter-department messaging.

Departments publish typed events; other departments subscribe with async
handlers. Handlers run concurrently and are isolated: one failing handler is
logged and never blocks the others or the publisher.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

from config import now_et
from logger import get_logger

log = get_logger("system")


class EventType(str, Enum):
    MARKET_DISCOVERED = "market_discovered"
    TICK_RECEIVED = "tick_received"
    ORDERBOOK_UPDATED = "orderbook_updated"
    SIGNAL_GENERATED = "signal_generated"
    RISK_DECISION_MADE = "risk_decision_made"
    TRADE_EXECUTED = "trade_executed"
    SETTLEMENT_RECEIVED = "settlement_received"
    PORTFOLIO_UPDATED = "portfolio_updated"
    ERROR_DETECTED = "error_detected"
    RECOVERY_COMPLETED = "recovery_completed"
    # Sanitized hint from the authenticated user channel. Execution treats it as
    # a trigger for authoritative REST reconciliation, never as final accounting.
    USER_ORDER_UPDATE = "user_order_update"
    # High-rate normalized telemetry. Subscribers must enqueue and return; the
    # EventRecorder performs disk I/O off the trading loop.
    DATA_CAPTURE = "data_capture"
    SHADOW_PREDICTION = "shadow_prediction"


@dataclass
class Event:
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)
    ts: Any = field(default_factory=now_et)


Handler = Callable[[Event], Awaitable[None]]

# A single handler may not block the publisher (and thus the feed) indefinitely.
HANDLER_TIMEOUT = 10.0  # seconds


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[EventType, list[Handler]] = defaultdict(list)

    def subscribe(self, event_type: EventType, handler: Handler) -> None:
        self._subs[event_type].append(handler)

    async def publish(self, kind: EventType, **payload: Any) -> None:
        """Publish a typed event.

        The first parameter intentionally is not named ``event_type``: capture
        telemetry carries its own payload field with that name. Keeping the
        names distinct prevents Python's duplicate-argument error on every live
        data-capture message.
        """
        evt = Event(type=kind, payload=payload)
        handlers = list(self._subs.get(kind, ()))
        if not handlers:
            return
        results = await asyncio.gather(
            *(self._safe(h, evt) for h in handlers), return_exceptions=True
        )
        for r in results:
            if isinstance(r, Exception):
                log.error("event handler failed for %s: %r", kind.value, r)

    @staticmethod
    async def _safe(handler: Handler, evt: Event) -> None:
        try:
            await asyncio.wait_for(handler(evt), timeout=HANDLER_TIMEOUT)
        except asyncio.TimeoutError:
            log.error("event handler %s timed out (>%.0fs) and was cancelled",
                      getattr(handler, "__name__", handler), HANDLER_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 — isolation is intentional
            raise exc


_BUS: EventBus | None = None


def get_bus() -> EventBus:
    global _BUS
    if _BUS is None:
        _BUS = EventBus()
    return _BUS


if __name__ == "__main__":
    async def _demo() -> None:
        bus = get_bus()
        seen: list[str] = []

        async def on_tick(e: Event) -> None:
            seen.append(f"tick {e.payload.get('price')}")

        bus.subscribe(EventType.TICK_RECEIVED, on_tick)
        await bus.publish(EventType.TICK_RECEIVED, price=68000.0)
        await bus.publish(EventType.TICK_RECEIVED, price=68010.0)
        print("handled:", seen)

    asyncio.run(_demo())
