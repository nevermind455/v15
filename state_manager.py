"""
state_manager.py — Single source of truth for QUANTUM PRIME X.

Thread-safe (RLock) so async departments and the dashboard render thread read a
consistent view. Holds the active market, cycle, position, bot mode, websocket
status, and health. Provides the guard rails the spec requires:

    * prevent duplicate trades         -> can_enter() / mark_entered()
    * prevent stale-market trading      -> market freshness checks
    * never lose position state         -> position lives here, not in a department
    * correct settlement evaluation     -> settlement_status gating
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

from config import BotMode, get_config, now_et


class SettlementStatus(str, Enum):
    NONE = "NONE"
    AWAITING = "AWAITING"
    SETTLED = "SETTLED"


class MarketPhase(str, Enum):
    DISCOVERED = "DISCOVERED"
    ANALYZED = "ANALYZED"
    TRADED = "TRADED"
    EXPIRED = "EXPIRED"
    AWAITING_SETTLEMENT = "AWAITING_SETTLEMENT"
    SETTLED = "SETTLED"


class FeedStatus(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    WAITING = "WAITING"
    LIVE = "LIVE"
    STALE = "STALE"


@dataclass
class Market:
    market_id: str
    event_id: str
    price_to_beat: float
    expiration_et: datetime           # when the market locks/expires
    settlement_et: datetime           # when official result is expected
    cycle: int
    up_token_id: str = ""
    down_token_id: str = ""
    fees_enabled: bool = False
    taker_fee_rate: float = 0.0

    def seconds_remaining(self) -> float:
        return (self.expiration_et - now_et()).total_seconds()

    def is_expired(self) -> bool:
        return now_et() >= self.expiration_et


@dataclass
class Position:
    market_id: str
    side: str                          # UP | DOWN
    entry_price: float
    size_usd: float
    shares: float
    cycle: int
    trade_db_id: Optional[int] = None
    order_ref: str = ""
    fees_usd: float = 0.0
    opened_et: datetime = field(default_factory=now_et)


@dataclass
class FeedHealth:
    binance: FeedStatus = FeedStatus.DISCONNECTED
    coinbase: FeedStatus = FeedStatus.DISCONNECTED
    okx: FeedStatus = FeedStatus.DISCONNECTED
    bybit: FeedStatus = FeedStatus.DISCONNECTED
    kraken: FeedStatus = FeedStatus.DISCONNECTED
    bitfinex: FeedStatus = FeedStatus.DISCONNECTED
    bitstamp: FeedStatus = FeedStatus.DISCONNECTED
    derivatives: FeedStatus = FeedStatus.DISCONNECTED
    deribit: FeedStatus = FeedStatus.DISCONNECTED
    chainlink: FeedStatus = FeedStatus.DISCONNECTED
    polymarket: FeedStatus = FeedStatus.WAITING
    latency_ms: float = 0.0
    reconnects: int = 0


class StateManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        cfg = get_config()
        self.mode: BotMode = cfg.mode
        self.cycle: int = 0
        self.market: Optional[Market] = None
        self.position: Optional[Position] = None
        self.settlement_status: SettlementStatus = SettlementStatus.NONE
        self.feeds = FeedHealth()
        self.health_ok: bool = True
        self._entered_markets: set[str] = set()  # duplicate-trade guard

    # -- market lifecycle ----------------------------------------------------
    def set_market(self, market: Market) -> None:
        with self._lock:
            self.market = market
            self.cycle = market.cycle
            self.settlement_status = SettlementStatus.NONE

    def current_market(self) -> Optional[Market]:
        with self._lock:
            return self.market

    def is_market_fresh(self) -> bool:
        """A market is tradeable only if present and not expired."""
        with self._lock:
            return self.market is not None and not self.market.is_expired()

    # -- trade / position guards --------------------------------------------
    def can_enter(self) -> bool:
        """True if market fresh and this specific market hasn't been entered.

        Continuous mode: a prior market still awaiting settlement does NOT block
        a new market — only a duplicate entry on the same market_id is blocked.
        """
        with self._lock:
            if not self.is_market_fresh():
                return False
            if self.market and self.market.market_id in self._entered_markets:
                return False
            return True

    def mark_entered(self, position: Position) -> None:
        with self._lock:
            self.position = position
            if self.market:
                self._entered_markets.add(self.market.market_id)

    def can_add(self) -> bool:
        """True if we already hold a position in the CURRENT fresh market — the
        gate for scaling IN (adding to that position). Distinct from can_enter:
        an add deliberately re-trades the same market_id that can_enter blocks."""
        with self._lock:
            return (self.is_market_fresh()
                    and self.position is not None
                    and self.market is not None
                    and self.position.market_id == self.market.market_id)

    def update_position(self, position: Position) -> None:
        """Replace the live position with an aggregated one (after a scale-in
        add). Does not touch the duplicate guard — the market is already entered."""
        with self._lock:
            self.position = position

    def clear_position(self) -> None:
        with self._lock:
            self.position = None

    # -- settlement ----------------------------------------------------------
    def await_settlement(self) -> None:
        with self._lock:
            self.settlement_status = SettlementStatus.AWAITING

    # -- feeds / health ------------------------------------------------------
    def set_feed(self, feed: str, status: FeedStatus) -> None:
        with self._lock:
            if hasattr(self.feeds, feed):
                setattr(self.feeds, feed, status)

    def feed_status(self, feed: str) -> Optional[FeedStatus]:
        with self._lock:
            return getattr(self.feeds, feed, None)

    def note_reconnect(self) -> None:
        with self._lock:
            self.feeds.reconnects += 1

    def set_latency(self, ms: float) -> None:
        with self._lock:
            self.feeds.latency_ms = ms

    def set_health(self, ok: bool) -> None:
        with self._lock:
            self.health_ok = ok

    # -- snapshot for dashboard ---------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            m = self.market
            p = self.position
            return {
                "mode": self.mode.value,
                "cycle": self.cycle,
                "market_id": m.market_id if m else "—",
                "event_id": m.event_id if m else "—",
                "price_to_beat": m.price_to_beat if m else None,
                "seconds_remaining": m.seconds_remaining() if m else None,
                "expires_et": m.expiration_et.strftime("%H:%M:%S") if m else None,
                "settlement_status": self.settlement_status.value,
                "position": None if not p else {
                    "side": p.side, "entry": p.entry_price,
                    "size_usd": p.size_usd, "shares": p.shares,
                },
                "feeds": {
                    "binance": self.feeds.binance.value,
                    "coinbase": self.feeds.coinbase.value,
                    "okx": self.feeds.okx.value,
                    "bybit": self.feeds.bybit.value,
                    "kraken": self.feeds.kraken.value,
                    "bitfinex": self.feeds.bitfinex.value,
                    "bitstamp": self.feeds.bitstamp.value,
                    "derivatives": self.feeds.derivatives.value,
                    "deribit": self.feeds.deribit.value,
                    "chainlink": self.feeds.chainlink.value,
                    "polymarket": self.feeds.polymarket.value,
                    "latency_ms": self.feeds.latency_ms,
                    "reconnects": self.feeds.reconnects,
                },
                "health_ok": self.health_ok,
            }


_STATE: StateManager | None = None


def get_state() -> StateManager:
    global _STATE
    if _STATE is None:
        _STATE = StateManager()
    return _STATE


if __name__ == "__main__":
    from datetime import timedelta

    st = get_state()
    st.set_market(Market(
        market_id="0xabc", event_id="evt-1", price_to_beat=68000.0,
        expiration_et=now_et() + timedelta(minutes=5),
        settlement_et=now_et() + timedelta(minutes=5, seconds=5), cycle=1,
    ))
    print("can_enter:", st.can_enter())
    st.mark_entered(Position("0xabc", "UP", 0.52, 10.0, 19.2, 1))
    print("can_enter after entry:", st.can_enter())
    print("snapshot:", st.snapshot())
