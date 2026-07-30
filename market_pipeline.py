"""Isolated preparation lane for the immediately upcoming market.

The active Polymarket WebSocket remains single-market by design. This module
polls the public CLOB order-book snapshot endpoint for the next market into
separate immutable buffers, warms read-only execution metadata, and never
touches the state manager or order submission path. At expiry the scheduler may
consume the prepared identity, revalidate it through discovery, and atomically
activate it.
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from config import BotMode, get_clock_offset, get_config, now_et
from data_department import is_simulate
from global_flow import epoch_seconds
from logger import get_logger
from market_discovery_department import MarketDiscoveryDepartment, PreparedMarket
from state_manager import Market

log = get_logger("system")


def _levels(raw: Any, *, bids: bool) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError("book levels must be a list")
    rows: list[tuple[float, float]] = []
    for level in raw:
        try:
            if isinstance(level, dict):
                price = float(level["price"])
                size = float(level["size"])
            else:
                price = float(level[0])
                size = float(level[1])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError("malformed order-book level") from exc
        if (not math.isfinite(price) or not 0.0 < price < 1.0
                or not math.isfinite(size) or size <= 0.0):
            raise ValueError("invalid order-book level")
        rows.append((price, size))
    rows.sort(key=lambda row: row[0], reverse=bids)
    return tuple(rows[:20])


@dataclass(frozen=True)
class StandbyBookSnapshot:
    side: str
    token_id: str
    market_id: str
    captured_wall: float
    captured_monotonic: float
    exchange_timestamp: float
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    book_hash: str
    tick_size: float
    min_order_size: float
    neg_risk: bool

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0][0] if self.asks else None


def parse_standby_book(
        payload: Any, *, side: str, token_id: str, market_id: str,
        captured_wall: Optional[float] = None,
        captured_monotonic: Optional[float] = None) -> StandbyBookSnapshot:
    """Strictly validate one official ``GET /book`` response."""
    if side not in {"UP", "DOWN"} or not token_id or not market_id:
        raise ValueError("invalid standby book identity")
    if not isinstance(payload, dict):
        raise ValueError("order-book response must be an object")
    observed_token = str(payload.get("asset_id") or payload.get("token_id") or "")
    observed_market = str(
        payload.get("market") or payload.get("condition_id") or "")
    if observed_token != token_id or observed_market != market_id:
        raise ValueError("order-book identity mismatch")
    wall = (time.time() + get_clock_offset()
            if captured_wall is None else float(captured_wall))
    monotonic = (
        time.monotonic()
        if captured_monotonic is None else float(captured_monotonic))
    exchange = epoch_seconds(payload.get("timestamp"))
    if (exchange is None or not math.isfinite(wall)
            or not math.isfinite(monotonic)):
        raise ValueError("invalid order-book timestamp")
    bids = _levels(payload.get("bids"), bids=True)
    asks = _levels(payload.get("asks"), bids=False)
    if not bids or not asks or bids[0][0] >= asks[0][0]:
        raise ValueError("empty or crossed standby order book")
    try:
        tick_size = float(payload["tick_size"])
        min_order_size = float(payload["min_order_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing order-book trading constraints") from exc
    if (not math.isfinite(tick_size) or not 0.0 < tick_size < 1.0
            or not math.isfinite(min_order_size) or min_order_size <= 0.0
            or not isinstance(payload.get("neg_risk"), bool)):
        raise ValueError("invalid order-book trading constraints")
    return StandbyBookSnapshot(
        side=side,
        token_id=token_id,
        market_id=market_id,
        captured_wall=wall,
        captured_monotonic=monotonic,
        exchange_timestamp=exchange,
        bids=bids,
        asks=asks,
        book_hash=str(payload.get("hash") or ""),
        tick_size=tick_size,
        min_order_size=min_order_size,
        neg_risk=bool(payload["neg_risk"]),
    )


@dataclass
class StandbyPreparation:
    market: PreparedMarket
    discovered_monotonic: float
    up_book: Optional[StandbyBookSnapshot] = None
    down_book: Optional[StandbyBookSnapshot] = None
    metadata_prewarmed: bool = False
    refresh_count: int = 0
    last_error: str = ""
    ready_et: str = ""

    def readiness(self, max_age_seconds: float,
                  *, now_monotonic: Optional[float] = None,
                  now_wall: Optional[float] = None,
                  require_metadata: bool = False) -> tuple[bool, str]:
        if require_metadata and not self.metadata_prewarmed:
            return False, "execution metadata was not prewarmed"
        if self.up_book is None or self.down_book is None:
            return False, "both isolated standby books are required"
        monotonic = (
            time.monotonic() if now_monotonic is None else float(now_monotonic))
        # `exchange_timestamp` is stamped by the CLOB, so it must be compared
        # against corroborated server time. A bare `time.time()` here made a
        # slow host clock read every fresh book as future-dated, failing the
        # `exchange snapshot is stale` guard and silently costing the handoff.
        wall = (time.time() + get_clock_offset()
                if now_wall is None else float(now_wall))
        limit = max(0.1, float(max_age_seconds))
        for side, token, book in (
                ("UP", self.market.up_token_id, self.up_book),
                ("DOWN", self.market.down_token_id, self.down_book)):
            if (book.side != side or book.token_id != token
                    or book.market_id != self.market.market_id):
                return False, f"{side} standby book identity mismatch"
            receipt_age = monotonic - book.captured_monotonic
            exchange_age = wall - book.exchange_timestamp
            if (not math.isfinite(receipt_age) or receipt_age < 0.0
                    or receipt_age > limit):
                return False, f"{side} standby receipt is stale"
            if (not math.isfinite(exchange_age) or exchange_age < -2.0
                    or exchange_age > limit):
                return False, f"{side} exchange snapshot is stale"
        return True, "standby identity, books, and metadata are ready"


class NextMarketPreparer:
    """Read-only background worker for one current -> next market transition."""

    def __init__(self, discovery: MarketDiscoveryDepartment,
                 execution: Any = None) -> None:
        self.cfg = get_config()
        self.discovery = discovery
        self.execution = execution
        self.latest: Optional[StandbyPreparation] = None
        self.last_error: str = ""

    def reset(self) -> None:
        self.latest = None
        self.last_error = ""

    async def run(self, current: Market,
                  should_run: Callable[[], bool]) -> None:
        if not self.cfg.cycle.next_market_prep_enabled:
            return
        poll = max(0.25, float(self.cfg.cycle.next_market_prep_poll_seconds))
        lead = max(0.0, float(self.cfg.cycle.next_market_prep_lead_seconds))
        while should_run() and not current.is_expired():
            seconds = current.seconds_remaining()
            if seconds > lead:
                await asyncio.sleep(min(poll, max(0.05, seconds - lead)))
                continue
            try:
                if self.latest is None:
                    market = await self.discovery.prepare_next(current)
                    if market is not None:
                        self.latest = StandbyPreparation(
                            market=market,
                            discovered_monotonic=time.monotonic())
                        log.info(
                            "[pipeline] standby discovered %s while %s remains active",
                            market.market_id, current.market_id)
                if self.latest is not None:
                    await self._warm_metadata(self.latest)
                    up_book, down_book = await self._fetch_pair(
                        self.latest.market)
                    self.latest.up_book = up_book
                    self.latest.down_book = down_book
                    self.latest.refresh_count += 1
                    self.latest.last_error = ""
                    ready, _ = self.latest.readiness(
                        self.cfg.cycle.next_market_book_max_age_seconds,
                        require_metadata=self.cfg.mode == BotMode.LIVE_TRADING)
                    if ready and not self.latest.ready_et:
                        self.latest.ready_et = now_et().isoformat()
                        log.info("[pipeline] standby READY %s",
                                 self.latest.market.market_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - standby never breaks active
                self.last_error = repr(exc)[:500]
                if self.latest is not None:
                    self.latest.last_error = self.last_error
                log.debug("[pipeline] standby refresh skipped: %r", exc)
            await asyncio.sleep(poll)

    async def _warm_metadata(self, preparation: StandbyPreparation) -> None:
        if preparation.metadata_prewarmed:
            return
        if self.execution is None:
            preparation.metadata_prewarmed = (
                self.cfg.mode != BotMode.LIVE_TRADING)
            return
        preparation.metadata_prewarmed = bool(
            await self.execution.prewarm_tokens(
                preparation.market.up_token_id,
                preparation.market.down_token_id))

    async def _fetch_pair(
            self, market: PreparedMarket
            ) -> tuple[StandbyBookSnapshot, StandbyBookSnapshot]:
        if is_simulate():
            return (
                self._synthetic_book(market, "UP", market.up_token_id),
                self._synthetic_book(market, "DOWN", market.down_token_id),
            )
        from http_client import aiohttp_session

        timeout = max(
            0.5, float(self.cfg.cycle.next_market_prep_http_timeout_seconds))
        url = f"{self.cfg.feeds.polymarket_clob_rest.rstrip('/')}/book"
        async with aiohttp_session(timeout=timeout) as session:
            async def fetch(side: str, token: str) -> StandbyBookSnapshot:
                async with session.get(
                        url, params={"token_id": token},
                        timeout=timeout) as response:
                    if int(response.status) != 200:
                        raise RuntimeError(
                            f"standby {side} book HTTP {response.status}")
                    payload = await response.json()
                return parse_standby_book(
                    payload, side=side, token_id=token,
                    market_id=market.market_id)

            up, down = await asyncio.gather(
                fetch("UP", market.up_token_id),
                fetch("DOWN", market.down_token_id))
        return up, down

    @staticmethod
    def _synthetic_book(
            market: PreparedMarket, side: str,
            token_id: str) -> StandbyBookSnapshot:
        # Emulates an exchange response, so it stamps corroborated server time
        # for the same reason `readiness()` reads it that way.
        wall = time.time() + get_clock_offset()
        payload = {
            "market": market.market_id,
            "asset_id": token_id,
            "timestamp": str(int(wall * 1000)),
            "hash": f"sim-{side.lower()}",
            "bids": [{"price": "0.49", "size": "100"}],
            "asks": [{"price": "0.51", "size": "100"}],
            "min_order_size": "1",
            "tick_size": "0.01",
            "neg_risk": False,
        }
        return parse_standby_book(
            payload, side=side, token_id=token_id,
            market_id=market.market_id, captured_wall=wall)


def active_pipeline_readiness(
        *, prepared_handoff: bool, require_prepared: bool,
        started_monotonic: float, startup_warmup_seconds: float,
        now_monotonic: Optional[float] = None) -> tuple[bool, str]:
    """Return whether the active market may reach any order-entry path."""
    now = time.monotonic() if now_monotonic is None else float(now_monotonic)
    started = float(started_monotonic)
    warmup = max(0.0, float(startup_warmup_seconds))
    elapsed = now - started
    if not math.isfinite(elapsed) or elapsed < 0.0:
        return False, "startup monotonic clock is invalid"
    if elapsed + 1e-9 < warmup:
        return False, (
            f"startup feed warmup {elapsed:.1f}/{warmup:.1f}s is incomplete")
    if require_prepared and not prepared_handoff:
        return False, "active market did not arrive through a prepared handoff"
    return True, "active market preparation is ready"


__all__ = [
    "NextMarketPreparer", "StandbyBookSnapshot", "StandbyPreparation",
    "active_pipeline_readiness", "parse_standby_book",
]
