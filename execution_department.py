"""
execution_department.py — Order execution for QUANTUM PRIME X.

Three modes (config.mode):
    DRY_RUN        simulate a fill at the current book price; no network.
    PAPER_TRADING  simulate against the live book price; tracks paper PnL.
    LIVE_TRADING   submit an all-or-nothing FOK order by default (FAK optional), after
                   validating tick size, min size, price bounds, balance & allowance.

Enforces one position per market (state guard), records the trade to the DB,
sets the active position, and publishes TRADE_EXECUTED.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import math
import re
import threading
import time
import uuid
from typing import Optional

from config import (
    BotMode,
    clock_status,
    corrected_clock_status,
    get_config,
    now_et,
)
from data_department import MarketData, is_simulate
from database import get_db
from event_bus import EventType, get_bus
from logger import get_logger
from latency_metrics import get_latency_registry
from quant_department import Prediction
from risk_department import RiskDecision
from safety import force_dry_run, live_allowed
from state_manager import Market, Position, get_state
from trading_costs import fee_usd, net_edge as execution_net_edge

log = get_logger("trade")


def _strict_neg_risk(value) -> bool:
    """Normalize SDK metadata without the dangerous ``bool("false")`` trap."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    raise ValueError(f"invalid negative-risk metadata: {value!r}")


class ExecutionDepartment:
    def __init__(self, data: MarketData, *, final_guard=None, final_risk=None) -> None:
        self.cfg = get_config()
        self.data = data
        self.state = get_state()
        self.bus = get_bus()
        self.db = get_db()
        self._clob = None  # lazy live client
        self._clob_init_lock = threading.Lock()
        self._tick_cache: dict[str, float] = {}   # token_id -> tick size (constant)
        self._neg_risk_cache: dict[str, bool] = {}
        self._final_guard = final_guard
        self._final_risk = final_risk
        self._clob_call_lock = asyncio.Lock()
        self._prewarm_task: asyncio.Task | None = None
        self._prewarm_market_id: str | None = None
        self._user_reconcile_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        self._user_reconcile_task: asyncio.Task | None = None
        self._ambiguous_since_ns: dict[str, int] = {}
        self._metrics = get_latency_registry()
        self._last_place_status: str | None = None
        self._last_place_ref: str | None = None
        self._last_place_reason: str | None = None
        self._last_order_key: tuple | None = None   # (#11) dedupe identical orders
        self._last_fill_price: float | None = None
        self._last_fill_size_usd: float | None = None
        self._last_fill_shares: float | None = None
        self._last_fill_fee_usd: float | None = None
        self.bus.subscribe(EventType.USER_ORDER_UPDATE, self._on_user_order_update)

    def _strict_feed_readiness(self, side: str) -> str | None:
        """Return why an order must be skipped under the live-feed contract.

        This is intentionally independent of bot mode: DRY_RUN and PAPER runs
        connected to real feeds must not fabricate a fill while the dashboard
        reports degraded core feeds, untrusted flow, or an unsynchronized book.
        Fully synthetic test/replay mode is excluded by the callers.
        """
        if side not in {"UP", "DOWN"}:
            return "invalid trade side"
        # A large but consistently HTTPS-corroborated offset is safe for
        # simulated fills because all countdown/feed timestamps use that
        # correction. LIVE signing still requires the host clock itself to be
        # inside the hard cap and therefore continues to use clock_status().
        clock_check = (
            clock_status
            if self.cfg.mode == BotMode.LIVE_TRADING
            else corrected_clock_status)
        safe_clock, clock_detail = clock_check()
        if not safe_clock:
            return f"clock is not corroborated: {clock_detail}"
        try:
            snapshot = self.state.snapshot()
            feeds = snapshot.get("feeds") or {}
            missing = [
                name for name in ("chainlink", "coinbase", "polymarket")
                if str(feeds.get(name) or "").upper() != "LIVE"
            ]
            if missing:
                return "core feed not LIVE: " + ", ".join(missing)
            if snapshot.get("health_ok") is not True:
                return "system health is DEGRADED"

            if getattr(self.cfg.feeds, "global_flow_enabled", False):
                flow = self.data.global_flow_snapshot(5.0, "spot")
                if not flow.trusted:
                    return (
                        "global flow untrusted: "
                        f"{len(flow.active_venues)} venues, "
                        f"{flow.coverage:.0%} coverage")

            if not bool(getattr(self.data, "pm_book_synchronized", False)):
                return "Polymarket UP/DOWN books are not synchronized"
            stale = [
                outcome for outcome in ("UP", "DOWN")
                if not self.data.pm_book_is_fresh(
                    outcome, self.cfg.feeds.stale_feed_seconds)
            ]
            if stale:
                return "Polymarket book stale: " + ", ".join(stale)
        except Exception:
            return "feed readiness could not be verified"
        return None

    def connected_feed_readiness(self, side: str) -> str | None:
        """Expose the execution gate for scheduler deadline preparation.

        Synthetic replay/tests have no external feeds and remain exempt. A
        connected DRY_RUN, PAPER, or LIVE bot must satisfy the same strict gate
        here and again immediately inside ``_place``.
        """
        if is_simulate():
            return None
        return self._strict_feed_readiness(side)

    async def start(self) -> None:
        if (self.cfg.mode == BotMode.LIVE_TRADING
                and self._user_reconcile_task is None):
            self._user_reconcile_task = asyncio.create_task(
                self._user_reconcile_worker(), name="qpx-user-reconciliation")

    async def stop(self) -> None:
        tasks = [task for task in (
            self._prewarm_task, self._user_reconcile_task) if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._prewarm_task = None
        self._user_reconcile_task = None

    async def _on_user_order_update(self, event) -> None:
        """Coalesce user-stream hints; REST remains the accounting authority."""
        if self.cfg.mode != BotMode.LIVE_TRADING:
            return
        ref = str(event.payload.get("order_ref") or "")[:256]
        if not ref or self.db.unresolved_order_intent_by_ref(ref) is None:
            return
        try:
            self._user_reconcile_queue.put_nowait(ref)
        except asyncio.QueueFull:
            self._metrics.increment("user_reconciliation_triggers_coalesced")

    async def _user_reconcile_worker(self) -> None:
        while True:
            await self._user_reconcile_queue.get()
            # Collapse a burst of MATCHED/MINED/CONFIRMED transitions into one
            # authoritative REST query without delaying the feed callback.
            await asyncio.sleep(0.05)
            while not self._user_reconcile_queue.empty():
                try:
                    self._user_reconcile_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                await self.reconcile_all_orders()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # REST periodic fallback remains active
                log.debug("[exec] user-triggered REST reconciliation skipped: %r", exc)

    def schedule_market_prewarm(self, market: Market) -> None:
        """Start one bounded, cancellable metadata warmup for the active market."""
        if self.cfg.mode != BotMode.LIVE_TRADING:
            return
        if (self._prewarm_task is not None and not self._prewarm_task.done()
                and self._prewarm_market_id == market.market_id):
            return
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        self._prewarm_market_id = market.market_id
        self._prewarm_task = asyncio.create_task(
            self.prewarm_market(market), name="qpx-market-execution-prewarm")

    async def prewarm_market(self, market: Market) -> None:
        """Warm auth, executor, tick sizes and negative-risk metadata off-loop."""
        await self.prewarm_tokens(market.up_token_id, market.down_token_id)

    async def prewarm_tokens(self, up_token_id: str,
                             down_token_id: str) -> bool:
        """Warm immutable execution metadata for an isolated token pair.

        This performs no order construction or submission. The boolean result is
        consumed by the standby pipeline so a live handoff fails closed unless
        both token identities have validated tick and negative-risk metadata.
        """
        if self.cfg.mode != BotMode.LIVE_TRADING:
            return True
        tokens = tuple(str(token or "").strip()
                       for token in (up_token_id, down_token_id))
        if not all(tokens) or tokens[0] == tokens[1]:
            return False
        await asyncio.to_thread(lambda: None)  # start the default executor thread
        if await asyncio.to_thread(self._ensure_clob) is None:
            return False
        success = True
        for token_id in tokens:
            try:
                if token_id not in self._tick_cache:
                    tick = float(await self._clob_call(
                        self._clob.get_tick_size, token_id))
                    if math.isfinite(tick) and 0.0 < tick < 1.0:
                        self._tick_cache[token_id] = tick
                    else:
                        success = False
                if token_id not in self._neg_risk_cache:
                    self._neg_risk_cache[token_id] = _strict_neg_risk(
                        await self._clob_call(
                            self._clob.get_neg_risk, token_id))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                success = False
                log.debug("[exec] market metadata prewarm skipped for token=%s: %r",
                          token_id, exc)
        return bool(success and all(
            token in self._tick_cache and token in self._neg_risk_cache
            for token in tokens))

    def _ensure_clob(self):
        """Create + L2-auth the live CLOB client once (lazy). Returns it or None.
        Extracted so startup can PRE-WARM it — the create_or_derive_api_key auth is
        several round-trips, and paying that on the first live order makes the first
        trade slow. After warming, orders reuse the same authed client."""
        # Startup warmup and per-market metadata warmup can overlap.  Serialize
        # lazy construction so they cannot create two authenticated clients or
        # race while deriving L2 credentials.
        with self._clob_init_lock:
            if self._clob is not None:
                return self._clob
            try:
                from py_clob_client_v2.client import ClobClient
                kwargs = {
                    "key": self.cfg.pm_private_key, "chain_id": 137,
                    "signature_type": self.cfg.pm_signature_type,
                }
                # Official EOA setup omits funder; proxy/deposit wallets supply it.
                if self.cfg.pm_funder:
                    kwargs["funder"] = self.cfg.pm_funder
                clob = ClobClient(self.cfg.feeds.polymarket_clob_rest, **kwargs)
                from clob_auth import configure_l2_auth
                configure_l2_auth(clob, self.cfg, "live CLOB client authentication")
                self._clob = clob
            except Exception as exc:  # noqa: BLE001
                log.error("[exec] live CLOB client init failed: %r", exc)
                self._clob = None
        return self._clob

    def warm_live_client(self) -> bool:
        """Pre-initialize the live client (call at startup, off the event loop) so
        the FIRST order isn't delayed by the auth handshake. LIVE mode only."""
        if self.cfg.mode != BotMode.LIVE_TRADING:
            return False
        ok = self._ensure_clob() is not None
        if ok:
            # M-3: surface a missing defer_exec fast-path at startup rather than
            # silently falling back to slow settlement-hash polling mid-trade
            # (which can exceed the bounded live-call timeout and strand markets).
            try:
                import inspect
                if "defer_exec" not in inspect.signature(
                        self._clob.post_order).parameters:
                    log.warning("[exec] SDK post_order lacks defer_exec — live "
                                "submissions may poll and hit the call timeout; "
                                "verify py-clob-client-v2 version")
            except (ValueError, TypeError) as exc:
                log.warning("[exec] could not verify defer_exec capability: %r", exc)
            log.info("[exec] live CLOB client pre-warmed")
        return ok

    async def reconcile_all_orders(self) -> None:
        """Reconcile every persisted live intent, including expired markets."""
        if self.cfg.mode != BotMode.LIVE_TRADING:
            return
        from datetime import datetime, timedelta
        for intent in self.db.unresolved_order_intents():
            try:
                row = self.db.get_market(intent["market_id"])
                if row is None or not row["expiry_et"]:
                    log.critical("[exec] unresolved intent %s has no market metadata",
                                 intent["intent_key"])
                    continue
                expiry = datetime.fromisoformat(row["expiry_et"])
                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=now_et().tzinfo)
                price_to_beat = float(row["price_to_beat"] or 0.0)
                taker_fee_rate = float(row["taker_fee_rate"] or 0.0)
                cycle = int(row["cycle"] or 0)
                if (not math.isfinite(price_to_beat) or price_to_beat <= 0.0
                        or not math.isfinite(taker_fee_rate)
                        or not 0.0 <= taker_fee_rate <= 1.0):
                    raise ValueError("non-finite market metadata")
                market = Market(
                    market_id=row["market_id"], event_id=row["event_id"] or "",
                    price_to_beat=price_to_beat,
                    expiration_et=expiry,
                    settlement_et=expiry + timedelta(
                        seconds=self.cfg.cycle.resolution_grace),
                    cycle=cycle,
                    up_token_id=row["up_token_id"] or "",
                    down_token_id=row["down_token_id"] or "",
                    fees_enabled=bool(row["fees_enabled"]),
                    taker_fee_rate=taker_fee_rate)
                await self.reconcile_market_orders(market, restore_state=False)
            except asyncio.CancelledError:
                raise
            except (TypeError, ValueError, OverflowError) as exc:
                log.critical("[exec] unresolved intent %s has invalid market metadata: %s",
                             intent["intent_key"], exc)
                continue
            except Exception as exc:  # one bad intent must not abort all recovery
                log.error("[exec] unresolved intent %s recovery failed: %s",
                          intent["intent_key"], self._full_clob_error(exc))

    async def reconcile_market_orders(self, market: Market,
                                      restore_state: bool = True) -> None:
        """Recover a durable unresolved intent before a cycle may trade.

        Known order ids are queried once. A confirmed fill is rebuilt into the
        market/trade ledger; a confirmed cancellation/no-fill clears the block;
        anything else remains unresolved and therefore continues to block. A
        ``FILLED_PENDING_LEDGER`` intent is recovered from its persisted response
        first: that state is written only after the exchange confirmed the fill,
        and closes the crash window between exchange acceptance and local ledger
        persistence.
        """
        if self.cfg.mode != BotMode.LIVE_TRADING:
            return
        intent = self.db.unresolved_order_intent(market.market_id)
        if intent is None:
            return
        ref = intent["order_ref"]
        order = None
        if intent["status"] == "FILLED_PENDING_LEDGER" and intent["response_json"]:
            try:
                saved = json.loads(intent["response_json"])
            except (TypeError, ValueError):
                saved = None
            if self._is_filled(saved):
                order = saved

        if order is None:
            if not ref:
                log.critical("[exec] unresolved intent %s has no order id; manual "
                             "CLOB/wallet reconciliation required", intent["intent_key"])
                return
            if await asyncio.to_thread(self._ensure_clob) is None:
                return
            try:
                order = await self._clob_call(self._clob.get_order, ref)
            except Exception as exc:  # noqa: BLE001
                log.error("[exec] unresolved order query failed ref=%s: %s",
                          ref, self._full_clob_error(exc))
                return
        if not isinstance(order, dict):
            payload = self._response_json(order)
            self.db.update_order_intent(
                intent["intent_key"], status="PENDING", response_json=payload,
                error="malformed non-object get_order response")
            log.error("[exec] unresolved order %s returned malformed payload; "
                      "leaving market blocked", ref or intent["intent_key"])
            return
        status = str((order or {}).get("status", "")).lower()
        if status in {"unmatched", "cancelled", "canceled", "killed"}:
            self.db.update_order_intent(
                intent["intent_key"], status="NO_FILL",
                response_json=self._response_json(order))
            self._record_ambiguous_reconciliation(str(intent["intent_key"]))
            log.warning("[exec] reconciled intent %s as NO_FILL", intent["intent_key"])
            return
        if status not in {"matched", "filled"}:
            self.db.update_order_intent(
                intent["intent_key"], status="PENDING",
                response_json=self._response_json(order))
            return

        try:
            requested_price = float(intent["requested_price"])
            requested_notional = float(intent["requested_notional"])
            requested_shares = float(intent["requested_shares"])
        except (TypeError, ValueError):
            log.critical("[exec] intent %s has invalid requested amounts; leaving blocked",
                         intent["intent_key"])
            return
        if (not self._valid_price(requested_price)
                or not self._finite_positive(requested_notional)
                or not self._finite_positive(requested_shares)):
            log.critical("[exec] intent %s has non-finite/invalid requested amounts; "
                         "leaving blocked", intent["intent_key"])
            return

        fill = self._fill_from_payload(
            order, requested_price, requested_notional, requested_shares)
        if fill is None and intent["order_type"] == "FOK":
            fill = (requested_price, requested_notional, requested_shares)
        if fill is None:
            log.critical("[exec] order %s is filled but amounts cannot be reconciled; "
                         "leaving intent UNKNOWN", ref)
            return
        fill_price, fill_notional, fill_shares = fill
        if (not self._valid_price(fill_price)
                or not self._finite_positive(fill_notional)
                or not self._finite_positive(fill_shares)):
            log.critical("[exec] order %s returned invalid fill amounts; leaving intent blocked",
                         ref or intent["intent_key"])
            return
        rate = market.taker_fee_rate if market.fees_enabled else 0.0
        fees = fee_usd(fill_shares, fill_price, rate)
        ledger_ref = ref or f"intent-{intent['intent_key']}"
        existing = self.db.query(
            "SELECT id FROM trades WHERE market_id=? AND order_ref=? "
            "ORDER BY id DESC LIMIT 1", (market.market_id, ledger_ref))
        if existing:
            trade_id = int(existing[0]["id"])
            self.db.execute(
                "UPDATE trades SET entry_price=?,size_usd=?,shares=?,fees_usd=?,"
                "status='OPEN_RECOVERED' "
                "WHERE id=?", (fill_price, fill_notional, fill_shares, fees, trade_id))
        else:
            trade_id = self.db.record_trade(
                market_id=market.market_id, event_id=market.event_id,
                cycle=market.cycle, side=intent["side"], mode="LIVE_TRADING",
                entry_price=fill_price, size_usd=fill_notional,
                shares=fill_shares, fees_usd=fees, confidence=0.0, edge=0.0,
                status="OPEN_RECOVERED", order_ref=ledger_ref)

        # Rebuild the complete position, not just this fill. This matters when
        # the process died after a scale-in: overwriting the market row with only
        # the recovered add would understate shares and corrupt settlement P&L.
        pos = self._aggregate_open_live_position(
            market, str(intent["side"]), fallback_trade_id=trade_id)
        self.db.update_market(
            market.market_id, phase="TRADED", side=pos.side,
            entry_price=pos.entry_price, size_usd=pos.size_usd,
            shares=pos.shares, fees_usd=pos.fees_usd,
            trade_db_id=pos.trade_db_id)
        self.db.update_order_intent(
            intent["intent_key"], status="FILLED",
            response_json=self._response_json(order))
        self._record_ambiguous_reconciliation(str(intent["intent_key"]))
        if (restore_state and not market.is_expired()
                and self.state.current_market() is not None
                and self.state.current_market().market_id == market.market_id):
            self.state.mark_entered(pos)
            self.state.await_settlement()
        log.critical("[exec] RECOVERED FILLED order ref=%s intent=%s fill=$%.2f/%.4fsh "
                     "aggregate=$%.2f/%.4fsh", ledger_ref, intent["intent_key"],
                     fill_notional, fill_shares, pos.size_usd, pos.shares)

    async def execute(self, pred: Prediction, decision: RiskDecision,
                      *, order_kind: str = "entry") -> Optional[Position]:
        market = pred.market

        if not decision.approved:
            log.info("[exec] trade blocked by risk: %s", decision.reason)
            return None
        invalid = self._invalid_decision_reason(pred, decision)
        if invalid:
            log.error("[exec] trade blocked: %s", invalid)
            return None
        if not self.state.can_enter():
            log.info("[exec] entry rejected by state guard (dup/stale/open position)")
            return None

        base_price = max(min(decision.price, 0.99), 0.01)
        # The guard supplies a probability/fee-bounded worst price. Never widen
        # that limit inside the execution layer.
        price = (self._marketable_price(decision.side, base_price, decision.max_price)
                 if self.cfg.mode == BotMode.LIVE_TRADING else base_price)
        shares = round(decision.size_usd / price, 4)

        order_ref = await self._place(
            market, decision.side, price, decision.size_usd, shares,
            base_price=base_price,
            simulation_tag=("dry-forced" if decision.forced else None),
            pred=pred, decision=decision, order_kind=order_kind)
        if order_ref is None:
            # Record the REJECTED attempt (not a position). Every order the bot
            # tries is persisted — filled or not — so realized fill/rejection
            # rates feed the execution-cost analysis instead of being invisible.
            attempt_status = ("ORDER_UNKNOWN" if self._last_place_status in
                              {"UNKNOWN", "PENDING"} else "REJECTED")
            self.db.record_trade(
                market_id=market.market_id, event_id=market.event_id, cycle=market.cycle,
                side=decision.side, mode=self.cfg.mode.value, entry_price=price,
                size_usd=decision.size_usd, shares=shares, confidence=pred.confidence,
                edge=decision.net_edge, fees_usd=0.0,
                status=attempt_status, order_ref=self._last_place_ref,
            )
            if self._last_place_status == "NO_FILL":
                log.warning(
                    "[exec] order placed but not filled (market order killed) -> "
                    "recorded REJECTED (no position) ref=%s",
                    self._last_place_ref or "-")
            elif self._last_place_status == "NO_LIQUIDITY":
                log.warning(
                    "[exec] order not placed (insufficient visible depth) -> "
                    "recorded REJECTED (no position): %s",
                    self._last_place_reason or "-")
            elif attempt_status == "ORDER_UNKNOWN":
                log.critical("[exec] order outcome is UNKNOWN/PENDING; market is blocked: %s",
                             self._last_place_reason or "-")
            else:
                detail = f": {self._last_place_reason}" if self._last_place_reason else ""
                log.warning(
                    "[exec] order failed before fill -> recorded REJECTED "
                    "(no position)%s", detail)
            return None

        price = price if self._last_fill_price is None else self._last_fill_price
        decision.size_usd = (decision.size_usd if self._last_fill_size_usd is None
                             else self._last_fill_size_usd)
        shares = shares if self._last_fill_shares is None else self._last_fill_shares
        fees = self._last_fill_fee_usd if self._last_fill_fee_usd is not None else 0.0
        if decision.p_win > 0.0:
            decision.net_edge = execution_net_edge(decision.p_win, price, decision.fee_rate)

        trade_id = self.db.record_trade(
            market_id=market.market_id, event_id=market.event_id, cycle=market.cycle,
            side=decision.side, mode=self.cfg.mode.value, entry_price=price,
            size_usd=decision.size_usd, shares=shares, confidence=pred.confidence,
            edge=decision.net_edge, fees_usd=fees,
            status="OPEN", order_ref=order_ref,
        )
        pos = Position(
            market_id=market.market_id, side=decision.side, entry_price=price,
            size_usd=decision.size_usd, shares=shares, cycle=market.cycle,
            trade_db_id=trade_id, order_ref=order_ref, fees_usd=fees,
        )
        # Persist the position before publishing or mutating in-memory state. If
        # the process dies immediately after a fill, restart recovery still sees
        # a TRADED market rather than opening a duplicate.
        self.db.update_market(
            market.market_id, phase="TRADED", side=pos.side,
            entry_price=pos.entry_price, size_usd=pos.size_usd,
            shares=pos.shares, fees_usd=pos.fees_usd, trade_db_id=trade_id)
        # The exchange-confirmed intent remains unresolved until both the trade
        # and aggregate market ledger are durable. A crash before this point is
        # recovered from FILLED_PENDING_LEDGER on restart.
        self._finalize_live_fill_intent()
        self.state.mark_entered(pos)
        self.state.await_settlement()

        log.info("[exec] OPEN %s %s %s %.4f sh @ %.3f ($%.2f) conf=%.0f%% edge=%+.3f ref=%s",
                 self.cfg.mode.value, market.market_id, decision.side, shares, price,
                 decision.size_usd, pred.confidence * 100, decision.net_edge, order_ref)
        await self.bus.publish(
            EventType.TRADE_EXECUTED, market_id=market.market_id, side=decision.side,
            price=price, size_usd=decision.size_usd, shares=shares, ref=order_ref,
            forced=decision.forced,
        )
        return pos

    async def add_to_position(self, pred: Prediction, decision: RiskDecision,
                              *, order_kind: str = "add") -> Optional[Position]:
        """Scale IN: add to the existing same-side position on the current market.

        Places another order, records a separate add trade row, and AGGREGATES the
        fill into the live position AND the market row — summing size + shares and
        recomputing the cost-weighted average entry price. Settlement reads the
        market row's aggregated size/shares, so P&L stays correct with no change to
        the settlement path (it sees one larger position, not N fills)."""
        market = pred.market
        pos = self.state.position
        if not decision.approved:
            log.info("[exec] add blocked by risk: %s", decision.reason)
            return None
        invalid = self._invalid_decision_reason(pred, decision)
        if invalid:
            log.error("[exec] add blocked: %s", invalid)
            return None
        if pos is None or not self.state.can_add() or decision.side != pos.side:
            log.info("[exec] add rejected (no same-side position on fresh market)")
            return None

        base_price = max(min(decision.price, 0.99), 0.01)
        price = (self._marketable_price(decision.side, base_price, decision.max_price)
                 if self.cfg.mode == BotMode.LIVE_TRADING else base_price)
        shares = round(decision.size_usd / price, 4)

        order_ref = await self._place(
            market, decision.side, price, decision.size_usd, shares,
            base_price=base_price, allow_existing=True,
            pred=pred, decision=decision, order_kind=order_kind)
        if order_ref is None:
            attempt_status = ("ORDER_UNKNOWN" if self._last_place_status in
                              {"UNKNOWN", "PENDING"} else "REJECTED")
            self.db.record_trade(
                market_id=market.market_id, event_id=market.event_id, cycle=market.cycle,
                side=decision.side, mode=self.cfg.mode.value, entry_price=price,
                size_usd=decision.size_usd, shares=shares, confidence=pred.confidence,
                edge=decision.net_edge, fees_usd=0.0,
                status=attempt_status, order_ref=self._last_place_ref)
            if self._last_place_status == "NO_FILL":
                log.warning(
                    "[exec] add placed but not filled (market order killed) -> "
                    "recorded REJECTED (position unchanged) ref=%s",
                    self._last_place_ref or "-")
            elif self._last_place_status == "NO_LIQUIDITY":
                log.warning(
                    "[exec] add not placed (insufficient visible depth) -> "
                    "recorded REJECTED (position unchanged): %s",
                    self._last_place_reason or "-")
            elif attempt_status == "ORDER_UNKNOWN":
                log.critical("[exec] add outcome UNKNOWN/PENDING; position unchanged and "
                             "market blocked: %s", self._last_place_reason or "-")
            else:
                detail = f": {self._last_place_reason}" if self._last_place_reason else ""
                log.warning(
                    "[exec] add failed before fill -> recorded REJECTED "
                    "(position unchanged)%s", detail)
            return None

        price = price if self._last_fill_price is None else self._last_fill_price
        decision.size_usd = (decision.size_usd if self._last_fill_size_usd is None
                             else self._last_fill_size_usd)
        shares = shares if self._last_fill_shares is None else self._last_fill_shares
        fees = self._last_fill_fee_usd if self._last_fill_fee_usd is not None else 0.0

        if decision.p_win > 0.0:
            decision.net_edge = execution_net_edge(decision.p_win, price, decision.fee_rate)
        self.db.record_trade(
            market_id=market.market_id, event_id=market.event_id, cycle=market.cycle,
            side=decision.side, mode=self.cfg.mode.value, entry_price=price,
            size_usd=decision.size_usd, shares=shares, confidence=pred.confidence,
            edge=decision.net_edge, fees_usd=fees,
            status="OPEN", order_ref=order_ref)

        # aggregate: total cost / total shares = cost-weighted average entry price
        new_size = round(pos.size_usd + decision.size_usd, 2)
        new_shares = round(pos.shares + shares, 4)
        new_fees = round(pos.fees_usd + fees, 6)
        new_entry = round(new_size / new_shares, 4) if new_shares > 0 else price
        new_pos = Position(
            market_id=market.market_id, side=pos.side, entry_price=new_entry,
            size_usd=new_size, shares=new_shares, cycle=market.cycle,
            trade_db_id=pos.trade_db_id, order_ref=pos.order_ref,
            fees_usd=new_fees)
        self.db.update_market(
            market.market_id, entry_price=new_entry, size_usd=new_size,
            shares=new_shares, fees_usd=new_fees)
        self._finalize_live_fill_intent()
        self.state.update_position(new_pos)

        log.info("[exec] ADD %s %s +%.4f sh @ %.3f (+$%.2f) -> total %.4f sh $%.2f @ avg %.3f "
                 "edge=%+.3f ref=%s", self.cfg.mode.value, market.market_id, shares, price,
                 decision.size_usd, new_shares, new_size, new_entry,
                 decision.net_edge, order_ref)
        await self.bus.publish(
            EventType.TRADE_EXECUTED, market_id=market.market_id, side=decision.side,
            price=price, size_usd=decision.size_usd, shares=shares, ref=order_ref)
        return new_pos

    @staticmethod
    def _finite_positive(value) -> bool:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(number) and number > 0.0

    @staticmethod
    def _valid_price(value) -> bool:
        try:
            price = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(price) and 0.0 < price < 1.0

    @classmethod
    def _invalid_decision_reason(cls, pred, decision: RiskDecision) -> str | None:
        """Validate the final order boundary independently of upstream models.

        IEEE NaN makes ordinary comparisons false, which can otherwise turn a
        reject check into a pass. The execution layer therefore revalidates all
        money/probability fields before any signing or simulated fill.
        """
        if decision.side not in {"UP", "DOWN"}:
            return f"invalid side {decision.side!r}"
        if not cls._valid_price(decision.price):
            return "invalid/non-finite decision price"
        if not cls._finite_positive(decision.size_usd):
            return "invalid/non-finite order size"
        if decision.max_price is not None and not cls._valid_price(decision.max_price):
            return "invalid/non-finite maximum price"
        try:
            p_win = float(decision.p_win)
            fee_rate = float(decision.fee_rate)
            net = float(decision.net_edge)
            confidence = float(pred.confidence)
            expected_value = float(pred.expected_value)
        except (AttributeError, TypeError, ValueError):
            return "missing or invalid model/order metadata"
        if not math.isfinite(p_win) or not 0.0 <= p_win <= 1.0:
            return "invalid/non-finite win probability"
        if not math.isfinite(fee_rate) or fee_rate < 0.0:
            return "invalid/non-finite fee rate"
        if not math.isfinite(net):
            return "invalid/non-finite net edge"
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return "invalid/non-finite confidence"
        if not math.isfinite(expected_value):
            return "invalid/non-finite expected value"
        return None

    def _aggregate_open_live_position(self, market: Market, side: str,
                                      fallback_trade_id: int) -> Position:
        """Rebuild one market position from all durable open LIVE fill rows."""
        rows = self.db.query(
            "SELECT id,size_usd,shares,fees_usd,order_ref FROM trades "
            "WHERE market_id=? AND side=? AND mode='LIVE_TRADING' "
            "AND status IN ('OPEN','OPEN_RECOVERED') ORDER BY id ASC",
            (market.market_id, side))
        if not rows:
            raise RuntimeError(f"no open LIVE fills for {market.market_id}")
        total_size = 0.0
        total_shares = 0.0
        total_fees = 0.0
        for row in rows:
            try:
                size = float(row["size_usd"])
                shares = float(row["shares"])
                fees = float(row["fees_usd"] or 0.0)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"invalid open fill row {row['id']} for {market.market_id}") from exc
            if (not self._finite_positive(size)
                    or not self._finite_positive(shares)
                    or not math.isfinite(fees) or fees < 0.0):
                raise RuntimeError(
                    f"non-finite open fill row {row['id']} for {market.market_id}")
            total_size += size
            total_shares += shares
            total_fees += fees
        if not self._finite_positive(total_size) or not self._finite_positive(total_shares):
            raise RuntimeError(f"invalid aggregate fill for {market.market_id}")
        first = rows[0]
        return Position(
            market_id=market.market_id, side=side,
            entry_price=round(total_size / total_shares, 6),
            size_usd=round(total_size, 2), shares=round(total_shares, 6),
            cycle=market.cycle,
            trade_db_id=int(first["id"] or fallback_trade_id),
            order_ref=str(first["order_ref"] or ""),
            fees_usd=round(total_fees, 6))

    def _finalize_live_fill_intent(self) -> None:
        if self.cfg.mode != BotMode.LIVE_TRADING or self._last_order_key is None:
            return
        intent_key = str(self._last_order_key[0])
        self.db.update_order_intent(intent_key, status="FILLED")
        self._record_ambiguous_reconciliation(intent_key)
        self._last_order_key = None

    def _record_ambiguous_reconciliation(self, intent_key: str) -> None:
        start_ns = self._ambiguous_since_ns.pop(str(intent_key), None)
        if start_ns is not None:
            self._metrics.observe_ns(
                "ambiguous_submission_to_reconciliation_result",
                time.monotonic_ns() - start_ns)
            self._metrics.increment("ambiguous_submissions_reconciled")

    def _marketable_price(self, side: str, mid_price: float,
                          safe_limit: float | None = None) -> float:
        """Use the guard's cost-bounded limit for live marketable buys.

        Posting exactly at the current ask is fragile on fast books, but the
        limit may never widen beyond the probability/fee cap computed upstream.
        """
        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        ask = book.best_ask
        cap = min(0.99, mid_price + self.cfg.risk.max_slippage)
        if safe_limit is not None:
            cap = min(cap, float(safe_limit))
        if ask is None:
            return round(max(0.01, mid_price), 3)
        return round(max(0.01, cap), 3)

    def _ask_depth_usd(self, side: str, max_price: float) -> Optional[float]:
        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        if not book.asks:
            return None
        total = 0.0
        found = False
        for raw_price, raw_size in book.asks:
            try:
                level_price = float(raw_price)
                level_size = float(raw_size)
            except (TypeError, ValueError):
                continue
            if (not math.isfinite(level_price) or not math.isfinite(level_size)
                    or not 0.0 < level_price < 1.0 or level_size <= 0.0):
                continue
            if level_price <= max_price:
                total += level_price * level_size
                found = True
        return total if found else 0.0

    @staticmethod
    def _depth_capped_notional(depth_usd: float, min_usd: float,
                               requested_usd: float) -> Optional[float]:
        try:
            finite = all(math.isfinite(float(value))
                         for value in (depth_usd, min_usd, requested_usd))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            return None
        safe = round(max(0.0, depth_usd) * 0.98, 2)
        if safe + 1e-9 < min_usd:
            return None
        return round(min(requested_usd, safe), 2)

    def _fit_to_visible_ask_depth(self, side: str, price: float,
                                  requested_usd: float,
                                  min_usd: float) -> tuple[Optional[float], Optional[float], Optional[str]]:
        depth = self._ask_depth_usd(side, price)
        if depth is None:
            return None, None, "no visible ask depth"
        if depth + 1e-9 < min_usd:
            return None, None, f"visible ask depth ${depth:.2f} < min ${min_usd:.2f}"
        notional = round(requested_usd, 2)
        if depth + 1e-9 < notional:
            lowered = self._depth_capped_notional(depth, min_usd, notional)
            if lowered is None:
                return None, None, f"visible ask depth ${depth:.2f} cannot support min order"
            log.warning("[exec] reducing live order size $%.2f -> $%.2f to fit visible ask depth $%.2f",
                        notional, lowered, depth)
            notional = lowered
        shares = round(notional / price, 2)
        notional = round(shares * price, 2)
        if shares <= 0 or notional + 1e-9 < min_usd:
            return None, None, f"order ${notional:.2f} < min ${min_usd:.2f} after depth cap"
        return notional, shares, None

    def _final_market_and_risk_check(
            self, market: Market, token_id: str, side: str, limit_price: float,
            notional: float, shares: float, *, usdc: float | None = None,
            allowance: float | None = None, pred: Prediction | None = None,
            decision: RiskDecision | None = None, order_kind: str = "entry",
            allow_existing: bool = False, record_final: bool = False) -> str | None:
        """Fail-closed, network-free check immediately around wallet signing.

        Metadata and balance calls happen outside this function.  The function
        deliberately re-reads every mutable local input after those calls and
        again after the synchronous signer returns.  Production LIVE orders must
        also pass fresh RiskDepartment and TradeGuard evaluations; synthetic unit
        tests retain the same local market/book/funds boundary without requiring
        promoted model artifacts.
        """
        active = self.state.current_market()
        if active is None or active.market_id != market.market_id:
            return "market rotated before signing"
        active_token = active.up_token_id if side == "UP" else active.down_token_id
        if not active_token or active_token != token_id:
            return "active market token changed before signing"
        if (active.event_id != market.event_id
                or active.expiration_et != market.expiration_et):
            return "active market identity changed before signing"

        # Re-read the operator's emergency gates at every local boundary. They
        # can be engaged while a metadata or balance request is in flight. This
        # runs immediately before signing and again before the signed payload is
        # allowed to reach the HTTP client.
        if not is_simulate():
            if force_dry_run():
                return "QPX_FORCE_DRY_RUN engaged before signing"
            if not live_allowed():
                return "QPX_ALLOW_LIVE disabled before signing"

            feed_reason = self._strict_feed_readiness(side)
            if feed_reason:
                return f"strict feed gate before signing: {feed_reason}"

        try:
            seconds_left = float(market.seconds_remaining())
            minimum_seconds = float(self.cfg.risk.live_min_seconds_left)
        except (TypeError, ValueError, OverflowError):
            return "invalid market countdown before signing"
        if (not math.isfinite(seconds_left)
                or seconds_left < minimum_seconds):
            return (f"time window closed before signing "
                    f"({seconds_left:.3f}s < {minimum_seconds:.3f}s)")

        # Synthetic mode never reaches a real exchange.  Every non-synthetic
        # LIVE path requires a corroborated clock before the first signature.
        if not is_simulate():
            clock_safe, clock_detail = clock_status()
            if not clock_safe:
                return f"clock is not corroborated: {clock_detail}"

        if not self.data.pm_book_is_fresh(
                side, self.cfg.feeds.stale_feed_seconds):
            return "Polymarket order book is stale before signing"
        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        try:
            best_ask = float(book.best_ask)
            best_bid = float(book.best_bid)
            spread = float(book.spread)
            price = float(limit_price)
            amount = float(notional)
            share_count = float(shares)
        except (TypeError, ValueError, OverflowError):
            return "invalid book/order terms before signing"
        if (not self._valid_price(best_ask) or not self._valid_price(best_bid)
                or not math.isfinite(spread) or spread < 0.0):
            return "invalid bid/ask/spread before signing"
        if spread > float(self.cfg.risk.max_slippage) + 1e-12:
            return (f"spread {spread:.6f} exceeds limit "
                    f"{float(self.cfg.risk.max_slippage):.6f}")
        if not self._valid_price(price) or best_ask > price + 1e-12:
            return "ask moved above safe order limit before signing"
        if not self._finite_positive(amount) or not self._finite_positive(share_count):
            return "invalid size before signing"
        visible_depth = self._ask_depth_usd(side, price)
        if visible_depth is None or visible_depth + 1e-9 < amount:
            shown = 0.0 if visible_depth is None else visible_depth
            return (f"visible ask depth ${shown:.2f} below fixed order "
                    f"${amount:.2f} before signing")

        rate = market.taker_fee_rate if market.fees_enabled else 0.0
        total_cost = amount + fee_usd(share_count, price, rate)
        if usdc is not None:
            if not math.isfinite(float(usdc)) or float(usdc) + 1e-9 < total_cost:
                return "fee-inclusive balance below order before signing"
        if allowance is not None:
            if (not math.isfinite(float(allowance))
                    or float(allowance) + 1e-9 < total_cost):
                return "fee-inclusive allowance below order before signing"

        # Calls that bypass the scheduler must never bypass risk/model/kill gates
        # in a real environment.  Tests set QPX_SIMULATE=1 and cannot submit.
        if not is_simulate() and (
                pred is None or decision is None
                or self._final_risk is None or self._final_guard is None):
            return "production final risk context is unavailable"
        if pred is not None and decision is not None and self._final_risk is not None:
            fresh_risk = self._final_risk.evaluate(pred)
            if not fresh_risk.approved:
                return f"final risk rejected: {fresh_risk.reason}"
            if fresh_risk.side != side:
                return "final risk side changed before signing"
            if (not self._finite_positive(fresh_risk.size_usd)
                    or float(fresh_risk.size_usd) + 1e-9 < amount):
                return "final risk budget fell below fixed order"
        if pred is not None and decision is not None and self._final_guard is not None:
            guarded_decision = replace(decision, size_usd=amount)
            guarded = self._final_guard.evaluate(
                pred, guarded_decision, order_kind=order_kind)
            if not guarded.allowed:
                return f"final {guarded.stage} rejected: {guarded.reason}"
            final_decision = guarded.decision or guarded_decision
            if final_decision.side != side:
                return "final guard side changed before signing"
            if float(final_decision.size_usd) + 1e-9 < amount:
                return "final liquidity guard reduced the fixed order"
            if (final_decision.max_price is not None
                    and price > float(final_decision.max_price) + 1e-12):
                return "fixed order exceeds final probability/fee price cap"
            if allow_existing:
                if not self.state.can_add():
                    return "position/market changed before add signing"
            elif not self.state.can_enter():
                return "entry state changed before signing"

        if record_final:
            self._metrics.decision_to(time.monotonic_ns())
            self._metrics.increment("final_pre_sign_checks")
        return None

    def _refresh_live_fak_terms(self, side: str, base_price: float, tick: float,
                                lo: float, hi: float, requested_usd: float,
                                min_usd: float) -> tuple[Optional[float], Optional[float], Optional[float], Optional[str]]:
        fresh_price = round(round(self._marketable_price(side, base_price) / tick) * tick, 6)
        if not (lo <= fresh_price <= hi):
            return None, None, None, f"price {fresh_price} outside [{lo},{hi}] tick={tick}"
        notional, shares, reason = self._fit_to_visible_ask_depth(
            side, fresh_price, requested_usd, min_usd)
        if reason:
            return fresh_price, None, None, reason
        return fresh_price, notional, shares, None

    def _clear_place_result(self) -> None:
        self._last_place_status = None
        self._last_place_ref = None
        self._last_place_reason = None
        self._last_fill_price = None
        self._last_fill_size_usd = None
        self._last_fill_shares = None
        self._last_fill_fee_usd = None
        self._last_order_key = None

    def _mark_place_result(self, status: str, reason: str | None = None,
                           ref: str | None = None) -> None:
        self._last_place_status = status
        self._last_place_reason = reason
        self._last_place_ref = ref

    def _mark_fill_result(self, price: float, size_usd: float, shares: float,
                          fees_usd: float = 0.0) -> None:
        self._last_fill_price = price
        self._last_fill_size_usd = size_usd
        self._last_fill_shares = shares
        self._last_fill_fee_usd = fees_usd

    async def _place(self, market: Market, side: str, price: float,
                     size_usd: float, shares: float,
                     base_price: float | None = None,
                     allow_existing: bool = False,
                     simulation_tag: str | None = None,
                     pred: Prediction | None = None,
                     decision: RiskDecision | None = None,
                     order_kind: str = "entry") -> Optional[str]:
        self._clear_place_result()
        if (side not in {"UP", "DOWN"} or not self._valid_price(price)
                or not self._finite_positive(size_usd)
                or not self._finite_positive(shares)):
            self._mark_place_result("FAILED", "invalid/non-finite order terms")
            return None
        feed_reason = self.connected_feed_readiness(side)
        if feed_reason:
            self._mark_place_result("FAILED", feed_reason)
            log.warning("[exec] STRICT SKIP — %s", feed_reason)
            return None
        mode = self.cfg.mode
        if mode in (BotMode.DRY_RUN, BotMode.PAPER_TRADING):
            default_tag = "dry" if mode == BotMode.DRY_RUN else "paper"
            tag = simulation_tag or default_tag
            rate = market.taker_fee_rate if market.fees_enabled else 0.0
            self._mark_fill_result(price, size_usd, shares,
                                   fee_usd(shares, price, rate))
            return f"{tag}-{market.market_id}-{now_et().strftime('%H%M%S')}"
        # LIVE: hard safety lock BEFORE any wallet signing / submission.
        # Raises RealOrderBlocked (not caught below) unless QPX_ALLOW_LIVE=1.
        from safety import guard_real_order
        guard_real_order(f"live order {side} {market.market_id}")
        return await self._place_live(
            market, side, price, size_usd, shares, base_price=base_price or price,
            allow_existing=allow_existing, pred=pred, decision=decision,
            order_kind=order_kind)

    async def _place_live(self, market: Market, side: str, price: float,
                          size_usd: float, shares: float,
                          base_price: float | None = None,
                          allow_existing: bool = False,
                          pred: Prediction | None = None,
                          decision: RiskDecision | None = None,
                          order_kind: str = "entry") -> Optional[str]:
        missing = self.cfg.require_live_credentials()
        if missing:
            self._mark_place_result("FAILED", f"missing creds: {missing}")
            log.error("[exec] cannot trade live, missing creds: %s", missing)
            return None
        try:
            from py_clob_client_v2.clob_types import (
                AssetType, BalanceAllowanceParams, MarketOrderArgs, OrderType)
            from py_clob_client_v2.order_builder.constants import BUY
        except Exception as exc:  # noqa: BLE001
            self._mark_place_result("FAILED", f"clob import failed: {exc!r}")
            log.error("[exec] py_clob_client_v2 import failed: %r", exc)
            return None

        intent_key: str | None = None
        try:
            token_id = market.up_token_id if side == "UP" else market.down_token_id
            active = self.state.current_market()
            if not token_id:
                self._mark_place_result("FAILED", f"missing token_id for {side}")
                return None
            if active is None or active.market_id != market.market_id:
                self._mark_place_result("SKIP", "market rotated since prediction")
                return None
            persisted = self.db.get_market(market.market_id)
            if (not allow_existing and persisted is not None
                    and persisted["side"] is not None):
                self._mark_place_result("SKIP", "market already has a persisted position")
                return None
            unresolved = self.db.unresolved_order_intent(market.market_id)
            if unresolved is not None:
                reason = (f"unresolved live intent {unresolved['intent_key']} "
                          f"status={unresolved['status']}")
                self._mark_place_result("UNKNOWN", reason, unresolved["order_ref"])
                log.error("[exec] BLOCKED — %s", reason)
                return None

            secs_left = market.seconds_remaining()
            min_secs = float(self.cfg.risk.live_min_seconds_left)
            if secs_left < min_secs:
                self._mark_place_result("SKIP", f"{secs_left:.0f}s left < {min_secs:.0f}s guard")
                return None
            book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
            if book.best_ask is None:
                self._mark_place_result("SKIP", "no live PM ask (would price blind)")
                return None
            if not self.data.pm_book_is_fresh(
                    side, self.cfg.feeds.stale_feed_seconds):
                self._mark_place_result("SKIP", "stale live Polymarket order book")
                return None

            if await asyncio.to_thread(self._ensure_clob) is None:
                self._mark_place_result("FAILED", "live CLOB client unavailable")
                return None

            tick = self._tick_cache.get(token_id)
            if tick is None:
                try:
                    tick = float(await self._clob_call(self._clob.get_tick_size, token_id))
                except Exception as exc:  # noqa: BLE001
                    full = self._full_clob_error(exc)
                    self._mark_place_result("FAILED", f"get_tick_size: {full}")
                    return None
                if math.isfinite(tick) and tick > 0:
                    self._tick_cache[token_id] = tick
            if not math.isfinite(tick) or not 0.0 < tick < 1.0:
                self._mark_place_result(
                    "FAILED", f"invalid CLOB tick size: {tick!r}")
                return None
            # Round DOWN so tick normalization can never exceed the EV-bounded
            # maximum supplied by the trade guard.
            price = round(math.floor((price + 1e-12) / tick) * tick, 6)
            lo, hi = max(0.01, tick), min(0.99, 1.0 - tick)
            if not (lo <= price <= hi):
                self._mark_place_result("SKIP", f"price {price} outside [{lo},{hi}] tick={tick}")
                return None

            shares = round(size_usd / price, 2)
            notional = round(shares * price, 2)
            min_usd = max(1.0, float(self.cfg.risk.min_position_usd))
            if shares <= 0 or notional + 1e-9 < min_usd:
                self._mark_place_result("SKIP", f"order ${notional:.2f} < min ${min_usd:.2f}")
                return None
            fitted_notional, fitted_shares, fit_reason = self._fit_to_visible_ask_depth(
                side, price, notional, min_usd)
            if fit_reason:
                self._mark_place_result("NO_LIQUIDITY", fit_reason)
                return None
            notional, shares = fitted_notional or notional, fitted_shares or shares

            # Tick/negative-risk metadata are immutable for the token but their
            # first reads are network calls.  Warm and cache them before the
            # balance/signing boundary; never fetch metadata after signing.
            preliminary_reason = self._final_market_and_risk_check(
                market, token_id, side, price, notional, shares,
                pred=pred, decision=decision, order_kind=order_kind,
                allow_existing=allow_existing)
            if preliminary_reason:
                self._mark_place_result("SKIP", preliminary_reason)
                return None
            if token_id not in self._neg_risk_cache:
                if is_simulate() and not hasattr(self._clob, "get_neg_risk"):
                    # Hermetic fake SDKs cannot submit to the exchange.
                    self._neg_risk_cache[token_id] = False
                else:
                    try:
                        self._neg_risk_cache[token_id] = _strict_neg_risk(
                            await self._clob_call(
                                self._clob.get_neg_risk, token_id))
                    except Exception as exc:  # no signing/submission has occurred
                        full = self._full_clob_error(exc)
                        self._mark_place_result(
                            "FAILED", f"negative-risk metadata: {full}")
                        return None
                preliminary_reason = self._final_market_and_risk_check(
                    market, token_id, side, price, notional, shares,
                    pred=pred, decision=decision, order_kind=order_kind,
                    allow_existing=allow_existing)
                if preliminary_reason:
                    self._mark_place_result("SKIP", preliminary_reason)
                    return None

            try:
                ba = await self._clob_call(
                    self._clob.get_balance_allowance,
                    BalanceAllowanceParams(
                        asset_type=AssetType.COLLATERAL,
                        signature_type=self.cfg.pm_signature_type))
                usdc = self._parse_usdc_amount(ba.get("balance", 0))
                allow = self._parse_allowance(ba)
            except Exception as exc:  # noqa: BLE001
                full = self._full_clob_error(exc)
                self._mark_place_result("FAILED", f"balance/allowance check: {full}")
                return None
            rate = market.taker_fee_rate if market.fees_enabled else 0.0
            estimated_fee = fee_usd(shares, price, rate)
            total_cost = notional + estimated_fee
            if usdc + 1e-9 < total_cost:
                self._mark_place_result(
                    "SKIP",
                    f"USDC ${usdc:.2f} < fee-inclusive order ${total_cost:.2f}")
                return None
            if allow + 1e-9 < total_cost:
                self._mark_place_result(
                    "FAILED",
                    f"USDC allowance ${allow:.2f} < fee-inclusive ${total_cost:.2f}")
                return None
            # The balance call can outlive a quote. Refit once before journaling,
            # then hold these exact amounts fixed for the durable intent.
            fitted_notional, fitted_shares, fit_reason = self._fit_to_visible_ask_depth(
                side, price, notional, min_usd)
            if fit_reason:
                self._mark_place_result("NO_LIQUIDITY", fit_reason)
                return None
            notional, shares = fitted_notional or notional, fitted_shares or shares
            preliminary_reason = self._final_market_and_risk_check(
                market, token_id, side, price, notional, shares,
                usdc=usdc, allowance=allow, pred=pred, decision=decision,
                order_kind=order_kind, allow_existing=allow_existing)
            if preliminary_reason:
                self._mark_place_result("SKIP", preliminary_reason)
                return None

            order_type_name = str(self.cfg.risk.live_order_type or "FOK").upper()
            if order_type_name not in {"FOK", "FAK"}:
                order_type_name = "FOK"
            order_type = getattr(OrderType, order_type_name)
            attempts = max(1, int(self.cfg.risk.live_order_attempts))
            delay = max(0.0, float(self.cfg.risk.live_order_retry_delay))
            intent_key = uuid.uuid4().hex
            # This commit happens before any post_order call. It is the recovery
            # anchor if the process dies or the network times out after acceptance.
            self.db.create_order_intent(
                intent_key, market_id=market.market_id, token_id=token_id,
                side=side, order_type=order_type_name, requested_price=price,
                requested_notional=notional, requested_shares=shares,
                attempts=0, status="SUBMITTING")

            log.info("[exec] PLACE slug=%s token=%s side=%s price=%.4f size=$%.2f "
                     "shares=%.2f type=%s secs_left=%.0f bid=%s ask=%s tick=%.4f bal=$%.2f intent=%s",
                     market.event_id, token_id, side, price, notional, shares,
                     order_type_name, secs_left, self._best(side, "bid"),
                     self._best(side, "ask"), tick, usdc, intent_key)

            for attempt in range(1, attempts + 1):
                # H-2 (TOCTOU): re-read balance immediately before EACH sign so a
                # concurrent withdrawal/redemption between the initial check and
                # submission cannot sign an order the wallet can no longer cover.
                try:
                    ba = await self._clob_call(
                        self._clob.get_balance_allowance,
                        BalanceAllowanceParams(
                            asset_type=AssetType.COLLATERAL,
                            signature_type=self.cfg.pm_signature_type))
                    usdc = self._parse_usdc_amount(ba.get("balance", 0))
                    allow = self._parse_allowance(ba)
                except Exception as exc:  # noqa: BLE001
                    full = self._full_clob_error(exc)
                    self.db.update_order_intent(
                        intent_key, status="FAILED",
                        error=f"pre-sign balance recheck: {full}", attempts=attempt)
                    self._mark_place_result("FAILED", f"pre-sign balance recheck: {full}")
                    return None
                estimated_fee = fee_usd(shares, price, rate)
                total_cost = round(notional, 2) + estimated_fee
                if usdc + 1e-9 < total_cost or allow + 1e-9 < total_cost:
                    self.db.update_order_intent(
                        intent_key, status="FAILED",
                        error=f"balance/allowance fell below order at sign "
                              f"(usdc ${usdc:.2f} allow ${allow:.2f} need ${total_cost:.2f})",
                        attempts=attempt)
                    self._mark_place_result(
                        "SKIP", f"balance/allowance below order at sign "
                        f"(usdc ${usdc:.2f} need ${total_cost:.2f})")
                    return None
                final_reason = self._final_market_and_risk_check(
                    market, token_id, side, price, notional, shares,
                    usdc=usdc, allowance=allow, pred=pred, decision=decision,
                    order_kind=order_kind, allow_existing=allow_existing,
                    record_final=True)
                if final_reason:
                    self.db.update_order_intent(
                        intent_key, status="FAILED", error=final_reason,
                        attempts=attempt)
                    self._mark_place_result("SKIP", final_reason)
                    return None
                final_validated_ns = time.monotonic_ns()
                args = MarketOrderArgs(
                    token_id=token_id, amount=round(notional, 2), side=BUY,
                    price=price, order_type=order_type,
                    user_usdc_balance=usdc)
                try:
                    signed = await self._clob_call(self._clob.create_market_order, args)
                except Exception as exc:  # local signing/build failure: no order posted
                    full = self._full_clob_error(exc)
                    self.db.update_order_intent(intent_key, status="FAILED", error=full,
                                                attempts=attempt)
                    self._mark_place_result("FAILED", full)
                    return None

                signed_ns = time.monotonic_ns()
                self._metrics.observe_ns(
                    "final_validation_to_order_signed",
                    signed_ns - final_validated_ns)
                # Signing is synchronous SDK work and can be slow even though it
                # runs off-loop.  Recheck every mutable local safety input before
                # allowing the signed object to reach the HTTP client.
                post_sign_reason = self._final_market_and_risk_check(
                    market, token_id, side, price, notional, shares,
                    usdc=usdc, allowance=allow, pred=pred, decision=decision,
                    order_kind=order_kind, allow_existing=allow_existing)
                if post_sign_reason:
                    self.db.update_order_intent(
                        intent_key, status="FAILED",
                        error=f"post-sign validation: {post_sign_reason}",
                        attempts=attempt)
                    self._mark_place_result("SKIP", post_sign_reason)
                    return None

                signed_ref = self._order_ref_from_signed(signed)
                if not signed_ref:
                    # SignedOrderV2 deliberately carries no ``orderID`` field.
                    # Derive the exact EIP-712 order hash used by the CLOB and
                    # persist it *before* post_order.  Without this, a timeout
                    # after server acceptance leaves an UNKNOWN intent that
                    # cannot be queried safely after restart.
                    signed_ref = self._derive_v2_order_hash(
                        signed, self._neg_risk_cache[token_id])
                if not signed_ref:
                    reason = ("cannot derive deterministic CLOB order id; "
                              "submission refused")
                    self.db.update_order_intent(
                        intent_key, status="FAILED", error=reason,
                        attempts=attempt)
                    self._mark_place_result("FAILED", reason)
                    log.critical("[exec] %s intent=%s", reason, intent_key)
                    return None
                self._last_order_key = (intent_key, attempt)
                self.db.update_order_intent(
                    intent_key, status="SUBMITTING", attempts=attempt,
                    order_ref=signed_ref)
                submission_timing: dict[str, int] = {}
                try:
                    # Request the immediate order/trade-id response. SDK 1.1 can
                    # otherwise poll settlement transaction hashes for ~30s,
                    # exceeding the application's bounded live-call timeout even
                    # after the exchange has accepted the order.
                    resp = await self._clob_call(
                        self._post_order_timed, signed, order_type,
                        submission_timing)
                except Exception as exc:  # noqa: BLE001
                    submission_begin_ns = submission_timing.get("begin_ns")
                    if submission_begin_ns is not None:
                        self._metrics.observe_ns(
                            "order_signed_to_http_submission_begin",
                            submission_begin_ns - signed_ns)
                    full = self._full_clob_error(exc)
                    ref = self._order_ref_from_exception(exc) or signed_ref
                    if self._is_no_fill_error(exc):
                        self.db.update_order_intent(
                            intent_key, status="NO_FILL", order_ref=ref, error=full)
                        if attempt < attempts:
                            if delay:
                                await asyncio.sleep(delay)
                            self.db.update_order_intent(intent_key, status="SUBMITTING")
                            continue
                        self._mark_place_result("NO_FILL", full, ref)
                        return None
                    if (not self._is_ambiguous_partial_fill_error(exc)
                            and not self._is_temporary_error(exc)):
                        # Explicit validation/account rejection is known not to
                        # have produced a live order.
                        self.db.update_order_intent(
                            intent_key, status="FAILED", order_ref=ref, error=full)
                        self._mark_place_result("FAILED", full, ref)
                        return None

                    # Timeout/connection/5xx after post is AMBIGUOUS. A worker
                    # thread may still complete and the server may have accepted
                    # the order. Never retry; journal UNKNOWN and block the market.
                    self.db.update_order_intent(
                        intent_key, status="UNKNOWN", order_ref=ref, error=full)
                    self._ambiguous_since_ns[intent_key] = time.monotonic_ns()
                    self._mark_place_result("UNKNOWN", full, ref)
                    log.critical("[exec] AMBIGUOUS SUBMISSION intent=%s ref=%s — "
                                 "not retrying; market blocked pending reconciliation: %s",
                                 intent_key, ref or "-", full)
                    await self.bus.publish(
                        EventType.ERROR_DETECTED, where="execution",
                        error=f"ambiguous live submission {intent_key}: {full}")
                    return None

                acknowledgement_ns = time.monotonic_ns()
                submission_begin_ns = submission_timing.get(
                    "begin_ns", acknowledgement_ns)
                self._metrics.observe_ns(
                    "order_signed_to_http_submission_begin",
                    submission_begin_ns - signed_ns)
                self._metrics.observe_ns(
                    "http_submission_to_exchange_acknowledgement",
                    acknowledgement_ns - submission_begin_ns)
                ref = self._order_ref_from_response(resp) or signed_ref
                response_json = self._response_json(resp)
                log.info("[exec] CLOB ACK intent=%s ref=%s status=%s",
                         intent_key, ref or "-",
                         str(resp.get("status", "missing"))[:64]
                         if isinstance(resp, dict) else "malformed")
                if self._is_filled(resp):
                    fill = await self._resolve_live_fill(
                        resp, ref, order_type_name, price, notional, shares)
                    if fill is None:
                        reason = "matched response lacked reconcilable fill amounts"
                        self.db.update_order_intent(
                            intent_key, status="UNKNOWN", order_ref=ref,
                            response_json=response_json, error=reason)
                        self._ambiguous_since_ns[intent_key] = time.monotonic_ns()
                        self._mark_place_result("UNKNOWN", reason, ref)
                        return None
                    fill_price, fill_notional, fill_shares = fill
                    rate = market.taker_fee_rate if market.fees_enabled else 0.0
                    fees = fee_usd(fill_shares, fill_price, rate)
                    self._mark_fill_result(
                        fill_price, fill_notional, fill_shares, fees)
                    self.db.update_order_intent(
                        intent_key, status="FILLED_PENDING_LEDGER", order_ref=ref,
                        response_json=response_json)
                    log.info("[exec] LIVE %s FILLED ref=%s actual=$%.2f/%.4fsh @ %.4f fee~$%.4f",
                             order_type_name, ref or "-", fill_notional,
                             fill_shares, fill_price, fees)
                    return ref or f"intent-{intent_key}"

                status = str((resp or {}).get("status", "")).lower()
                explicit_no_fill = status in {"unmatched", "cancelled", "canceled", "killed"}
                if explicit_no_fill:
                    self.db.update_order_intent(
                        intent_key, status="NO_FILL", order_ref=ref,
                        response_json=response_json)
                    if attempt < attempts:
                        if delay:
                            await asyncio.sleep(delay)
                        self.db.update_order_intent(intent_key, status="SUBMITTING")
                        continue
                    self._mark_place_result(
                        "NO_FILL", f"not filled; exchange status={status}", ref)
                    return None

                rejection = self._response_rejection_reason(resp)
                if rejection:
                    # A generic FAK kill can follow a partial match, even when
                    # delivered as a normal response instead of an exception.
                    # Preserve that as UNKNOWN; every other explicit API error is
                    # a confirmed server rejection and must not strand PENDING.
                    if (order_type_name == "FAK"
                            and self._is_ambiguous_partial_fill_error(
                                RuntimeError(rejection))):
                        self.db.update_order_intent(
                            intent_key, status="UNKNOWN", order_ref=ref,
                            response_json=response_json, error=rejection)
                        self._ambiguous_since_ns[intent_key] = time.monotonic_ns()
                        self._mark_place_result("UNKNOWN", rejection, ref)
                    else:
                        self.db.update_order_intent(
                            intent_key, status="FAILED", order_ref=ref,
                            response_json=response_json, error=rejection)
                        self._mark_place_result("FAILED", rejection, ref)
                    return None

                # delayed/live/pending/unknown responses may still fill. Do not
                # classify them as no-fill and do not submit another order.
                self.db.update_order_intent(
                    intent_key, status="PENDING", order_ref=ref,
                    response_json=response_json,
                    error=f"non-final response status={status or 'missing'}")
                self._ambiguous_since_ns[intent_key] = time.monotonic_ns()
                self._mark_place_result(
                    "PENDING", f"non-final exchange status={status or 'missing'}", ref)
                return None

            self.db.update_order_intent(intent_key, status="NO_FILL")
            self._mark_place_result("NO_FILL", "live placement exhausted")
            return None
        except Exception as exc:  # noqa: BLE001
            full = self._full_clob_error(exc)
            if intent_key:
                # Fail closed. Once an intent exists, an unexpected exception may
                # have occurred after signing/submission; preserve it as UNKNOWN.
                self.db.update_order_intent(intent_key, status="UNKNOWN", error=full)
                self._ambiguous_since_ns.setdefault(intent_key, time.monotonic_ns())
                self._mark_place_result("UNKNOWN", full)
            else:
                self._mark_place_result("FAILED", full)
            log.error("[exec] live order setup error: %s", full)
            await self.bus.publish(EventType.ERROR_DETECTED, where="execution", error=full)
            return None

    async def _clob_call(self, func, *args):
        """Run the synchronous, non-thread-safe CLOB SDK off the feed loop.

        If the deadline fires, the Python worker thread cannot be force-killed.
        Keep the client lock owned until that worker really exits so a recovery
        query never overlaps an ambiguous submission on the same SDK session.
        """
        timeout = max(0.1, float(self.cfg.risk.live_call_timeout))
        await asyncio.wait_for(self._clob_call_lock.acquire(), timeout=timeout)
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, lambda: func(*args))
        deferred_release = False

        def release_after_worker(_future) -> None:
            if self._clob_call_lock.locked():
                self._clob_call_lock.release()

        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            if not future.done():
                deferred_release = True
                future.add_done_callback(release_after_worker)
            raise
        finally:
            if not deferred_release and self._clob_call_lock.locked():
                self._clob_call_lock.release()

    def _post_order_timed(self, signed, order_type,
                          timing: dict[str, int]):
        """Record the monotonic instant at which the SDK submission starts."""
        timing["begin_ns"] = time.monotonic_ns()
        return self._post_order_deferred(signed, order_type)

    def _post_order_deferred(self, signed, order_type):
        """Post without the SDK's best-effort transaction-hash polling.

        Capability is inspected before the one and only submission call. We
        never retry a ``TypeError`` after calling ``post_order`` because the
        exchange may already have accepted that request.
        """
        import inspect
        params = inspect.signature(self._clob.post_order).parameters
        if "defer_exec" in params:
            return self._clob.post_order(
                signed, order_type, defer_exec=True)
        return self._clob.post_order(signed, order_type)

    @staticmethod
    def _response_json(payload, limit: int = 8000) -> str:
        """Serialize an SDK response as strict, always-parseable recovery JSON.

        Slicing a large JSON string at 8,000 characters corrupts it and can make
        a ``FILLED_PENDING_LEDGER`` intent impossible to recover after a crash.
        Oversized responses retain the fields needed to identify and account for
        the order while dropping nonessential bulk.
        """
        def clean(value, depth: int = 0):
            if depth > 8:
                return "<max-depth>"
            if isinstance(value, dict):
                result = {}
                for key, child in value.items():
                    name = str(key)
                    normalized = name.lower().replace("-", "_")
                    if any(fragment in normalized for fragment in (
                            "authorization", "signature", "signed_order",
                            "private_key", "api_key", "secret", "passphrase",
                            "password")):
                        result[name] = "<redacted>"
                    else:
                        result[name] = clean(child, depth + 1)
                return result
            if isinstance(value, (list, tuple)):
                return [clean(child, depth + 1) for child in value]
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            return str(value)

        cleaned = clean(payload)
        encoded = json.dumps(
            cleaned, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(encoded) <= max(256, int(limit)):
            return encoded
        critical = (
            "success", "status", "orderID", "orderId", "id", "hash",
            "order_hash", "tradeIDs", "transactionsHashes", "makingAmount",
            "making_amount", "takingAmount", "taking_amount", "size_matched",
            "sizeMatched", "matched_size", "matchedSize", "average_price",
            "averagePrice", "price", "error", "errorMsg", "message",
        )
        def compact(value):
            if isinstance(value, str):
                return value[:1000]
            if isinstance(value, list):
                return [compact(child) for child in value[:25]]
            if isinstance(value, dict):
                return {str(key): compact(child)
                        for key, child in list(value.items())[:25]}
            return value
        if isinstance(cleaned, dict):
            summary = {key: compact(cleaned[key])
                       for key in critical if key in cleaned}
        else:
            summary = {"payload_type": type(payload).__name__}
        summary["_truncated"] = True
        return json.dumps(
            summary, sort_keys=True, separators=(",", ":"), allow_nan=False)

    async def _resolve_live_fill(self, response: dict, order_ref: str | None,
                                 order_type: str, fallback_price: float,
                                 requested_notional: float,
                                 requested_shares: float) -> Optional[tuple[float, float, float]]:
        """Resolve actual notional/shares; never call a FAK partial fill full."""
        parsed = self._fill_from_payload(
            response, fallback_price, requested_notional, requested_shares)
        if parsed is not None:
            return parsed
        if order_ref and hasattr(self._clob, "get_order"):
            try:
                order = await self._clob_call(self._clob.get_order, order_ref)
                parsed = self._fill_from_payload(
                    order, fallback_price, requested_notional, requested_shares)
                if parsed is not None:
                    return parsed
            except Exception as exc:  # noqa: BLE001
                log.error("[exec] fill reconciliation failed ref=%s: %s",
                          order_ref, self._full_clob_error(exc))
        # FOK is all-or-nothing by definition. A final matched FOK may safely use
        # the requested amount when an older client omits amount fields. FAK may
        # not: doing so is the partial-fill accounting bug this code closes.
        if order_type == "FOK" and self._is_filled(response):
            return fallback_price, requested_notional, requested_shares
        return None

    @staticmethod
    def _fill_from_payload(payload, fallback_price: float,
                           requested_notional: float,
                           requested_shares: float) -> Optional[tuple[float, float, float]]:
        if not isinstance(payload, dict):
            return None

        def number(*keys):
            for key in keys:
                value = payload.get(key)
                if value not in (None, ""):
                    try:
                        return float(value)
                    except (TypeError, ValueError):
                        pass
            return None

        making = number("makingAmount", "making_amount")
        taking = number("takingAmount", "taking_amount")
        if making and making > 0 and taking and taking > 0:
            # For a binary-token BUY the USD amount is the smaller quantity and
            # shares the larger, regardless of which CLOB field names it maker/
            # taker. Some clients expose base units; normalize both together.
            notional, shares = min(making, taking), max(making, taking)
            if (notional > max(requested_notional * 1.5, 10.0)
                    or shares > max(requested_shares * 1.5, 10.0)):
                notional /= 1_000_000.0
                shares /= 1_000_000.0
            if (notional > 0 and shares > 0
                    and notional <= requested_notional * 1.02 + 1e-9):
                price = notional / shares
                if 0.001 <= price <= 0.999:
                    return price, notional, shares

        matched = number("size_matched", "sizeMatched", "matched_size", "matchedSize")
        if matched and matched > 0:
            if matched > max(requested_shares * 1.5, 10.0):
                matched /= 1_000_000.0
            price = number("average_price", "averagePrice", "price") or fallback_price
            if 0.001 <= price <= 0.999:
                return price, matched * price, matched
        return None

    @staticmethod
    def _order_ref_from_signed(signed) -> Optional[str]:
        if isinstance(signed, dict):
            for key in ("orderID", "orderId", "id", "hash", "order_hash"):
                value = signed.get(key)
                if value:
                    return str(value)
        for key in ("orderID", "orderId", "id", "hash", "order_hash"):
            value = getattr(signed, key, None)
            if value:
                return str(value)
        return None

    def _derive_v2_order_hash(self, signed, neg_risk: bool) -> Optional[str]:
        """Derive the server's V2 order id from a signed order.

        py-clob-client-v2's ``SignedOrderV2`` has no id/hash attribute, but its
        audited V2 exchange builder exposes the canonical EIP-712 hash routine.
        This value is queryable through ``get_order`` even when the HTTP response
        to ``post_order`` is lost.  Return ``None`` on any SDK/API mismatch so the
        caller can refuse submission before capital is put at risk.
        """
        try:
            from py_clob_client_v2.config import get_contract_config
            from py_clob_client_v2.order_utils import ExchangeOrderBuilderV2

            order_builder = getattr(self._clob, "builder", None)
            signer = getattr(order_builder, "signer", None)
            if signer is None:
                return None
            contract = get_contract_config(137)
            address_name = ("neg_risk_exchange_v2" if neg_risk
                            else "exchange_v2")
            address = getattr(contract, address_name, None)
            if not address:
                return None
            hasher = ExchangeOrderBuilderV2(address, 137, signer)
            typed_data = hasher.build_order_typed_data(signed)
            order_hash = str(hasher.build_order_hash(typed_data))
            if re.fullmatch(r"0x[0-9a-fA-F]{64}", order_hash):
                return order_hash.lower()
        except Exception as exc:  # noqa: BLE001
            log.error("[exec] V2 order hash derivation failed: %s",
                      self._full_clob_error(exc))
        return None

    @staticmethod
    def _order_ref_from_response(resp) -> Optional[str]:
        if not isinstance(resp, dict):
            return None
        ref = resp.get("orderID") or resp.get("orderId")
        return str(ref) if ref else None

    @staticmethod
    def _response_rejection_reason(resp) -> Optional[str]:
        """Return a server-confirmed rejection message from a normal response.

        Some CLOB failures are returned as dictionaries rather than raised. They
        are not transport ambiguity and must not remain PENDING forever.
        """
        if not isinstance(resp, dict):
            return None
        for key in ("errorMsg", "error"):
            value = resp.get(key)
            if value not in (None, "", False):
                return f"{key}={str(value)[:1000]}"
        if resp.get("success") is False:
            message = resp.get("message")
            return (f"message={str(message)[:1000]}" if message not in (None, "")
                    else "success=false")
        if str(resp.get("status") or "").lower() in {"error", "failed", "rejected"}:
            return f"status={resp.get('status')}"
        return None

    @staticmethod
    def _parse_usdc_amount(raw) -> float:
        """Parse a six-decimal on-chain USDC value, failing closed to zero."""
        try:
            value = float(raw or 0.0)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value) or value < 0.0:
            return 0.0
        return value / 1_000_000.0

    @staticmethod
    def _parse_allowance(ba: dict) -> float:
        """USDC spend allowance in dollars. Polymarket's get_balance_allowance
        returns EITHER a scalar 'allowance' OR a per-exchange 'allowances' dict
        (each value max-uint256 = unlimited). The order can route to any approved
        exchange, so take the max. Reading the wrong key falsely reports $0."""
        raw = ba.get("allowance")
        if raw is None:
            raw = ba.get("allowances")
        if isinstance(raw, dict):
            vals = []
            for value in raw.values():
                try:
                    parsed = float(value or 0.0)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(parsed) and parsed >= 0.0:
                    vals.append(parsed)
            raw = max(vals) if vals else 0.0
        return ExecutionDepartment._parse_usdc_amount(raw)

    def _best(self, side: str, which: str) -> str:
        """(#13) Best bid/ask of the side's PM book, as a printable string."""
        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        val = book.best_bid if which == "bid" else book.best_ask
        return f"{val:.3f}" if val is not None else "-"

    @staticmethod
    def _full_clob_error(exc: Exception) -> str:
        """Return useful CLOB diagnostics without signed/authenticated payloads."""
        def safe(value, limit: int = 600) -> str:
            text = str(value)[:limit]
            # JSON, repr, and header-like secret fields.  Signatures and private
            # keys are often long hex values, so redact those independently too.
            text = re.sub(
                r"(?i)(authorization|signature|signed[_ -]?order|private[_ -]?key|"
                r"api[_ -]?key|secret|passphrase|password)"
                r"([\"']?\s*[:=]\s*[\"']?)[^,}\]\s\"']+",
                r"\1\2<redacted>", text)
            text = re.sub(r"0x[0-9a-fA-F]{96,}", "<redacted-long-hex>", text)
            return text

        parts = [type(exc).__name__, f"message={safe(str(exc))}"]
        for attr in ("status_code", "error_message", "error_msg", "msg"):
            v = getattr(exc, attr, None)
            if v not in (None, ""):
                parts.append(f"{attr}={safe(v)!r}")
        resp = getattr(exc, "response", None) or getattr(exc, "resp", None)
        if resp is not None:
            for attr in ("status_code", "reason"):
                v = getattr(resp, attr, None)
                if v not in (None, ""):
                    parts.append(f"resp.{attr}={safe(v)}")
        return " | ".join(parts)

    @classmethod
    def _is_temporary_error(cls, exc: Exception) -> bool:
        """True for ambiguous transport/server failures (5xx, timeout, etc.).

        These are deliberately *not* retried after post_order; the distinction
        tells the caller to persist UNKNOWN instead of a confirmed rejection.
        """
        text = repr(exc).lower()
        # permanent — never retry these
        permanent = ("invalid order" in text or "invalid signature" in text
                     or "not enough balance" in text or "allowance" in text
                     or "tick" in text or "min size" in text or "minimum" in text
                     or "unauthorized" in text or "forbidden" in text)
        if permanent:
            return False
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status == 429 or status >= 500
        return any(k in text for k in (
            "timeout", "timed out", "temporarily", "rate limit", "connection",
            "[500]", "[502]", "[503]", "[504]", "status_code=5"))

    @staticmethod
    def _order_ref_from_exception(exc: Exception) -> Optional[str]:
        text = repr(exc)
        match = re.search(r"['\"]orderI[Dd]['\"]\s*:\s*['\"]([^'\"]+)", text)
        return match.group(1) if match else None

    @staticmethod
    def _is_no_fill_error(exc: Exception) -> bool:
        """True when Polymarket accepted a FOK/FAK request but found no fill."""
        text = repr(exc).lower().replace("\\'", "'")
        return (
            "fok orders are fully filled or killed" in text
            or "couldn't be fully filled" in text
            or "could not be fully filled" in text
            or "no orders found to match with fak order" in text
        )

    @staticmethod
    def _is_ambiguous_partial_fill_error(exc: Exception) -> bool:
        """FAK can legitimately partially fill before the remainder is killed.

        A generic FAK message therefore proves neither zero fill nor full fill;
        preserve it as UNKNOWN for order-id/wallet reconciliation and never retry.
        """
        text = repr(exc).lower().replace("\\'", "'")
        return ("fak orders are partially filled or killed" in text
                and "no orders found to match with fak order" not in text)

    @staticmethod
    def _is_fok_no_fill_error(exc: Exception) -> bool:
        return ExecutionDepartment._is_no_fill_error(exc)

    @staticmethod
    def _is_filled(resp) -> bool:
        """True only if the CLOB response confirms the order matched/filled.

        Conservative: requires a matched/filled status and rejects any explicit
        failure/error. Some official responses omit the redundant success field.
        """
        if not isinstance(resp, dict):
            return False
        if resp.get("errorMsg") or resp.get("error"):
            return False
        status = str(resp.get("status", "")).lower()
        success = resp.get("success", None)
        filled_states = {"matched", "filled"}
        if success is False:
            return False
        return status in {"matched", "filled"} or (success is True and status in filled_states)


if __name__ == "__main__":
    import os
    os.environ["QPX_SIMULATE"] = "1"
    from data_department import DataDepartment
    from market_discovery_department import MarketDiscoveryDepartment
    from quant_department import QuantDepartment
    from risk_department import RiskDepartment

    async def _demo() -> None:
        dd = DataDepartment(); await dd.start(); await asyncio.sleep(2.5)
        market = await MarketDiscoveryDepartment(dd.data).discover()
        get_state().set_market(market)
        pred = QuantDepartment(dd.data).predict(market)
        dec = RiskDepartment(dd.data).evaluate(pred)
        pos = await ExecutionDepartment(dd.data).execute(pred, dec)
        print("position:", pos)
        await dd.stop()

    asyncio.run(_demo())
