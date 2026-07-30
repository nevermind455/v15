"""
scheduler.py — Continuous trading loop for QUANTUM PRIME X.

CONTINUOUS SETTLEMENT MODE: the trading loop never blocks on settlement. Each
market advances through an independent lifecycle persisted in the `markets`
table:

    DISCOVERED -> ANALYZED -> TRADED -> AWAITING_SETTLEMENT -> SETTLED

The loop discovers a market, analyzes + trades it, waits out the market window
(lock then expiry), captures the at-expiry price, moves the market to
AWAITING_SETTLEMENT, and immediately rotates to the next market. The separate
SettlementChecker (settlement_department.py) resolves AWAITING_SETTLEMENT
markets in the background — a delayed official result never stops future trades.
Duplicate trades on the same market_id are blocked in-memory and in the DB.
"""
from __future__ import annotations

# When run directly as a self-test, set a compressed cycle BEFORE the imports
# below trigger config creation (config is read once, at first get_config()).
if __name__ == "__main__":
    import os as _os, tempfile as _tf
    # Self-test writes to a THROWAWAY DB (not the live trading DB) so its synthetic
    # SIM markets never pile up in the real AWAITING_SETTLEMENT pending queue.
    _selftest_db = _os.path.join(_tf.gettempdir(), "qpx_selftest.db")
    for _k, _v in {"QPX_SIMULATE": "1", "QPX_MARKET_SECONDS": "4",
                   "QPX_TRADE_OPEN": "3", "QPX_TRADE_CLOSE": "1", "QPX_LOCK": "1",
                   "QPX_GRACE": "1", "QPX_SETTLE_LAG": "6", "QPX_TRADE_POLL": "1",
                   "QPX_REQUIRE_PREPARED_MARKET": "0",
                   "QPX_STARTUP_WARMUP_SEC": "0",
                   "QPX_NEXT_PREP_LEAD_SEC": "4",
                   "QPX_NEXT_PREP_POLL_SEC": "0.25",
                   "QPX_DB_PATH": _selftest_db}.items():
        _os.environ.setdefault(_k, _v)

import asyncio
import math
import random
import time

from config import BotMode, get_config, now_et
from data_department import DataDepartment
from database import get_db
from decision_snapshot import (
    decision_timestamp_iso,
    quality_limits_from_config,
    sample_quality_valid,
)
from entry_policy import (
    entry_time_ready,
    forced_entry_deadline_state,
    required_entry_edge,
    strong_entry_signal,
)
from event_bus import EventType, get_bus
from execution_department import ExecutionDepartment
from logger import get_logger
from market_discovery_department import (
    PREPARED_MARKET_TIME_TOLERANCE_SECONDS,
    MarketDiscoveryDepartment,
)
from market_pipeline import (
    NextMarketPreparer,
    StandbyPreparation,
    active_pipeline_readiness,
)
from quant_department import QuantDepartment
from risk_department import RiskDepartment
from state_manager import MarketPhase, get_state
from shadow_runner import ShadowRunner
from trade_guard import TradeGuard
from trading_costs import net_edge as execution_net_edge
from trading_costs import notional_for_total_cost

log = get_logger("system")


class Scheduler:
    def __init__(self, data_dept: DataDepartment, portfolio, dashboard=None) -> None:
        self.cfg = get_config()
        self.data_dept = data_dept
        self.data = data_dept.data
        self.state = get_state()
        self.bus = get_bus()
        self.db = get_db()
        self.portfolio = portfolio
        self.dashboard = dashboard

        self.discovery = MarketDiscoveryDepartment(self.data)
        self.quant = QuantDepartment(self.data)
        self.risk = RiskDepartment(self.data, portfolio=portfolio)
        self.guard = TradeGuard(self.data)
        self.execution = ExecutionDepartment(
            self.data, final_guard=self.guard, final_risk=self.risk)
        self.preparer = NextMarketPreparer(self.discovery, self.execution)
        self.shadow = ShadowRunner(self.data, risk=self.risk, guard=self.guard)
        self._running = False
        self._started_monotonic = time.monotonic()
        self.max_cycles: int | None = None
        self._active_market = None              # market currently in its live window
        self._active_market_prepared = False
        self._active_market_preparation_reason = "cold discovery"
        self._standby_task: asyncio.Task | None = None
        self._handoff_preparation: tuple[str, StandbyPreparation] | None = None
        self._sampler_task: asyncio.Task | None = None
        self._warm_task: asyncio.Task | None = None
        # Detached advisory audits; held only so they aren't GC'd mid-flight.
        self._arb_tasks: set[asyncio.Task] = set()
        self._last_prune = 0.0
        self._discover_failures = 0

    async def run(self) -> None:
        self._running = True
        self._started_monotonic = time.monotonic()
        await self.execution.start()
        # Pre-warm the live CLOB client off the event loop so the first order isn't
        # delayed by the auth handshake (no-op outside LIVE mode).
        self._warm_task = asyncio.create_task(
            asyncio.to_thread(self.execution.warm_live_client),
            name="qpx-clob-warmup")
        # Live order-book snapshot collector — real depth can't be backfilled.
        self._sampler_task = asyncio.create_task(
            self._book_sampler(), name="qpx-book-sampler")
        cycles = 0
        try:
            while self._running:
                try:
                    await self._run_cycle()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 — never let one cycle kill the bot
                    await self._discard_standby()
                    self._active_market = None
                    self.data_dept.clear_pm_tokens()
                    log.error("[scheduler] cycle error: %r", exc)
                    await self.bus.publish(EventType.ERROR_DETECTED, where="scheduler",
                                           error=repr(exc))
                    await asyncio.sleep(1.0)
                cycles += 1
                if self.max_cycles and cycles >= self.max_cycles:
                    log.info("[scheduler] reached max_cycles=%d, stopping", self.max_cycles)
                    break
        finally:
            self._running = False
            helpers = [task for task in (
                self._warm_task, self._sampler_task, self._standby_task)
                       if task is not None]
            for task in helpers:
                if not task.done():
                    task.cancel()
            if helpers:
                await asyncio.gather(*helpers, return_exceptions=True)
            self._warm_task = None
            self._sampler_task = None
            self._standby_task = None
            self.preparer.reset()
            self._handoff_preparation = None
            self._active_market_prepared = False
            await self.execution.stop()

    def stop(self) -> None:
        self._running = False
        standby_task = getattr(self, "_standby_task", None)
        if standby_task is not None:
            standby_task.cancel()
        for task in tuple(self._arb_tasks):
            task.cancel()

    async def _prune_snapshots(self) -> None:
        """Bound book_snapshots on disk. Hourly, and never fatal.

        Runs at discovery rather than near expiry so the DELETE cannot contend
        with the execution path during the fine-cadence window.
        """
        days = self.cfg.cycle.book_snapshot_retention_days
        if days is None or days <= 0:
            return
        now = time.monotonic()
        if now - self._last_prune < 3600.0:
            return
        self._last_prune = now
        try:
            # Off-loop: even chunked, a backlog prune is far too slow to run
            # inline. The DB connection is check_same_thread=False and lock
            # guarded, so a worker thread is safe.
            removed = await asyncio.to_thread(self.db.prune_book_snapshots, days)
        except Exception as exc:  # noqa: BLE001 — housekeeping is never fatal
            log.warning("[scheduler] snapshot prune failed: %s", exc)
            return
        if removed:
            log.info("[scheduler] pruned %d book snapshots older than %.1fd",
                     removed, float(days))

    def _spawn_arb_audit(self, market) -> None:
        """Fire the terminal-vs-Polymarket definition audit off the hot path.

        Deliberately a detached task: it makes a Gamma REST call, and early
        entry can commit ~30s after open, so this must never add latency to
        discovery. Advisory only — it cannot gate or delay a trade, and any
        failure is swallowed after logging.
        """
        if not self.cfg.cycle.arb_audit_enabled:
            return

        async def _run() -> None:
            try:
                from arbitrage_department import ArbitrageDetector
                report = await ArbitrageDetector(self.data).check(market)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — advisory audit
                log.debug("[arb-audit] %s skipped: %s", market.market_id, exc)
                return
            if report.classification == "ALIGNED":
                log.debug("[arb-audit] %s aligned", market.market_id)
                return
            # A definition mismatch means the engine may be scoring a different
            # question than the one that settles. Loud on purpose.
            log.warning(
                "[arb-audit] %s %s — strike_match=%s resolution_match=%s "
                "time_match=%s source_match=%s — %s",
                market.market_id, report.classification, report.strike_match,
                report.resolution_match, report.time_match, report.source_match,
                report.reason)

        task = asyncio.create_task(_run())
        self._arb_tasks.add(task)
        task.add_done_callback(self._arb_tasks.discard)

    async def _discard_standby(self) -> None:
        task = self._standby_task
        self._standby_task = None
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        self.preparer.reset()
        self._handoff_preparation = None

    async def _start_standby(self, market) -> None:
        """Launch one isolated next-market worker for the active market."""
        if self._standby_task is not None:
            old = self._standby_task
            if not old.done():
                old.cancel()
            await asyncio.gather(old, return_exceptions=True)
        self.preparer.reset()
        self._standby_task = asyncio.create_task(
            self.preparer.run(
                market,
                lambda: self._running and self._active_market is market),
            name=f"qpx-next-market-{market.cycle}",
        )

    @staticmethod
    def _standby_book_ages(
            preparation: StandbyPreparation) -> tuple[float | None, float | None]:
        now = time.monotonic()

        def age(book) -> float | None:
            if book is None:
                return None
            value = now - float(book.captured_monotonic)
            return value if math.isfinite(value) and value >= 0.0 else None

        return age(preparation.up_book), age(preparation.down_book)

    def _record_preparation_event(
            self, *, current_market_id: str,
            preparation: StandbyPreparation | None,
            status: str, reason: str) -> None:
        up_age, down_age = (
            self._standby_book_ages(preparation)
            if preparation is not None else (None, None))
        self.db.record_market_preparation(
            current_market_id=current_market_id,
            next_market_id=(
                preparation.market.market_id if preparation is not None else None),
            status=status,
            reason=str(reason or "")[:500],
            ready_et=(preparation.ready_et if preparation is not None else None),
            activated_et=(
                now_et().isoformat() if status == "ACTIVATED" else None),
            refresh_count=(
                int(preparation.refresh_count) if preparation is not None else 0),
            up_book_age_seconds=up_age,
            down_book_age_seconds=down_age,
        )

    async def _finish_standby(
            self, current) -> tuple[str, StandbyPreparation] | None:
        """Freeze and audit the current market's standby result at expiry."""
        task = self._standby_task
        self._standby_task = None
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

        preparation = self.preparer.latest
        if preparation is None:
            reason = self.preparer.last_error or (
                "next-market identity was not prepared before expiry")
            try:
                self._record_preparation_event(
                    current_market_id=current.market_id, preparation=None,
                    status="NOT_READY", reason=reason)
            except Exception as exc:  # audit failure must not stall settlement
                log.error("[pipeline] preparation audit write failed: %r", exc)
            log.warning("[pipeline] no ready standby after %s: %s",
                        current.market_id, reason)
            return None

        ready, reason = preparation.readiness(
            self.cfg.cycle.next_market_book_max_age_seconds,
            require_metadata=self.cfg.mode == BotMode.LIVE_TRADING)
        tolerance = PREPARED_MARKET_TIME_TOLERANCE_SECONDS
        if ready and abs(
                (preparation.market.start_et - current.expiration_et)
                .total_seconds()) > tolerance:
            ready = False
            reason = "standby market is not the contiguous next window"
        if ready and preparation.market.market_id == current.market_id:
            ready = False
            reason = "standby identity repeats the active market"
        status = "READY" if ready else "NOT_READY"
        try:
            self._record_preparation_event(
                current_market_id=current.market_id,
                preparation=preparation, status=status, reason=reason)
        except Exception as exc:
            log.error("[pipeline] preparation audit write failed: %r", exc)
            return None  # fail closed: a ready transition must be auditable
        if not ready:
            log.warning("[pipeline] standby rejected after %s: %s",
                        current.market_id, reason)
            return None
        log.info("[pipeline] standby frozen for handoff %s -> %s",
                 current.market_id, preparation.market.market_id)
        return current.market_id, preparation

    async def _acquire_market(self):
        """Prefer an audited standby identity, otherwise fall back fail-closed."""
        handoff = self._handoff_preparation
        self._handoff_preparation = None
        if handoff is not None:
            current_market_id, preparation = handoff
            market = await self.discovery.activate_prepared(preparation.market)
            if market is not None:
                reason = "prepared identity revalidated and activated"
                try:
                    self._record_preparation_event(
                        current_market_id=current_market_id,
                        preparation=preparation, status="ACTIVATED",
                        reason=reason)
                except Exception as exc:
                    reason = f"activation audit write failed: {exc!r}"
                    log.error("[pipeline] %s", reason)
                    # Keep the revalidated market active for data collection, but
                    # fail closed for every order path.
                    return market, False, reason
                return market, True, reason
            reason = "prepared identity failed activation revalidation"
            try:
                self._record_preparation_event(
                    current_market_id=current_market_id,
                    preparation=preparation, status="REJECTED", reason=reason)
            except Exception as exc:
                log.error("[pipeline] rejection audit write failed: %r", exc)
            log.warning("[pipeline] %s; using cold discovery", reason)

        market = await self.discovery.discover()
        return market, False, "cold discovery without a prepared handoff"

    def _entry_readiness(self, pred=None) -> tuple[bool, str]:
        ready, reason = active_pipeline_readiness(
            prepared_handoff=self._active_market_prepared,
            require_prepared=self.cfg.cycle.require_prepared_market,
            started_monotonic=self._started_monotonic,
            startup_warmup_seconds=self.cfg.cycle.startup_warmup_seconds,
        )
        if not ready:
            return False, reason
        if pred is None or not self.cfg.cycle.require_synchronized_sample:
            return True, reason
        quality = getattr(pred, "sample_quality", None)
        features = getattr(pred, "model_features", None)
        books = getattr(pred, "decision_books", None)
        if not sample_quality_valid(
                quality, features=features, books=books,
                required_limits=quality_limits_from_config(self.cfg)):
            details = (
                quality.get("reasons") if isinstance(quality, dict) else None)
            suffix = ", ".join(str(item) for item in details[:3]) \
                if isinstance(details, list) and details else "quality contract failed"
            return False, f"active decision sample is not synchronized: {suffix}"
        return True, "prepared handoff and synchronized active sample are ready"

    async def _run_cycle(self) -> None:
        # ---- DISCOVERY ----
        market, pipeline_ready, pipeline_reason = await self._acquire_market()
        if market is None:
            self._active_market = None
            self._active_market_prepared = False
            self._active_market_preparation_reason = pipeline_reason
            self.data_dept.clear_pm_tokens()
            self._discover_failures += 1
            await asyncio.sleep(self._discovery_retry_delay())
            return
        self._discover_failures = 0
        self.state.set_market(market)
        self._active_market = market          # hand the live market to the book sampler
        self._active_market_prepared = pipeline_ready
        self._active_market_preparation_reason = pipeline_reason
        self.state.clear_position()           # current-market view only
        self.execution.schedule_market_prewarm(market)
        if market.up_token_id and market.down_token_id:
            self.data_dept.set_pm_tokens(market.up_token_id, market.down_token_id)
        else:
            # Both discovery paths already refuse a market without tokens, so
            # reaching here means something upstream changed. Falling through
            # quietly leaves the book feed parked forever with no book, no
            # price, and no logged cause — fail loudly and drop any stale
            # subscription rather than streaming the previous market.
            self.data_dept.clear_pm_tokens()
            log.error(
                "[scheduler] %s activated without CLOB token ids "
                "(up=%r down=%r) — Polymarket book feed cannot subscribe, so "
                "no entry is possible for this market",
                market.market_id, market.up_token_id, market.down_token_id)
        self.db.record_market(
            market.market_id, event_id=market.event_id, cycle=market.cycle,
            price_to_beat=market.price_to_beat, up_token_id=market.up_token_id,
            down_token_id=market.down_token_id, expiry_et=market.expiration_et.isoformat(),
            fees_enabled=int(market.fees_enabled), taker_fee_rate=market.taker_fee_rate,
            phase=MarketPhase.DISCOVERED.value,
        )
        await self._start_standby(market)
        # On restart, resolve any pre-submit journal left UNKNOWN/PENDING before
        # this market can reach another order decision.
        await self.execution.reconcile_market_orders(market)
        await self.bus.publish(EventType.MARKET_DISCOVERED, market_id=market.market_id)
        self._spawn_arb_audit(market)
        await self._prune_snapshots()
        log.info("[scheduler] cycle %d DISCOVERED %s (beat %.2f, exp %s)",
                 market.cycle, market.market_id, market.price_to_beat,
                 market.expiration_et.strftime("%H:%M:%S"))
        entry_ready, entry_reason = self._entry_readiness()
        if not entry_ready:
            log.warning("[pipeline] %s is observation-only: %s",
                        market.market_id, entry_reason)

        # ---- WAIT INTO TRADE WINDOW ----
        # Show a LIVE preview prediction each second meanwhile, so the dashboard
        # isn't stuck on "awaiting first signal" during the pre-trade window.
        # Display-only: not recorded, not published, not traded — the real
        # decision is taken below once the trade window opens.
        while (self._running
               and market.seconds_remaining() > self.cfg.cycle.trade_window_open):
            if self.dashboard:
                try:
                    self.dashboard.set_prediction(self.quant.predict(market))
                except Exception:  # noqa: BLE001 — preview must never break the loop
                    pass
            await asyncio.sleep(1.0)

        # ---- ANALYZE + (maybe) TRADE ----
        # Watch the market EVERY SECOND across the trade window: re-predict and
        # recompute confidence on every tick, refreshing the dashboard — but HOLD
        # FIRE until the planned entry time. Only once we're at/inside the planned
        # moment do we COMMIT, and only if the signal is still strong (confidence
        # >= min_confidence AND edge >= the time-decaying required edge). Edge on
        # these markets concentrates near expiry — where the Brownian bridge is
        # sharpest — so waiting for the planned moment commits on a surer gap than
        # firing the instant a thin early edge appears. Between planned_entry and
        # trade_window_close we commit on the FIRST strong read (fallback); if none
        # ever clears we ride to trade_window_close and the post-loop guard / risk
        # layer decides any floor entry. Set QPX_PLANNED_ENTRY >= trade_window_open
        # to disable the hold (commit on the first cleared edge anywhere).
        duplicate = self.db.market_already_traded(market.market_id)
        pred = None
        forced_entry = False
        forced_deadline_triggered = False
        forced_deadline_missed = False
        forced_deadline_reason = ""
        force_after = self.cfg.cycle.force_entry_after_secs
        forced_timing_eligible = bool(
            force_after > 0
            and (self.risk.trade_every_market
                 or self.cfg.cycle.early_entry_all_modes))
        forced_pre_deadline_ready = False
        if self.state.can_enter() and not duplicate:
            qcfg = self.cfg.quant
            planned = self.cfg.cycle.planned_entry_secs
            while (self._running
                   and market.seconds_remaining() > self.cfg.cycle.trade_window_close):
                pred = self.quant.predict(market)
                try:
                    self._record_prediction_sample(pred)
                except Exception:  # noqa: BLE001 — sampling must never break trading
                    log.debug("[scheduler] prediction sample skipped")
                if self.dashboard:
                    self.dashboard.set_prediction(pred)
                secs = market.seconds_remaining()
                sample_ready, sample_reason = self._entry_readiness(pred)
                feed_reason = (
                    self.execution.connected_feed_readiness(pred.trade_side)
                    if sample_ready else None)
                all_gates_ready = sample_ready and feed_reason is None
                deadline_state = forced_entry_deadline_state(
                    self.cfg, secs, eligible=forced_timing_eligible,
                    pre_deadline_ready=forced_pre_deadline_ready,
                    ready_now=all_gates_ready)
                if deadline_state == "MISSED":
                    forced_deadline_missed = True
                    forced_deadline_reason = (
                        feed_reason or sample_reason
                        or "strict readiness was not established before deadline")
                    log.warning(
                        "[scheduler] FORCED ENTRY DEADLINE MISSED for %s @ %ds "
                        "after open (%s) — market is observation-only; no late "
                        "entry allowed",
                        market.market_id, force_after, forced_deadline_reason)
                    break
                if deadline_state == "DUE":
                    forced_deadline_triggered = True
                    log.info(
                        "[scheduler] STRICT FORCED ENTRY DEADLINE for %s @ %ds "
                        "after open — all gates passed before deadline and pass "
                        "again now; deciding immediately",
                        market.market_id, force_after)
                    break
                if secs > self.cfg.cycle.market_seconds - force_after:
                    forced_pre_deadline_ready = (
                        forced_pre_deadline_ready or all_gates_ready)
                if not all_gates_ready:
                    readiness_reason = feed_reason or sample_reason
                    log.debug("[pipeline] entry held for %s: %s",
                              market.market_id, readiness_reason)
                    sleep_for = self.cfg.cycle.trade_poll_interval
                    if forced_timing_eligible:
                        until_deadline = (
                            secs - (self.cfg.cycle.market_seconds - force_after))
                        if until_deadline > 0:
                            sleep_for = min(sleep_for, until_deadline)
                    await asyncio.sleep(max(0.01, sleep_for))
                    continue
                if deadline_state == "WAIT":
                    # A configured forced deadline owns the entry timing. Even a
                    # strong normal signal must wait, so no alternate policy can
                    # enter before the exact forced instant.
                    sleep_for = self.cfg.cycle.trade_poll_interval
                    until_deadline = (
                        secs - (self.cfg.cycle.market_seconds - force_after))
                    if until_deadline > 0:
                        sleep_for = min(sleep_for, until_deadline)
                    await asyncio.sleep(max(0.01, sleep_for))
                    continue
                # Time-decaying gap: demand a BIGGER edge early (wide bridge, thin
                # unreliable gap) and relax toward min_edge as expiry nears (gap is
                # bigger and surer). So a tiny early gap no longer triggers an entry.
                req_edge = self._required_edge(secs)
                # Early-entry displacement gate: BTC must have already pulled far
                # enough off the strike (as a fraction of price) that the move is
                # unlikely to fully reverse in the time left. This is the clean
                # early signal — the model's own conf/EV are underconfident early.
                decision_edge = self._trade_edge(pred)
                strong, _ = strong_entry_signal(pred, self.cfg, secs)
                # Hold fire until the planned entry time: keep watching every
                # second, but only COMMIT once we're at/inside the planned moment
                # AND the signal is still strong.
                if entry_time_ready(self.cfg, secs) and strong:
                    log.info("[scheduler] planned-entry commit for %s @ %.0fs left "
                             "(planned %ds; conf %.2f >= %.2f, edge %.3f >= required "
                             "%.3f) — entering", market.market_id, secs, planned,
                             pred.confidence, qcfg.min_confidence,
                             decision_edge, req_edge)
                    break  # at the planned moment with a strong signal — enter now
                if strong and secs > planned:
                    log.debug("[scheduler] %s strong @ %.0fs left but HOLDING for "
                              "planned entry %ds (edge %.3f, conf %.2f)",
                              market.market_id, secs, planned, decision_edge,
                              pred.confidence)
                # Early decision: commit a fixed number of seconds AFTER OPEN —
                # buy the model's side while the share is still cheap; scale-in
                # handles later adds. Enabled in forced DRY_RUN research mode, or
                # in any mode via cycle.early_entry_all_modes. This deliberately
                # skips the time-decaying edge gate, so it commits on the widest
                # bridge of the cycle — the least certain read. Risk sizing and
                # the TradeGuard still run in full below.
                sleep_for = self.cfg.cycle.trade_poll_interval
                if forced_timing_eligible:
                    until_deadline = (
                        secs - (self.cfg.cycle.market_seconds - force_after))
                    if until_deadline > 0:
                        sleep_for = min(sleep_for, until_deadline)
                await asyncio.sleep(max(0.01, sleep_for))

        # A market discovered after the normal polling window still gets one
        # prediction in forced DRY_RUN mode. Duplicate/state guards remain intact.
        if (pred is None and self.risk.trade_every_market
                and self.state.can_enter() and not duplicate
                and not market.is_expired() and not forced_deadline_missed):
            if (forced_timing_eligible
                    and market.seconds_remaining()
                    <= self.cfg.cycle.market_seconds - force_after):
                forced_deadline_missed = True
                forced_deadline_reason = (
                    "market was not analyzed before the forced-entry deadline")
                log.warning(
                    "[scheduler] FORCED ENTRY DEADLINE MISSED for %s @ %ds "
                    "after open (%s) — market is observation-only; no late "
                    "entry allowed",
                    market.market_id, force_after, forced_deadline_reason)
            else:
                pred = self.quant.predict(market)
                try:
                    self._record_prediction_sample(pred)
                except Exception:  # noqa: BLE001 — sampling must never break trading
                    log.debug("[scheduler] forced dry-run sample skipped")

        entry_ready, entry_reason = self._entry_readiness(pred)
        if forced_deadline_missed:
            log.info("[scheduler] no entry for %s (forced deadline: %s)",
                     market.market_id, forced_deadline_reason)
        elif not entry_ready:
            log.info("[scheduler] no entry for %s (preparation: %s)",
                     market.market_id, entry_reason)
        elif not (self.state.can_enter() and not duplicate) or pred is None:
            reason = "duplicate" if duplicate else "window closed / guard"
            log.info("[scheduler] no entry for %s (%s)", market.market_id, reason)
        else:
            self._record_prediction(pred)
            self.db.update_market(
                market.market_id, phase=MarketPhase.ANALYZED.value,
                prediction=pred.prediction, p_up=pred.p_up, p_raw=pred.p_raw,
                confidence=pred.confidence, edge=self._trade_edge(pred))
            if self.dashboard:
                self.dashboard.set_prediction(pred)
            await self.bus.publish(EventType.SIGNAL_GENERATED, market_id=market.market_id,
                                   side=pred.prediction, confidence=pred.confidence,
                                   ev=self._trade_edge(pred))
            log.info("\n%s", self.quant.format_decision(pred))

            # First try the production-equivalent path. In forced DRY_RUN mode an
            # abstention becomes one small labelled simulation after its reason is
            # recorded; PAPER_TRADING and LIVE_TRADING remain fail-closed.
            pos = None
            decision = None
            rejected_reason = ""
            conf_floor = self.cfg.quant.min_confidence_floor
            disp_frac = (abs(pred.distance) / pred.current_btc
                         if pred.current_btc else 0.0)
            min_disp = self.cfg.quant.min_displacement_frac
            if pred.confidence < conf_floor:
                rejected_reason = (
                    f"confidence {pred.confidence:.2f} < floor {conf_floor:.2f}")
                log.info("[scheduler] NORMAL ENTRY REJECTED for %s (%s)",
                         market.market_id, rejected_reason)
            elif disp_frac < min_disp:
                rejected_reason = (
                    f"displacement {disp_frac:.3%} < gate {min_disp:.3%}")
                log.info("[scheduler] NORMAL ENTRY REJECTED for %s (%s)",
                         market.market_id, rejected_reason)
            else:
                decision = self.risk.evaluate(pred)
                # Scale-in: take a SMALLER first bite when entering EARLY, reserving
                # headroom to add as the gap grows. Full bite when scale-in is off
                # or we're already near expiry (no time left to add).
                q = self.cfg.quant
                early = market.seconds_remaining() > self.cfg.cycle.trade_window_close
                if decision.approved and q.scalein_enabled and early:
                    decision.size_usd = max(self.cfg.risk.min_position_usd,
                                            round(decision.size_usd * q.scalein_initial_fraction, 2))
                guarded = self.guard.evaluate(pred, decision, order_kind="entry")
                if not guarded.allowed:
                    rejected_reason = f"{guarded.stage}: {guarded.reason}"
                    await self.bus.publish(
                        EventType.RISK_DECISION_MADE, approved=False, size=0.0,
                        reason=rejected_reason)
                    log.info("[scheduler] NORMAL ENTRY REJECTED for %s (%s)",
                             market.market_id, rejected_reason)
                else:
                    decision = guarded.decision or decision
                    await self.bus.publish(
                        EventType.RISK_DECISION_MADE, approved=decision.approved,
                        size=decision.size_usd, reason=decision.reason)
                    pos = await self.execution.execute(pred, decision)
                    if pos is None:
                        rejected_reason = "normal execution returned no fill"

            if pos is None:
                forced = self.risk.force_dry_run_decision(pred, rejected_reason)
                if forced is not None:
                    forced_entry = True
                    decision = forced
                    await self.bus.publish(
                        EventType.RISK_DECISION_MADE, approved=True,
                        size=forced.size_usd, reason=forced.reason)
                    log.warning(
                        "[scheduler] FORCED DRY-RUN ENTRY %s %s $%.2f @ %.3f; %s",
                        market.market_id, forced.side, forced.size_usd,
                        forced.price, rejected_reason or "normal path unavailable")
                    pos = await self.execution.execute(pred, forced)

            if pos:
                self.db.update_market(
                    market.market_id, phase=MarketPhase.TRADED.value, side=pos.side,
                    entry_price=pos.entry_price, size_usd=pos.size_usd,
                    shares=pos.shares, fees_usd=pos.fees_usd,
                    trade_db_id=pos.trade_db_id)
                label = "FORCED DRY-RUN" if forced_entry else "TRADE"
                log.info("[scheduler] %s EXECUTED %s %s $%.2f @ %.3f — "
                         "AWAITING SETTLEMENT", label, pos.side, market.market_id,
                         pos.size_usd, pos.entry_price)
                # A hard-deadline entry is the only order for this market. Keep
                # forecasting after it, but never scale or snipe the position.
                await self._scale_in(
                    market, pred, pos,
                    allow_adds=not forced_deadline_triggered)
            else:
                why = rejected_reason or (
                    decision.reason if decision is not None else "no valid decision")
                log.info("[scheduler] NO TRADE for %s (%s)", market.market_id, why)

        # ---- NEAR-EXPIRY SNIPE ----
        # Build into / open a near-sure cheap winner in the final seconds (the
        # bridge-vs-price latency edge). Runs for the current market regardless of
        # whether the normal entry fired (it can establish a position if none).
        pipeline_ready_now, _ = self._entry_readiness()
        if (not duplicate and not forced_entry
                and not forced_deadline_triggered
                and not forced_deadline_missed
                and pipeline_ready_now):
            cur_pos = self.state.position
            if cur_pos is not None and cur_pos.market_id != market.market_id:
                cur_pos = None
            await self._snipe(market, cur_pos)

        # ---- LOCK WINDOW ----
        wait_lock = market.seconds_remaining() - self.cfg.cycle.lock_window
        if wait_lock > 0:
            await asyncio.sleep(wait_lock)
            if not market.is_expired():
                log.info("[scheduler] LOCK window — entries closed for %s", market.market_id)

        # ---- EXPIRY (capture price, hand off to settlement checker) ----
        while not market.is_expired():
            await asyncio.sleep(0.25)
        final_at_expiry = self.data.current_price()
        self.db.update_market(
            market.market_id, phase=MarketPhase.AWAITING_SETTLEMENT.value,
            final_price=final_at_expiry,
            final_price_source="LOCAL_EXPIRY_FALLBACK")
        log.info("[scheduler] %s EXPIRED -> AWAITING_SETTLEMENT (price %.2f) — "
                 "rotating immediately (pending=%d)",
                 market.market_id, final_at_expiry or 0.0,
                 self.db.pending_settlement_count())
        self._active_market = None
        self.data_dept.clear_pm_tokens()
        self._handoff_preparation = await self._finish_standby(market)
        # NOTE: no settlement wait here. Loop continues to the next market now.

    def _discovery_retry_delay(self) -> float:
        c = self.cfg.cycle
        base = max(0.25, float(c.discovery_retry_base_delay))
        cap = max(base, float(c.discovery_retry_max_delay))
        delay = min(cap, base * (2 ** min(self._discover_failures - 1, 4)))
        return delay + random.uniform(0.0, min(delay * 0.20, 1.0))

    def _required_edge(self, secs_remaining: float) -> float:
        """Edge required to ENTER, decaying with time-to-expiry. Strict early
        (edge_open, where the bridge is widest and a gap is thin/unreliable),
        relaxing linearly to min_edge near expiry (where the gap is bigger and
        surer). frac = 1.0 at trade_window_open, 0.0 at trade_window_close."""
        return required_entry_edge(self.cfg, secs_remaining)

    @staticmethod
    def _trade_edge(pred) -> float:
        """Edge used for an order decision (LCB for an active v2 model)."""
        if (getattr(pred, "using_validated_model", False)
                and getattr(pred, "conservative_edge", None) is not None):
            return float(pred.conservative_edge)
        return float(pred.expected_value)

    def _should_add(self, pred, entry_side: str, last_fill_edge: float,
                    adds_done: int) -> bool:
        """Add to the position only when the gap is genuinely STRENGTHENING: same
        side as the entry, under the max-adds cap, and the edge has grown by at
        least scalein_edge_step over the last fill's edge (not just wiggled)."""
        q = self.cfg.quant
        if not q.scalein_enabled or adds_done >= q.scalein_max_adds:
            return False
        if pred.trade_side != entry_side:
            return False
        return self._trade_edge(pred) >= last_fill_edge + q.scalein_edge_step

    async def _scale_in(
            self, market, entry_pred, pos, *, allow_adds: bool = True) -> None:
        """Continue analysis after entry and optionally scale the position.

        Forced-deadline trades pass ``allow_adds=False``: the one t+20 entry is
        final for that market, but forecasts and standby preparation continue.
        """
        q = self.cfg.quant
        bankroll = (self.portfolio.current_bankroll() if self.portfolio
                    else self.cfg.risk.starting_bankroll)
        max_total = self.cfg.risk.max_position_fraction * bankroll
        last_edge = self._trade_edge(entry_pred)
        adds = 0
        last_outlook_log = 0.0
        last_standby_id = ""
        while (self._running
               and market.seconds_remaining() > self.cfg.cycle.lock_window):
            await asyncio.sleep(self.cfg.cycle.trade_poll_interval)
            if market.is_expired():
                break
            pred = self.quant.predict(market)
            try:
                self._record_prediction_sample(pred)
            except Exception:  # noqa: BLE001 — sampling must never break trading
                log.debug("[scheduler] scale-in sample skipped")
            if self.dashboard:
                self.dashboard.set_prediction(pred)
            ready, reason = self._entry_readiness(pred)
            feed_reason = (
                self.execution.connected_feed_readiness(pred.trade_side)
                if ready else None)
            outlook_ready = ready and feed_reason is None
            outlook_reason = feed_reason or reason
            preparation = self.preparer.latest
            standby_id = ""
            standby_p_up = None
            if preparation is not None:
                standby_id = preparation.market.market_id
                book = preparation.up_book
                if (book is not None and book.best_bid is not None
                        and book.best_ask is not None):
                    standby_p_up = (book.best_bid + book.best_ask) / 2.0
            try:
                outlook = self.quant.forecast_next_market(
                    pred, standby_market_id=standby_id,
                    standby_market_p_up=standby_p_up,
                    trusted=outlook_ready,
                    readiness_reason=outlook_reason)
            except Exception as exc:  # advisory analysis must never stop a cycle
                log.debug("[outlook] projection skipped: %r", exc)
                outlook = None
            if outlook is not None:
                if self.dashboard:
                    self.dashboard.set_next_market_outlook(outlook)
                now = time.monotonic()
                if (last_outlook_log == 0.0
                        or now - last_outlook_log >= 15.0
                        or standby_id != last_standby_id):
                    confidence = max(outlook.next_p_up, outlook.next_p_down)
                    log.info(
                        "[outlook] current %s ends %s | BTC %.2f -> close est "
                        "%.2f | next PTB est %.2f | next %s %.1f%% -> close "
                        "est %.2f, ends %s | standby=%s | %s",
                        market.market_id,
                        outlook.current_market_ends_et.strftime("%H:%M:%S ET"),
                        outlook.current_btc,
                        outlook.estimated_current_close,
                        outlook.estimated_next_ptb,
                        outlook.next_prediction,
                        confidence * 100.0,
                        outlook.estimated_next_close,
                        outlook.next_market_ends_et.strftime("%H:%M:%S ET"),
                        standby_id or "pending",
                        "trusted" if outlook.trusted else
                        f"preliminary: {outlook.readiness_reason}")
                    last_outlook_log = now
                    last_standby_id = standby_id
            if not ready:
                log.debug("[pipeline] post-entry analysis untrusted for %s: %s",
                          market.market_id, reason)
                continue
            if (not allow_adds or not q.scalein_enabled
                    or adds >= q.scalein_max_adds
                    or market.seconds_remaining()
                    <= self.cfg.cycle.trade_window_close):
                continue
            if not self._should_add(pred, pos.side, last_edge, adds):
                continue

            remaining = max_total - pos.size_usd - pos.fees_usd
            if remaining < self.cfg.risk.min_position_usd:
                log.info("[scheduler] scale-in capped for %s (at max position $%.2f)",
                         market.market_id, pos.size_usd)
                break
            decision = self.risk.evaluate(pred)
            if not decision.approved:
                continue
            remaining_notional = notional_for_total_cost(
                remaining, decision.price, decision.fee_rate)
            decision.size_usd = math.floor(
                min(decision.size_usd, remaining_notional) * 100.0) / 100.0
            if decision.size_usd < self.cfg.risk.min_position_usd:
                continue
            guarded = self.guard.evaluate(pred, decision, order_kind="add")
            if not guarded.allowed:
                log.info("[scheduler] SCALE-IN blocked by guard %s: %s",
                         guarded.stage, guarded.reason)
                if guarded.stop_cycle:
                    break
                continue
            decision = guarded.decision or decision
            new_pos = await self.execution.add_to_position(pred, decision)
            if new_pos:
                pos = new_pos
                adds += 1
                last_edge = self._trade_edge(pred)
                log.info("[scheduler] SCALE-IN add #%d %s %s -> total $%.2f @ avg %.3f "
                         "(edge %.3f, %.0fs left)", adds, pos.side, market.market_id,
                         pos.size_usd, pos.entry_price, self._trade_edge(pred),
                         market.seconds_remaining())

    async def _snipe(self, market, pos):
        """Near-expiry SNIPE: in the final seconds, if the BRIDGE says the outcome
        is near-certain (>= snipe_min_prob) but the winning share is still cheap
        (price lags by >= snipe_min_edge), buy that near-sure winner.

        Judged on the bridge probability — NOT the market-anchored P, which would
        just trust the lagging price and hide the very lag we exploit. Sized by
        Kelly on the bridge edge, capped at the remaining aggregate budget
        (max_position_fraction). It may add to the predicted side, but it never
        overrides the current model prediction. Returns the (possibly updated)
        position. Fires at most once -- one decisive late shot."""
        q = self.cfg.quant
        if not q.snipe_enabled:
            return pos
        bankroll = (self.portfolio.current_bankroll() if self.portfolio
                    else self.cfg.risk.starting_bankroll)
        max_total = self.cfg.risk.max_position_fraction * bankroll
        poll = self.cfg.cycle.trade_poll_interval
        while self._running and market.seconds_remaining() > q.snipe_close:
            if market.seconds_remaining() > q.snipe_window:
                await asyncio.sleep(poll)
                continue  # not in the snipe window yet
            if market.is_expired():
                break
            pred = self.quant.predict(market)
            try:
                self._record_prediction_sample(pred)
            except Exception:  # noqa: BLE001 — sampling must never break trading
                log.debug("[scheduler] snipe sample skipped")
            if self.dashboard:
                self.dashboard.set_prediction(pred)
            ready, reason = self._entry_readiness(pred)
            if not ready:
                log.debug("[pipeline] snipe held for %s: %s",
                          market.market_id, reason)
                await asyncio.sleep(poll)
                continue

            bp = pred.bridge_p
            win_side = "UP" if bp >= 0.5 else "DOWN"
            win_prob = bp if win_side == "UP" else (1.0 - bp)
            if win_side != pred.trade_side:
                log.info("[scheduler] SNIPE skip %s: bridge side %s disagrees with "
                         "model prediction %s", market.market_id, win_side,
                         pred.trade_side)
                break
            book = (self.data.pm_up_book if win_side == "UP"
                    else self.data.pm_down_book)
            win_price = book.best_ask
            if win_price is None:
                await asyncio.sleep(poll)
                continue
            if not self.data.pm_book_is_fresh(
                    win_side, self.cfg.feeds.stale_feed_seconds):
                await asyncio.sleep(poll)
                continue
            fee_rate = (float(market.taker_fee_rate)
                        if market.fees_enabled else 0.0)
            win_edge = execution_net_edge(win_prob, win_price, fee_rate)
            if not (win_prob >= q.snipe_min_prob and win_edge >= q.snipe_min_edge):
                await asyncio.sleep(poll)
                continue
            # qualifying snipe — but never FLIP an existing opposite-side bet
            if pos is not None and pos.side != win_side:
                log.info("[scheduler] SNIPE skip %s: hold %s, near-sure side is %s",
                         market.market_id, pos.side, win_side)
                break
            remaining = max_total - (
                pos.size_usd + pos.fees_usd if pos is not None else 0.0)
            if remaining < self.cfg.risk.min_position_usd:
                break  # already at the position cap
            decision = self.risk.evaluate(pred)   # reuse the safety gates
            if not decision.approved:
                log.info("[scheduler] SNIPE blocked by risk: %s", decision.reason)
                break
            # Size by Kelly on the BRIDGE edge (aggressive on a cheap near-sure
            # win), capped at the remaining aggregate budget.
            kelly = self.risk._kelly(win_prob, win_price, fee_rate)
            capital_budget = min(
                bankroll * min(kelly, self.cfg.risk.max_position_fraction),
                remaining)
            size = math.floor(notional_for_total_cost(
                capital_budget, win_price, fee_rate) * 100.0) / 100.0
            if size < self.cfg.risk.min_position_usd:
                break
            decision.side = win_side
            decision.price = win_price
            decision.size_usd = size
            decision.p_win = win_prob
            decision.fee_rate = fee_rate
            decision.net_edge = win_edge
            decision.max_price = None
            guarded = self.guard.evaluate(pred, decision, order_kind="snipe")
            if not guarded.allowed:
                log.info("[scheduler] SNIPE blocked by guard %s: %s",
                         guarded.stage, guarded.reason)
                break
            decision = guarded.decision or decision
            log.info("[scheduler] SNIPE %s %s @ %.0fs left — bridge P=%.0f%% price=%.3f "
                     "edge=%.3f size=$%.2f", win_side, market.market_id,
                     market.seconds_remaining(), win_prob * 100, win_price, win_edge,
                     decision.size_usd)
            if pos is None:
                if isinstance(self.execution, ExecutionDepartment):
                    new_pos = await self.execution.execute(
                        pred, decision, order_kind="snipe")
                else:  # small injected test/dry harness compatibility
                    new_pos = await self.execution.execute(pred, decision)
                if new_pos:
                    self.db.update_market(
                        market.market_id, phase=MarketPhase.TRADED.value, side=new_pos.side,
                        entry_price=new_pos.entry_price, size_usd=new_pos.size_usd,
                        shares=new_pos.shares, fees_usd=new_pos.fees_usd,
                        trade_db_id=new_pos.trade_db_id)
            else:
                if isinstance(self.execution, ExecutionDepartment):
                    new_pos = await self.execution.add_to_position(
                        pred, decision, order_kind="snipe")
                else:
                    new_pos = await self.execution.add_to_position(pred, decision)
            if new_pos:
                pos = new_pos
            break  # one decisive snipe
        return pos

    def _snapshot_delay(self, coarse: float, fine: float, window: float) -> float:
        """Sleep until the next snapshot: fine cadence inside the final window."""
        if fine <= 0.0 or window <= 0.0:
            return coarse
        market = self._active_market
        if market is None:
            return coarse
        try:
            secs = market.seconds_remaining()
        except Exception:  # noqa: BLE001 — cadence must never break the loop
            return coarse
        return fine if 0.0 <= secs <= window else coarse

    async def _book_sampler(self) -> None:
        """Persist live Polymarket order-book snapshots for the active market.

        Real L2 depth is NOT available from any public historical API, so it must
        be recorded as it happens. Each tick stores top-of-book + resting USDC
        depth for both sides, tagged with seconds-remaining — the axis the
        backtest's slippage/fill model and liquidity grouping read back.

        Cadence is adaptive: the coarse interval away from expiry, and the fine
        interval inside the final window, where edge concentrates and the v4
        microstructure features use 5s lookbacks. Each tick also persists the
        top-N ladder, without which per-level imbalance, book slope and wall
        detection cannot be reconstructed offline at all."""
        import json as _json
        import time as _time
        interval = self.cfg.cycle.book_snapshot_interval
        if interval <= 0:
            return
        fine = max(0.0, float(self.cfg.cycle.book_snapshot_fine_interval))
        fine_window = max(0.0, float(self.cfg.cycle.book_snapshot_fine_window))
        levels = max(1, int(self.cfg.cycle.book_snapshot_levels))
        while self._running:
            await asyncio.sleep(self._snapshot_delay(interval, fine, fine_window))
            # Persist a low-frequency primary-price series for the offline
            # research harness. This table previously had a writer API but no
            # runtime writer, causing research to silently manufacture data.
            price = self.data.current_price()
            if price is not None:
                from data_department import is_simulate
                source = "synthetic" if is_simulate() else "primary"
                try:
                    await asyncio.to_thread(
                        self.db.record_market_data, source, "price", float(price))
                except Exception as exc:  # noqa: BLE001
                    log.debug("[sampler] historical price write skipped: %r", exc)
            m = self._active_market
            if m is None:
                continue
            try:
                secs = m.seconds_remaining()
                if secs < 0:
                    continue   # expired — book is stale, don't record
                for side, book in (("UP", self.data.pm_up_book),
                                   ("DOWN", self.data.pm_down_book)):
                    if not book.bids and not book.asks:
                        continue
                    self.db.record_book_snapshot(
                        ts_epoch=_time.time(), market_id=m.market_id,
                        event_id=m.event_id, seconds_remaining=round(secs, 1),
                        side=side, best_bid=book.best_bid, best_ask=book.best_ask,
                        mid=book.mid, spread=book.spread,
                        bid_depth_usd=round(sum(p * s for p, s in book.bids[:levels]), 2),
                        ask_depth_usd=round(sum(p * s for p, s in book.asks[:levels]), 2),
                        bid_levels_json=_json.dumps(
                            [[round(p, 6), round(sz, 4)] for p, sz in book.bids[:levels]]),
                        ask_levels_json=_json.dumps(
                            [[round(p, 6), round(sz, 4)] for p, sz in book.asks[:levels]]),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — sampling must never break the loop
                log.debug("[book-sampler] snapshot skipped: %r", exc)

    def _feature_dict(self, pred) -> dict:
        # The FULL decision input so the fitted signal model and per-signal
        # attribution can reconstruct exactly what drove the probability:
        #  - the 8 canonical engine signals (keys match _SIGNAL_KEYS)
        #  - probability provenance: bridge_p, market_p_up, p_raw
        #  - context for bucketed analytics: sigma, distance, time, regime
        # Shared by the acted-on decision log and the per-tick sample log.
        f = pred.features
        return {
            **self.quant._signal_vector(f),
            "bridge_p": pred.bridge_p,
            "market_p_up": pred.market_p_up,
            "p_raw": pred.p_raw,
            "ensemble_score": pred.ensemble_score,
            "coherence": pred.coherence,
            "sigma": f.volatility,
            "distance": pred.distance,
            "seconds_remaining": f.seconds_remaining,
            "regime": f.regime,
            # Extended analytics — logged for research/backtest + future model
            # validation (NOT in the live _SIGNAL_KEYS design matrix yet).
            "macd_slope": f.macd_slope,
            "ema_alignment": f.ema_alignment,
            "vwap_distance": f.vwap_distance,
            "atr_pct": f.atr_pct,
            "delta_volume": f.delta_volume,
            "volume_recent": f.volume_recent,
            "whale_flow": f.whale_flow,
            "global_flow_breadth": f.global_flow_breadth,
            "global_flow_coverage": f.global_flow_coverage,
            "global_flow_venues": f.global_flow_venues,
            "global_flow_concentration": f.global_flow_concentration,
            "global_flow_dispersion_bps": f.global_flow_dispersion_bps,
            "global_perp_flow": f.global_perp_flow,
            "trend_60": f.trend_60,
            "trend_30": f.trend_30,
            "trend_10": f.trend_10,
            "accel_10": f.accel_10,
            "mom_5": f.mom_5,
            # Canonical point-in-time v4 vector. The offline builder refuses old
            # samples without this complete block instead of fabricating values.
            "model_features": pred.model_features,
            # Exact, synchronous decision provenance. Offline replay uses these
            # ladders instead of joining to a nearby asynchronous sampler row.
            "sample_quality": pred.sample_quality,
            "decision_books": pred.decision_books,
            "accuracy_gate": pred.accuracy_gate,
            "candidate_p_up": (pred.candidate_model.p_up
                               if pred.candidate_model is not None else None),
            "candidate_lower_up": (pred.candidate_model.lower_up
                                   if pred.candidate_model is not None else None),
            "candidate_upper_up": (pred.candidate_model.upper_up
                                   if pred.candidate_model is not None else None),
            "candidate_horizon": (pred.candidate_model.horizon
                                  if pred.candidate_model is not None else None),
        }

    def _record_prediction(self, pred) -> None:
        """The single ACTED-ON decision — one row per market in `predictions`."""
        self.db.record_prediction(
            ts_et=decision_timestamp_iso(pred.decision_books),
            market_id=pred.market.market_id, cycle=pred.market.cycle,
            price_to_beat=pred.market.price_to_beat, current_btc=pred.current_btc,
            distance=pred.distance, expected_resolution=pred.expected_resolution,
            p_up=pred.p_up, p_down=pred.p_down, confidence=pred.confidence,
            expected_value=pred.expected_value, prediction=pred.prediction,
            features_json=self._feature_dict(pred),
        )

    def _record_prediction_sample(self, pred) -> None:
        """One row PER POLL TICK in `prediction_samples` — the time-series of
        intermediate reads across the window, so edge_research can segment edge by
        seconds-remaining. Distinct from `predictions` (the acted decision)."""
        f = pred.features
        self.db.record_prediction_sample(
            ts_et=decision_timestamp_iso(pred.decision_books),
            market_id=pred.market.market_id, cycle=pred.market.cycle,
            seconds_remaining=f.seconds_remaining, p_up=pred.p_up, p_raw=pred.p_raw,
            confidence=pred.confidence, expected_value=pred.expected_value,
            prediction=pred.prediction, features_json=self._feature_dict(pred),
        )
        # Candidate evaluation is passive. It records what the validated pipeline
        # *would* have done and never calls the execution department.
        try:
            self.shadow.record(pred)
        except Exception as exc:  # passive research must not abort the market cycle
            log.error("[shadow] candidate record failed: %r", exc)


if __name__ == "__main__":
    async def _demo() -> None:
        from portfolio_department import get_portfolio
        from settlement_department import SettlementChecker
        dd = DataDepartment(); await dd.start(); await asyncio.sleep(2)
        port = get_portfolio()
        checker = SettlementChecker(dd.data, port); await checker.start()
        sched = Scheduler(dd, port); sched.max_cycles = 4
        await sched.run()
        # let settlement catch up (it lags trading on purpose)
        await asyncio.sleep(10)
        await checker.stop(); await dd.stop()
        print("portfolio:", get_portfolio().refresh())

    asyncio.run(_demo())
