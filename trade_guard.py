"""
trade_guard.py - Central pre-order protection for QUANTUM PRIME X.

The guard runs before new live entries, scale-in adds, and near-expiry snipes.
It blocks unsafe order attempts without touching settlement or dashboard paths.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

from config import BotMode, get_config
from data_department import MarketData, OrderBook
from execution_model_v2 import ExecutionModelV2, build_execution_features
from event_bus import Event, EventType, get_bus
from logger import get_logger
from risk_department import RiskDecision
from state_manager import get_state
from trading_costs import max_price_for_net_edge, net_edge

log = get_logger("trade")


@dataclass
class TradeGuardResult:
    allowed: bool
    stage: str
    reason: str
    decision: Optional[RiskDecision] = None
    stop_cycle: bool = False
    late: bool = False
    visible_depth_usd: Optional[float] = None


class TradeGuard:
    """Fail-closed order gate for the requested GAP -> TIME -> LIQ -> KILL flow."""

    def __init__(self, data: MarketData, subscribe: bool = True) -> None:
        self.cfg = get_config()
        self.r = self.cfg.risk
        self.data = data
        self.state = get_state()
        self.bus = get_bus()
        self.execution_model = ExecutionModelV2(self.cfg.learning.execution_artifact)
        self._kill_until = 0.0
        self._kill_reason = ""
        self._clob_errors = 0
        if subscribe:
            self.bus.subscribe(EventType.ERROR_DETECTED, self._on_error)

    @staticmethod
    def ptb_gap_frac(current_price: Optional[float], price_to_beat: Optional[float]) -> Optional[float]:
        if current_price is None or price_to_beat is None:
            return None
        try:
            current = float(current_price)
            beat = float(price_to_beat)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(current) or not math.isfinite(beat) or current <= 0 or beat <= 0:
            return None
        return abs(current - beat) / beat

    def time_tier(self, seconds_left: float) -> str:
        if seconds_left <= self.r.time_hard_close:
            return "hard_close"
        if seconds_left <= self.r.time_normal_close:
            return "normal_close"
        if seconds_left <= self.r.time_late_guard:
            return "late"
        return "open"

    def allows_settlement(self) -> bool:
        """Kill switch is order-only; settlement is intentionally never blocked."""
        return True

    def record_clob_error(self, reason: str = "CLOB/API errors") -> None:
        self._clob_errors += 1
        if self._clob_errors >= max(1, int(self.r.kill_clob_errors)):
            self.trip(reason)

    def record_db_error(self, reason: str = "DB error") -> None:
        self.trip(reason)

    def trip(self, reason: str) -> None:
        cooldown = max(0.0, float(self.r.kill_cooldown_sec))
        self._kill_until = max(self._kill_until, time.monotonic() + cooldown)
        self._kill_reason = reason

    async def _on_error(self, evt: Event) -> None:
        payload = evt.payload
        where = str(payload.get("where") or payload.get("feed") or "").lower()
        text = repr(payload).lower()
        no_fill = ("no orders found to match with fak order" in text
                   or "fok orders are fully filled or killed" in text
                   or "couldn't be fully filled" in text
                   or "could not be fully filled" in text)
        if where == "execution" and not no_fill:
            self.record_clob_error(str(payload.get("error") or "CLOB/API errors"))
        if (where in {"db", "database"} or "sqlite" in text
                or "database" in text or "db error" in text):
            self.record_db_error(str(payload.get("error") or "DB error"))

    def evaluate(self, pred: Any, decision: RiskDecision, order_kind: str = "entry",
                 *, shadow: bool = False) -> TradeGuardResult:
        if not decision.approved:
            return TradeGuardResult(False, "RISK", decision.reason, decision=decision)

        try:
            price = float(decision.price)
            size = float(decision.size_usd)
            p_win = float(decision.p_win)
            fee_rate = float(decision.fee_rate)
            net = float(decision.net_edge)
            max_price = (None if decision.max_price is None
                         else float(decision.max_price))
            latency = float(self.state.feeds.latency_ms)
        except (TypeError, ValueError):
            return TradeGuardResult(
                False, "INPUT", "invalid order/latency input", decision=decision,
                stop_cycle=True)
        if decision.side not in {"UP", "DOWN"}:
            return TradeGuardResult(False, "INPUT", "invalid order side",
                                    decision=decision, stop_cycle=True)
        if (not math.isfinite(price) or not 0.0 < price < 1.0
                or not math.isfinite(size) or size <= 0.0
                or not math.isfinite(p_win) or not 0.0 <= p_win <= 1.0
                or not math.isfinite(fee_rate) or fee_rate < 0.0
                or not math.isfinite(net)
                or (max_price is not None
                    and (not math.isfinite(max_price) or not 0.0 < max_price < 1.0))):
            return TradeGuardResult(
                False, "INPUT", "non-finite or out-of-range order input",
                decision=decision, stop_cycle=True)
        if not math.isfinite(latency) or latency < 0.0:
            return TradeGuardResult(
                False, "KILL", "invalid/non-finite feed latency",
                decision=decision, stop_cycle=True)

        if (not shadow and self.cfg.mode == BotMode.LIVE_TRADING
                and self.cfg.learning.require_validated_live_model
                and not (getattr(pred, "using_validated_model", False)
                         and getattr(pred, "model_live_approved", False))):
            return TradeGuardResult(
                False, "MODEL",
                "LIVE blocked: probability artifact is not validated and promoted",
                decision=decision, stop_cycle=True)
        if (not shadow and self.cfg.mode == BotMode.LIVE_TRADING
                and self.cfg.learning.require_validated_live_execution
                and not (self.execution_model.live_approved
                         and not self.execution_model.is_stale(
                             self.cfg.learning.artifact_max_age_days))):
            return TradeGuardResult(
                False, "MODEL",
                "LIVE blocked: execution artifact is not validated and promoted",
                decision=decision, stop_cycle=True)
        if (not shadow and self.cfg.mode == BotMode.LIVE_TRADING
                and (self.cfg.learning.require_validated_live_model
                     or self.cfg.learning.require_validated_live_execution)):
            probability_promotion = str(
                getattr(pred, "model_promotion_id", "") or "")
            execution_promotion = str(
                self.execution_model.metadata.get("promotion_id") or "")
            if (not probability_promotion or not execution_promotion
                    or probability_promotion != execution_promotion):
                return TradeGuardResult(
                    False, "MODEL",
                    "LIVE blocked: outcome/execution artifacts are not one promotion pair",
                    decision=decision, stop_cycle=True)
        if shadow:
            probability_run = str(
                getattr(pred, "candidate_model_run_id", "") or "")
            execution_run = self.execution_model.model_run_id
            if (not self.execution_model.validated or not probability_run
                    or probability_run != execution_run):
                return TradeGuardResult(
                    False, "MODEL",
                    "shadow blocked: outcome/execution artifacts are not one validated run",
                    decision=decision)

        market = pred.market
        try:
            secs_left = float(market.seconds_remaining())
        except (TypeError, ValueError):
            secs_left = math.nan
        if not math.isfinite(secs_left):
            return TradeGuardResult(False, "TIME", "invalid market countdown",
                                    decision=decision, stop_cycle=True)
        current = getattr(pred, "current_btc", None) or self.data.current_price()

        if ((self.cfg.mode == BotMode.LIVE_TRADING or shadow)
                and self.cfg.feeds.global_flow_enabled):
            flow = self.data.global_flow_snapshot(5.0, "spot")
            if not flow.trusted:
                return TradeGuardResult(
                    False, "FLOW",
                    f"global BTC flow unavailable: {len(flow.active_venues)} fresh "
                    f"venues, coverage {flow.coverage:.0%}",
                    decision=decision)

        gap = self.ptb_gap_frac(current, market.price_to_beat)
        if gap is None:
            return TradeGuardResult(False, "GAP", "missing current price or PTB", decision=decision)
        late = secs_left <= self.r.time_late_guard
        gap_min = self.r.ptb_gap_late_frac if late else self.r.ptb_gap_min_frac
        if gap + 1e-12 < gap_min:
            return TradeGuardResult(
                False, "GAP",
                f"PTB gap {gap:.5%} < required {gap_min:.5%}",
                decision=decision,
            )

        tier = self.time_tier(secs_left)
        if tier == "hard_close":
            return TradeGuardResult(
                False, "TIME",
                f"{secs_left:.0f}s left <= hard close {self.r.time_hard_close:.0f}s",
                decision=decision, stop_cycle=True, late=True,
            )
        if tier == "normal_close" and order_kind == "entry":
            return TradeGuardResult(
                False, "TIME",
                f"{secs_left:.0f}s left <= normal-entry close {self.r.time_normal_close:.0f}s",
                decision=decision, stop_cycle=True, late=True,
            )

        liq = self._liquidity_check(
            decision, pred, enforce_execution_model=shadow)
        if not liq.allowed:
            return liq

        kill = self._kill_switch_check()
        if not kill.allowed:
            return kill

        return TradeGuardResult(
            True, "PASS", "ok", decision=liq.decision,
            late=late, visible_depth_usd=liq.visible_depth_usd,
        )

    def _liquidity_check(self, decision: RiskDecision, pred: Any = None,
                         *, enforce_execution_model: bool = False) -> TradeGuardResult:
        if not self.data.pm_book_is_fresh(
                decision.side, self.cfg.feeds.stale_feed_seconds):
            return TradeGuardResult(
                False, "LIQ", "Polymarket order book is stale",
                decision=decision, stop_cycle=True)
        book = self._book(decision.side)
        if book.best_ask is None:
            return TradeGuardResult(False, "LIQ", "no real CLOB ask", decision=decision)
        try:
            best_ask = float(book.best_ask)
            best_bid = float(book.best_bid) if book.best_bid is not None else math.nan
            spread = float(book.spread) if book.spread is not None else math.nan
        except (TypeError, ValueError):
            best_ask = best_bid = spread = math.nan
        if (not math.isfinite(best_ask) or not 0.0 < best_ask < 1.0
                or not math.isfinite(best_bid) or not 0.0 < best_bid < 1.0
                or not math.isfinite(spread) or spread < 0.0):
            return TradeGuardResult(False, "LIQ", "invalid CLOB spread", decision=decision)
        if spread > self.r.max_slippage:
            return TradeGuardResult(
                False, "LIQ",
                f"spread {spread:.4f} > max slippage {self.r.max_slippage:.4f}",
                decision=decision,
            )

        configured_cap = min(0.99, max(float(decision.price), 0.01) + self.r.max_slippage)
        # Bound the actual live limit by probability, fee, and the minimum net
        # edge. Even a full fill at the worst permitted price must remain +EV.
        if decision.p_win > 0:
            affordable = max_price_for_net_edge(
                decision.p_win, self.r.min_execution_edge, decision.fee_rate)
            if affordable is None:
                return TradeGuardResult(
                    False, "COST", "probability cannot support required net edge",
                    decision=decision)
            limit_price = min(configured_cap, affordable)
        else:
            # Compatibility for manually constructed decisions; production risk
            # decisions always carry p_win and therefore always use the EV cap.
            limit_price = configured_cap
        if best_ask > limit_price + 1e-12:
            return TradeGuardResult(
                False, "COST" if decision.p_win > 0 else "LIQ",
                f"ask {best_ask:.4f} above safe limit {limit_price:.4f}",
                decision=decision,
            )

        depth = self.ask_depth_usd(decision.side, limit_price)
        min_usd = max(1.0, float(self.r.min_position_usd))
        if depth is None:
            return TradeGuardResult(False, "LIQ", "no visible ask depth", decision=decision)
        if depth + 1e-9 < min_usd:
            return TradeGuardResult(
                False, "LIQ",
                f"visible ask depth ${depth:.2f} < min ${min_usd:.2f}",
                decision=decision, visible_depth_usd=depth,
            )
        if depth + 1e-9 < decision.size_usd:
            lowered = self.depth_capped_notional(depth, min_usd, decision.size_usd)
            if lowered is None:
                return TradeGuardResult(
                    False, "LIQ",
                    f"visible ask depth ${depth:.2f} cannot support min order",
                    decision=decision, visible_depth_usd=depth,
                )
            decision = replace(
                decision,
                size_usd=lowered,
                reason=f"{decision.reason}; guard depth-capped to ${lowered:.2f}",
            )

        vwap, filled, complete = self.data.executable_buy_vwap(
            decision.side, decision.size_usd, limit_price)
        try:
            vwap_value = float(vwap) if vwap is not None else math.nan
            filled_value = float(filled)
        except (TypeError, ValueError):
            vwap_value = filled_value = math.nan
        if (not complete or not math.isfinite(vwap_value)
                or not 0.0 < vwap_value < 1.0
                or not math.isfinite(filled_value) or filled_value < 0.0):
            return TradeGuardResult(
                False, "LIQ",
                f"visible book fills only ${filled:.2f} of ${decision.size_usd:.2f}",
                decision=decision, visible_depth_usd=depth)
        actual_edge = (net_edge(decision.p_win, vwap_value, decision.fee_rate)
                       if decision.p_win > 0 else decision.net_edge)
        if decision.p_win > 0 and actual_edge + 1e-12 < self.r.min_execution_edge:
            return TradeGuardResult(
                False, "COST",
                f"net edge {actual_edge:+.4f} < {self.r.min_execution_edge:.4f}",
                decision=decision, visible_depth_usd=depth)
        adjusted = replace(
            decision, price=vwap_value, max_price=limit_price, net_edge=actual_edge,
            reason=(f"{decision.reason}; book VWAP {vwap_value:.4f}, "
                    f"worst limit {limit_price:.4f}, net edge {actual_edge:+.4f}"),
        )

        # The execution model is independent from the outcome model. In
        # VALIDATED mode (and always in guarded LIVE mode), low fill probability
        # or adverse expected slippage turns the decision into an abstention.
        enforce_execution = (
            enforce_execution_model
            or str(self.cfg.learning.model_mode).upper() == "VALIDATED"
            or (self.cfg.mode == BotMode.LIVE_TRADING
                and self.cfg.learning.require_validated_live_execution))
        if enforce_execution and not self.execution_model.validated:
            return TradeGuardResult(
                False, "EXEC_MODEL", "validated execution model unavailable",
                decision=adjusted, visible_depth_usd=depth)
        if pred is None:
            # Compatibility for isolated cost/depth unit tests. Production always
            # supplies the full prediction through evaluate().
            return TradeGuardResult(
                True, "LIQ", "cost and depth verified", decision=adjusted,
                visible_depth_usd=depth)
        try:
            exec_features = build_execution_features(
                self.data, pred, decision.side, adjusted.size_usd, limit_price,
                float(self.state.feeds.latency_ms), order_type=self.r.live_order_type)
            estimate = self.execution_model.estimate(exec_features, vwap_value)
        except Exception as exc:  # malformed feature state must never reach signing
            log.error("[guard] execution feature/model failure: %r", exc)
            return TradeGuardResult(
                False, "EXEC_MODEL", "execution feature/model calculation failed",
                decision=adjusted, visible_depth_usd=depth, stop_cycle=True)
        if enforce_execution and not estimate.available:
            return TradeGuardResult(
                False, "EXEC_MODEL", estimate.reason or "execution estimate unavailable",
                decision=adjusted, visible_depth_usd=depth)
        try:
            fill_probability = float(estimate.fill_probability)
            expected_price = float(estimate.expected_price)
        except (TypeError, ValueError):
            fill_probability = expected_price = math.nan
        if (not math.isfinite(fill_probability)
                or not 0.0 <= fill_probability <= 1.0
                or not math.isfinite(expected_price)
                or not 0.0 < expected_price < 1.0):
            return TradeGuardResult(
                False, "EXEC_MODEL", "non-finite execution estimate",
                decision=adjusted, visible_depth_usd=depth)
        if (enforce_execution
                and estimate.fill_probability < self.cfg.learning.min_fill_probability):
            return TradeGuardResult(
                False, "EXEC_MODEL",
                f"fill probability {estimate.fill_probability:.1%} < "
                f"{self.cfg.learning.min_fill_probability:.1%}",
                decision=adjusted, visible_depth_usd=depth)
        expected_edge = (net_edge(adjusted.p_win, estimate.expected_price,
                                  adjusted.fee_rate)
                         if adjusted.p_win > 0 else adjusted.net_edge)
        if not math.isfinite(expected_edge):
            return TradeGuardResult(
                False, "EXEC_MODEL", "non-finite expected execution edge",
                decision=adjusted, visible_depth_usd=depth)
        if (enforce_execution
                and expected_edge + 1e-12 < self.cfg.learning.conservative_edge):
            return TradeGuardResult(
                False, "EXEC_MODEL",
                f"latency/slippage edge {expected_edge:+.4f} < "
                f"{self.cfg.learning.conservative_edge:.4f}",
                decision=adjusted, visible_depth_usd=depth)
        adjusted = replace(
            adjusted,
            reason=(f"{adjusted.reason}; fill P {estimate.fill_probability:.1%}; "
                    f"expected execution edge {expected_edge:+.4f}"),
        )
        return TradeGuardResult(
            True, "LIQ", "cost and depth verified", decision=adjusted,
            visible_depth_usd=depth)

    def _kill_switch_check(self) -> TradeGuardResult:
        now = time.monotonic()
        if self._kill_until > now:
            return TradeGuardResult(
                False, "KILL",
                f"{self._kill_reason or 'kill switch'} cooldown "
                f"{self._kill_until - now:.0f}s remaining",
                stop_cycle=True,
            )
        if self.data.is_stale(self.cfg.feeds.stale_feed_seconds):
            age = self.data.primary_price_age()
            return TradeGuardResult(
                False, "KILL",
                f"feed stale age={age:.1f}s" if age is not None else "feed stale",
                stop_cycle=True,
            )
        latency = float(self.state.feeds.latency_ms)
        if not math.isfinite(latency) or latency < 0.0:
            return TradeGuardResult(
                False, "KILL", "invalid/non-finite feed latency", stop_cycle=True)
        if latency > self.r.kill_latency_ms:
            return TradeGuardResult(
                False, "KILL",
                f"latency {latency:.0f}ms > {self.r.kill_latency_ms:.0f}ms",
                stop_cycle=True,
            )
        if not self.state.health_ok:
            return TradeGuardResult(False, "KILL", "system health degraded", stop_cycle=True)
        return TradeGuardResult(True, "KILL", "ok")

    def ask_depth_usd(self, side: str, max_price: float) -> Optional[float]:
        book = self._book(side)
        if not book.asks:
            return None
        total = 0.0
        found = False
        for raw_price, raw_size in book.asks:
            try:
                price = float(raw_price)
                size = float(raw_size)
            except (TypeError, ValueError):
                continue
            if (not math.isfinite(price) or not math.isfinite(size)
                    or not 0.0 < price < 1.0 or size <= 0.0):
                continue
            if price <= max_price:
                total += price * size
                found = True
        return total if found else 0.0

    def _book(self, side: str) -> OrderBook:
        return self.data.pm_up_book if side == "UP" else self.data.pm_down_book

    @staticmethod
    def depth_capped_notional(depth_usd: float, min_usd: float, requested_usd: float) -> Optional[float]:
        try:
            if not all(math.isfinite(float(value))
                       for value in (depth_usd, min_usd, requested_usd)):
                return None
        except (TypeError, ValueError):
            return None
        safe = round(max(0.0, depth_usd) * 0.98, 2)
        if safe + 1e-9 < min_usd:
            return None
        return round(min(requested_usd, safe), 2)
