"""Record candidate-model decisions without allowing them to place orders."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from config import get_config
from database import get_db
from decision_snapshot import decision_timestamp_iso
from entry_policy import entry_time_ready, strong_entry_signal
from execution_model_v2 import ExecutionModelV2, build_execution_features
from logger import get_logger
from state_manager import get_state
from trading_costs import net_edge

log = get_logger("system")


class ShadowRunner:
    def __init__(self, data: Any, risk: Any = None, guard: Any = None) -> None:
        self.cfg = get_config()
        self.data = data
        self.db = get_db()
        self.state = get_state()
        self.execution = ExecutionModelV2(self.cfg.learning.execution_artifact)
        self.risk = risk
        self.guard = guard
        self._actionable_keys: set[tuple[str, str]] = set()

    def record(self, pred: Any) -> None:
        candidate = getattr(pred, "candidate_model", None)
        features = getattr(pred, "model_features", None) or {}
        if candidate is None:
            return
        model_run_id = str(getattr(pred, "candidate_model_run_id", "") or "")
        side = "UP" if candidate.p_up >= 0.5 else "DOWN"
        conservative_p = candidate.conservative_probability(side)
        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        price = book.best_ask
        fee_rate = pred.market.taker_fee_rate if pred.market.fees_enabled else 0.0
        conservative_edge = (net_edge(conservative_p, price, fee_rate)
                             if price is not None else -1.0)
        reasons = []
        if not candidate.available:
            reasons.append(candidate.reason)
        if price is None:
            reasons.append("no executable ask")
        if conservative_edge < self.cfg.learning.conservative_edge:
            reasons.append(
                f"LCB edge {conservative_edge:+.4f} < {self.cfg.learning.conservative_edge:.4f}")
        if not model_run_id:
            reasons.append("candidate artifact has no model_run_id")
        execution_ready = bool(
            self.execution.validated
            and self.execution.model_run_id
            and self.execution.model_run_id == model_run_id)
        if not execution_ready:
            reasons.append("execution artifact is not validated for this model run")

        candidate_confidence = getattr(pred, "candidate_confidence", None)
        try:
            candidate_confidence = float(candidate_confidence)
        except (TypeError, ValueError):
            candidate_confidence = 0.0
        central_edge = (net_edge(candidate.p_up if side == "UP" else 1.0 - candidate.p_up,
                                 price, fee_rate)
                        if price is not None else -1.0)
        candidate_view = replace(
            pred, p_up=candidate.p_up, p_down=1.0 - candidate.p_up,
            confidence=candidate_confidence, expected_value=central_edge,
            ev_up=(net_edge(candidate.p_up, self.data.pm_up_book.best_ask, fee_rate)
                   if self.data.pm_up_book.best_ask is not None else -1.0),
            ev_down=(net_edge(1.0 - candidate.p_up,
                              self.data.pm_down_book.best_ask, fee_rate)
                     if self.data.pm_down_book.best_ask is not None else -1.0),
            prediction=side, trade_side=side, using_validated_model=True,
            model_live_approved=False, model_promotion_id="",
            conservative_p_win=conservative_p,
            conservative_edge=conservative_edge,
            abstain_reason="")

        try:
            seconds = float(pred.features.seconds_remaining)
        except (AttributeError, TypeError, ValueError, OverflowError):
            try:
                seconds = float(pred.market.seconds_remaining())
            except (AttributeError, TypeError, ValueError, OverflowError):
                seconds = math.nan
        if not math.isfinite(seconds):
            reasons.append("invalid market countdown")
        time_ready = entry_time_ready(self.cfg, seconds)
        strong, signal_reason = strong_entry_signal(
            candidate_view, self.cfg, seconds)
        if not time_ready:
            reasons.append("outside production normal-entry timing")
        if not strong:
            reasons.append(signal_reason)

        size = max(self.cfg.risk.min_position_usd,
                   min(10.0, self.cfg.risk.starting_bankroll * 0.01))
        final_decision = None
        guard_result = None
        if (candidate.available and model_run_id and time_ready and strong
                and self.risk is not None and self.guard is not None):
            decision = self.risk.evaluate(candidate_view, shadow=True)
            if not decision.approved:
                reasons.append(f"RISK: {decision.reason}")
            else:
                guard_result = self.guard.evaluate(
                    candidate_view, decision, order_kind="entry", shadow=True)
                if guard_result.allowed:
                    final_decision = guard_result.decision or decision
                    size = float(final_decision.size_usd)
                    price = float(final_decision.price)
                    conservative_edge = float(final_decision.net_edge)
                else:
                    reasons.append(f"{guard_result.stage}: {guard_result.reason}")
        elif self.risk is None or self.guard is None:
            reasons.append("production risk/guard policy unavailable")

        exec_features = build_execution_features(
            self.data, candidate_view, side, size, price,
            float(getattr(self.state.feeds, "latency_ms", 0.0)),
            order_type=self.cfg.risk.live_order_type,
            recent_fill_rate=self._recent_fill_rate())
        estimate = self.execution.estimate(exec_features, price or 0.5)
        if not estimate.available:
            reasons.append(estimate.reason)
        elif estimate.fill_probability < self.cfg.learning.min_fill_probability:
            reasons.append(
                f"fill P {estimate.fill_probability:.1%} < "
                f"{self.cfg.learning.min_fill_probability:.1%}")

        actionable = bool(final_decision is not None and guard_result is not None
                          and guard_result.allowed and estimate.available
                          and execution_ready
                          and estimate.fill_probability
                          >= self.cfg.learning.min_fill_probability)
        key = (model_run_id, str(pred.market.market_id))
        if actionable:
            already = key in self._actionable_keys
            if not already:
                already = bool(self.db.query(
                    "SELECT 1 FROM shadow_predictions WHERE model_run_id=? "
                    "AND market_id=? AND actionable=1 LIMIT 1", key))
            if already:
                actionable = False
                reasons.append("production policy already selected this market")
            else:
                self._actionable_keys.add(key)
        self.db.record_shadow_prediction(
            ts_et=decision_timestamp_iso(
                getattr(pred, "decision_books", None)),
            market_id=pred.market.market_id,
            seconds_remaining=(seconds if math.isfinite(seconds) else None),
            horizon=candidate.horizon,
            model_version=getattr(
                pred, "candidate_model_version", "market-relative-v4-synchronized"),
            model_run_id=model_run_id,
            market_p_up=pred.market_p_up, p_up=candidate.p_up,
            lower_up=candidate.lower_up, upper_up=candidate.upper_up,
            side=side, conservative_p=conservative_p,
            executable_price=price, conservative_edge=conservative_edge,
            fill_probability=estimate.fill_probability,
            actionable=int(actionable), feature_coverage=candidate.feature_coverage,
            reason="; ".join(reason for reason in reasons if reason) or "production-equivalent shadow pass",
            features_json={
                "outcome": features,
                "execution": exec_features,
                "sample_quality": getattr(pred, "sample_quality", {}),
                "decision_books": getattr(pred, "decision_books", {}),
                "accuracy_gate": getattr(pred, "accuracy_gate", {}),
            },
        )

    def _recent_fill_rate(self) -> float:
        rows = self.db.query(
            "SELECT status FROM trades WHERE status IN "
            "('OPEN','OPEN_RECOVERED','SETTLED','REJECTED','ORDER_UNKNOWN') "
            "ORDER BY id DESC LIMIT 100")
        if not rows:
            return 0.5
        filled = sum(1 for row in rows
                     if str(row["status"]).upper() in {"OPEN", "OPEN_RECOVERED", "SETTLED"})
        return filled / len(rows)


__all__ = ["ShadowRunner"]
