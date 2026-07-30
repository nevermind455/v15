"""
risk_department.py — Position sizing and risk control for QUANTUM PRIME X.

The bot explicitly abstains when probability uncertainty, execution costs, or
data quality consume the edge. Sizing uses fractional Kelly on the conservative
probability bound, then remains capped by the maximum position fraction.

Hard limits can still BLOCK a trade (these are safety stops, not signal skips):
    * daily loss limit reached
    * consecutive-loss circuit breaker
    * insufficient book liquidity
    * excessive expected slippage
"""
from __future__ import annotations

import math
from dataclasses import dataclass


from config import BotMode, get_config
from data_department import MarketData
from logger import get_logger
from quant_department import Prediction
from state_manager import get_state
from trading_costs import net_edge as execution_net_edge
from trading_costs import notional_for_total_cost
from trading_costs import taker_fee_per_share

log = get_logger("trade")


@dataclass
class RiskDecision:
    approved: bool
    side: str
    size_usd: float
    price: float
    reason: str
    kelly_fraction: float = 0.0
    p_win: float = 0.0
    fee_rate: float = 0.0
    max_price: float | None = None
    net_edge: float = 0.0
    forced: bool = False


class RiskDepartment:
    def __init__(self, data: MarketData, portfolio=None) -> None:
        self.cfg = get_config()
        self.r = self.cfg.risk
        self.data = data
        self.portfolio = portfolio          # optional PortfolioDepartment
        self.state = get_state()
        self.trade_every_market = bool(
            self.cfg.mode == BotMode.DRY_RUN and self.r.dry_run_force_trade)

    @staticmethod
    def _clamp(x: float, floor: float) -> float:
        """Clamp a dynamic sizing damper to [floor, 1.0]."""
        return max(floor, min(1.0, x))

    def _bankroll(self) -> float:
        if self.portfolio:
            if (self.cfg.mode == BotMode.LIVE_TRADING
                    and getattr(self.portfolio, "live_balance", None) is None):
                # Do not Kelly-size real money from a configured fallback when the
                # read-only wallet balance is unavailable. The periodic refresher
                # unlocks sizing once an authoritative balance arrives.
                return 0.0
            return self.portfolio.current_bankroll()
        return self.r.starting_bankroll

    def _kelly(self, p_win: float, price: float, fee_rate: float = 0.0) -> float:
        """Fractional Kelly using the fee-adjusted effective cost."""
        a = min(max(price + taker_fee_per_share(price, fee_rate), 0.01), 0.999)
        if a >= 1:
            return 0.0
        f_star = (p_win - a) / (1 - a)
        return max(0.0, f_star) * self.r.kelly_fraction

    def _entry_price(self, side: str) -> float:
        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        if book.best_ask is not None:
            return book.best_ask
        if side == "UP":
            return self.data.pm_up_price if self.data.pm_up_price is not None else 0.5
        return self.data.pm_down_price if self.data.pm_down_price is not None else 0.5

    def force_dry_run_decision(self, pred: Prediction,
                               rejected_reason: str) -> RiskDecision | None:
        """Create a small simulated fallback entry for DRY_RUN research only.

        This intentionally bypasses strategy-quality and executable-book gates so
        every eligible dry-run market yields a labelled observation. It cannot be
        reached in PAPER_TRADING or LIVE_TRADING, and the execution layer still
        enforces valid terms, one position per market, and duplicate protection.
        """
        if not self.trade_every_market or self.cfg.mode != BotMode.DRY_RUN:
            return None

        side = str(getattr(pred, "trade_side", ""))
        if side not in {"UP", "DOWN"}:
            side = str(getattr(pred, "prediction", ""))
        if side not in {"UP", "DOWN"}:
            return None

        book = self.data.pm_up_book if side == "UP" else self.data.pm_down_book
        raw_price = book.best_ask
        price_source = "CLOB ask"
        if raw_price is None:
            raw_price = (self.data.pm_up_price if side == "UP"
                         else self.data.pm_down_price)
            price_source = "Polymarket quote"
        try:
            price = float(raw_price)
        except (TypeError, ValueError):
            price = 0.5
            price_source = "neutral fallback"
        if not math.isfinite(price) or not 0.0 < price < 1.0:
            price = 0.5
            price_source = "neutral fallback"

        try:
            p_win = float(pred.p_up if side == "UP" else pred.p_down)
        except (AttributeError, TypeError, ValueError):
            p_win = 0.5
        if not math.isfinite(p_win):
            p_win = 0.5
        p_win = min(max(p_win, 0.0), 1.0)

        try:
            fee_rate = float(
                pred.market.taker_fee_rate if pred.market.fees_enabled else 0.0)
        except (AttributeError, TypeError, ValueError):
            fee_rate = 0.0
        if not math.isfinite(fee_rate) or fee_rate < 0.0:
            fee_rate = 0.0

        bankroll = self._bankroll()
        if not math.isfinite(bankroll) or bankroll <= 0.0:
            bankroll = self.r.starting_bankroll
        capital_budget = min(
            10.0,
            bankroll * 0.01,
            bankroll * self.r.max_position_fraction,
        )
        if capital_budget <= 0.0:
            return None
        size = notional_for_total_cost(capital_budget, price, fee_rate)
        if not math.isfinite(size) or size <= 0.0:
            return None
        size = max(0.01, math.floor(size * 100.0) / 100.0)
        edge = execution_net_edge(p_win, price, fee_rate)
        reason = (
            "FORCED_DRY_RUN: normal entry rejected"
            f" ({rejected_reason or 'unspecified'}); price={price_source}"
        )
        return RiskDecision(
            True, side, size, price, reason,
            p_win=p_win, fee_rate=fee_rate, net_edge=edge, forced=True)

    def evaluate(self, pred: Prediction, *, shadow: bool = False) -> RiskDecision:
        side = str(getattr(pred, "trade_side", ""))
        if side not in {"UP", "DOWN"}:
            return RiskDecision(False, side, 0.0, 0.0, "invalid prediction side")
        try:
            central_p = float(pred.p_up if side == "UP" else pred.p_down)
            p_win = float(
                pred.conservative_p_win
                if pred.using_validated_model and pred.conservative_p_win is not None
                else central_p)
            price = float(self._entry_price(side))
            fee_rate = float(
                pred.market.taker_fee_rate if pred.market.fees_enabled else 0.0)
            bankroll = float(self._bankroll())
            seconds_left = float(pred.market.seconds_remaining())
            volatility = float(pred.features.volatility)
            confidence = float(pred.confidence)
        except (AttributeError, TypeError, ValueError):
            return RiskDecision(False, side, 0.0, 0.0,
                                "invalid or missing risk/model input")
        if not math.isfinite(central_p) or not 0.0 <= central_p <= 1.0:
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite central probability")
        if not math.isfinite(p_win) or not 0.0 <= p_win <= 1.0:
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite conservative probability")
        if not math.isfinite(price) or not 0.0 < price < 1.0:
            return RiskDecision(False, side, 0.0, 0.0,
                                "invalid/non-finite executable price")
        if not math.isfinite(fee_rate) or not 0.0 <= fee_rate <= 1.0:
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite fee rate")
        if not math.isfinite(bankroll) or bankroll <= 0.0:
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite bankroll")
        if not math.isfinite(seconds_left):
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite market countdown")
        if not math.isfinite(volatility) or volatility < 0.0:
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite volatility")
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite confidence")
        if (not math.isfinite(float(self.r.max_volatility))
                or self.r.max_volatility <= 0.0
                or not math.isfinite(float(self.r.size_lat_ceiling_ms))
                or self.r.size_lat_ceiling_ms <= 0.0
                or not math.isfinite(float(self.r.size_liq_ref_usd))
                or self.r.size_liq_ref_usd <= 0.0
                or not math.isfinite(float(self.r.max_position_fraction))
                or not 0.0 < self.r.max_position_fraction <= 1.0):
            return RiskDecision(False, side, 0.0, price, "invalid risk configuration")
        edge_at_ask = execution_net_edge(p_win, price, fee_rate)
        if not math.isfinite(edge_at_ask):
            return RiskDecision(False, side, 0.0, price,
                                "invalid/non-finite executable edge")

        # ---- hard limits (can block) ----
        if seconds_left < self.cfg.learning.no_trade_final_seconds:
            return RiskDecision(
                False, side, 0.0, price,
                f"final {self.cfg.learning.no_trade_final_seconds:.0f}s disabled")
        if str(self.cfg.learning.model_mode).upper() == "VALIDATED" and not pred.using_validated_model:
            return RiskDecision(False, side, 0.0, price,
                                f"validated model abstained: {pred.abstain_reason or 'unavailable'}")
        if (not shadow and self.cfg.mode.value == "LIVE_TRADING"
                and self.cfg.learning.require_validated_live_model
                and not (pred.using_validated_model and pred.model_live_approved)):
            return RiskDecision(False, side, 0.0, price,
                                "LIVE requires a validated, explicitly promoted model artifact")
        if self.portfolio:
            if self.portfolio.daily_loss_breached(self.r.daily_loss_limit):
                return RiskDecision(False, side, 0.0, price, "daily loss limit reached")
            if self.portfolio.consecutive_losses() >= self.r.max_consecutive_losses:
                return RiskDecision(False, side, 0.0, price,
                                    f"consecutive-loss breaker ({self.r.max_consecutive_losses})")

        # volatility protection
        if volatility > self.r.max_volatility:
            return RiskDecision(False, side, 0.0, price,
                                f"volatility {volatility:.5f} > "
                                f"{self.r.max_volatility} ceiling")

        # drawdown control
        if self.portfolio:
            dd = float(self.portfolio.snapshot().max_drawdown)
            if not math.isfinite(dd) or dd < 0.0:
                return RiskDecision(False, side, 0.0, price,
                                    "invalid/non-finite portfolio drawdown")
            if dd >= self.r.max_drawdown_limit:
                return RiskDecision(False, side, 0.0, price,
                                    f"drawdown {dd:.1%} >= {self.r.max_drawdown_limit:.0%} limit")

        # liquidity: gauge the POLYMARKET book for the side we trade (not Binance).
        # None => no PM book snapshot yet, so we can't (and don't) gate on it.
        liq = self.data.pm_liquidity_usd(side)
        if liq is not None:
            try:
                liq = float(liq)
            except (TypeError, ValueError):
                return RiskDecision(False, side, 0.0, price,
                                    "invalid PM liquidity")
            if not math.isfinite(liq) or liq < 0.0:
                return RiskDecision(False, side, 0.0, price,
                                    "invalid/non-finite PM liquidity")
        if liq is not None and liq < self.r.min_liquidity_usd:
            return RiskDecision(False, side, 0.0, price, f"insufficient PM liquidity (${liq:,.0f})")

        # slippage proxy from the PM book's two-sided sum. Meaningful only when the
        # DOWN quote is a real observation (not synthesized as 1 - up).
        if (self.data.pm_down_is_real and self.data.pm_up_price is not None
                and self.data.pm_down_price is not None):
            up_price = float(self.data.pm_up_price)
            down_price = float(self.data.pm_down_price)
            if (not math.isfinite(up_price) or not math.isfinite(down_price)
                    or not 0.0 < up_price < 1.0 or not 0.0 < down_price < 1.0):
                return RiskDecision(False, side, 0.0, price,
                                    "invalid/non-finite PM quote")
            implied = up_price + down_price
            slippage = abs(implied - 1.0)
            if slippage > self.r.max_slippage:
                return RiskDecision(False, side, 0.0, price,
                                    f"expected slippage {slippage:.3f} > {self.r.max_slippage}")

        # ---- sizing ----
        required_edge = (self.cfg.learning.conservative_edge
                         if pred.using_validated_model else self.cfg.quant.min_edge)
        meets_bar = (confidence >= self.cfg.quant.min_confidence
                     and edge_at_ask >= required_edge)
        kelly = self._kelly(p_win, price, fee_rate)
        if meets_bar:
            # Dynamic dampers in [floor,1]: shrink size as conditions worsen, so
            # full size happens only when edge + confidence + liquidity all align
            # and the feed is fast & calm. Each is multiplicative.
            vol_damp = self._clamp(1.0 - volatility / self.r.max_volatility, 0.2)
            lat_ms = float(self.state.snapshot()["feeds"]["latency_ms"])
            if not math.isfinite(lat_ms) or lat_ms < 0.0:
                return RiskDecision(False, side, 0.0, price,
                                    "invalid/non-finite feed latency")
            lat_damp = self._clamp(1.0 - lat_ms / self.r.size_lat_ceiling_ms, 0.3)
            liq_now = liq if liq is not None else self.r.min_liquidity_usd
            liq_damp = self._clamp(liq_now / self.r.size_liq_ref_usd, 0.3)
            frac = kelly * (0.5 + 0.5 * confidence) * vol_damp * lat_damp * liq_damp
            frac = min(frac, self.r.max_position_fraction)
            # Kelly's fraction is an all-in capital allocation. Convert it to
            # share notional after reserving the match-time taker fee so the
            # configured position cap remains a true capital-at-risk cap.
            size = notional_for_total_cost(bankroll * frac, price, fee_rate)
            reason = (f"kelly {kelly:.3f} x conf {confidence:.2f} "
                      f"x vol {vol_damp:.2f} x lat {lat_damp:.2f} x liq {liq_damp:.2f}")
        else:
            return RiskDecision(
                False, side, 0.0, price,
                f"abstain: conf {confidence:.2f}<{self.cfg.quant.min_confidence:.2f} "
                f"or executable LCB edge {edge_at_ask:+.3f}<{required_edge:.3f}",
                p_win=p_win, fee_rate=fee_rate, net_edge=edge_at_ask)

        if size < self.r.min_position_usd:
            return RiskDecision(False, side, 0.0, price,
                                f"abstain: Kelly size ${size:.2f} below minimum")

        size = math.floor(min(size, bankroll * self.r.max_position_fraction) * 100.0) / 100.0
        return RiskDecision(
            True, side, size, price, reason, kelly,
            p_win=p_win, fee_rate=fee_rate, net_edge=edge_at_ask)


if __name__ == "__main__":
    import asyncio
    import os
    os.environ["QPX_SIMULATE"] = "1"
    from data_department import DataDepartment
    from market_discovery_department import MarketDiscoveryDepartment
    from quant_department import QuantDepartment

    async def _demo() -> None:
        dd = DataDepartment(); await dd.start(); await asyncio.sleep(2.5)
        market = await MarketDiscoveryDepartment(dd.data).discover()
        pred = QuantDepartment(dd.data).predict(market)
        dec = RiskDepartment(dd.data).evaluate(pred)
        print("side:", dec.side, "| approved:", dec.approved,
              "| size: $", dec.size_usd, "| reason:", dec.reason)
        await dd.stop()

    asyncio.run(_demo())
