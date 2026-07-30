"""
execution_model.py — Parametric execution-cost model for the QPX backtester.

The backtest's headline metric is realized NET edge AFTER execution costs, not
raw prediction accuracy. A model that looks profitable on mid-prices routinely
loses money once you pay the spread, walk the book, miss FOK fills, and eat
latency. This module turns an intended order into a realistic fill.

Cost components (all configurable; QPX_EXEC_* env overrides):
  * fee        — explicit venue fee in bps (Polymarket CLOB ~0, kept for generality)
  * spread     — you BUY at the ask, not the mid; real best_ask when a book
                 snapshot exists, else `assumed_half_spread`
  * slippage   — walking past top-of-book depth for large size (size vs depth)
  * latency    — decision->fill delay; adverse price drift over that delay both
                 worsens the fill and can KILL a FOK order
  * missed/rejected fills — a FOK that can't fully fill within depth+limit is a
                 MISS (no position); separately, an invalid order is REJECTED

When a real `book` snapshot (from book_snapshots) is supplied the spread/depth
are REAL; otherwise the parametric assumptions stand in until live snapshots
accumulate. Either way the backtest never assumes a free mid-price fill.
"""
from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Optional


def _f(key: str, default: float) -> float:
    try:
        value = float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


@dataclass
class CostParams:
    fee_bps: float = 0.0              # explicit trading fee (bps of notional)
    assumed_half_spread: float = 0.01  # half-spread in price units when no book (1c)
    assumed_top_depth_usd: float = 500.0   # USDC fillable at top-of-book when no book
    slippage_coeff: float = 0.5      # price impact per unit of (excess size / depth)
    latency_ms: float = 400.0        # decision -> submission delay
    fok_depth_multiple: float = 3.0  # max size (× top depth) a FOK can still fill
    adverse_kill_mult: float = 1.0   # FOK killed if adverse move > this × half-spread

    @classmethod
    def from_env(cls) -> "CostParams":
        return cls(
            fee_bps=_f("QPX_EXEC_FEE_BPS", 0.0),
            assumed_half_spread=_f("QPX_EXEC_HALF_SPREAD", 0.01),
            assumed_top_depth_usd=_f("QPX_EXEC_TOP_DEPTH", 500.0),
            slippage_coeff=_f("QPX_EXEC_SLIP_COEFF", 0.5),
            latency_ms=_f("QPX_EXEC_LATENCY_MS", 400.0),
            fok_depth_multiple=_f("QPX_EXEC_FOK_DEPTH_MULT", 3.0),
            adverse_kill_mult=_f("QPX_EXEC_ADVERSE_KILL", 1.0),
        )


@dataclass
class FillResult:
    filled: bool
    rejected: bool
    reason: str
    fill_price: float          # effective price paid per share (incl spread+slippage)
    shares: float
    size_usd: float
    fee_usd: float
    spread_cost_usd: float     # cost vs the mid the model saw
    slippage_cost_usd: float   # additional cost from walking depth

    @property
    def total_cost_usd(self) -> float:
        return self.fee_usd + self.spread_cost_usd + self.slippage_cost_usd


class ExecutionCostModel:
    """Simulate a FOK BUY of one side's token. Binary payout settles to $1/$0."""

    def __init__(self, params: Optional[CostParams] = None) -> None:
        self.p = params or CostParams.from_env()

    def simulate_buy(self, mid_price: float, size_usd: float,
                     book: Optional[dict] = None, adverse_move: float = 0.0) -> FillResult:
        """mid_price: the fair/mid price the model saw at decision time.
        adverse_move: signed price drift against a BUYER over the latency window
        (positive = price rose; supplied by the backtester from the implied path).
        book: optional real snapshot dict with best_ask/mid/ask_depth_usd."""
        try:
            raw_price = float(mid_price)
            size = float(size_usd)
            adverse_input = float(adverse_move)
        except (TypeError, ValueError, OverflowError):
            return FillResult(False, True, "invalid_input", 0.5, 0.0, 0.0,
                              0.0, 0.0, 0.0)
        if (not math.isfinite(raw_price) or not 0.0 < raw_price < 1.0
                or not math.isfinite(size) or size <= 0.0
                or not math.isfinite(adverse_input)):
            return FillResult(False, True, "invalid_input", 0.5, 0.0, 0.0,
                              0.0, 0.0, 0.0)
        p = min(max(raw_price, 0.001), 0.999)

        params = (
            self.p.fee_bps, self.p.assumed_half_spread,
            self.p.assumed_top_depth_usd, self.p.slippage_coeff,
            self.p.latency_ms, self.p.fok_depth_multiple,
            self.p.adverse_kill_mult,
        )
        try:
            params = tuple(float(value) for value in params)
        except (TypeError, ValueError, OverflowError):
            params = ()
        if (len(params) != 7 or any(not math.isfinite(value) or value < 0.0
                                    for value in params)
                or params[2] <= 0.0 or params[5] <= 0.0):
            return FillResult(False, True, "invalid_cost_parameters", p, 0.0,
                              0.0, 0.0, 0.0, 0.0)
        fee_bps, assumed_spread, assumed_depth, slip_coeff, _, depth_mult, kill_mult = params

        # --- spread: pay the ask, not the mid ---
        try:
            if book and book.get("best_ask") is not None:
                ask = float(book["best_ask"])
                mid = float(book.get("mid") if book.get("mid") is not None else p)
                top_depth = float(book.get("ask_depth_usd") or assumed_depth)
                if (not math.isfinite(ask) or not 0.0 < ask < 1.0
                        or not math.isfinite(mid) or not 0.0 < mid < 1.0
                        or not math.isfinite(top_depth) or top_depth <= 0.0):
                    raise ValueError("invalid book")
                half_spread = max(ask - mid, 0.0)
            else:
                half_spread = assumed_spread
                top_depth = assumed_depth
        except (AttributeError, TypeError, ValueError, OverflowError):
            return FillResult(False, True, "invalid_book", p, 0.0, 0.0,
                              0.0, 0.0, 0.0)
        top_depth = max(top_depth, 1.0)

        adverse = max(adverse_input, 0.0)   # only adverse (upward) moves hurt a buyer

        # --- FOK kill conditions: not enough depth, or price ran away past limit ---
        if size > top_depth * depth_mult:
            return FillResult(False, False, "FOK_insufficient_depth",
                              min(p + half_spread, 0.999), 0.0, size,
                              0.0, 0.0, 0.0)
        if adverse > kill_mult * max(half_spread, 1e-4):
            return FillResult(False, False, "FOK_adverse_move",
                              min(p + half_spread, 0.999), 0.0, size,
                              0.0, 0.0, 0.0)

        # --- slippage: linear impact for size beyond the top-of-book depth ---
        excess = max(size - top_depth, 0.0)
        slip = slip_coeff * (excess / top_depth) * max(half_spread, 0.005)

        fill_price = min(p + half_spread + adverse + slip, 0.999)
        shares = size / fill_price
        fee = size * fee_bps / 1e4
        spread_cost = (half_spread + adverse) * shares
        slippage_cost = slip * shares
        return FillResult(True, False, "filled", round(fill_price, 5), round(shares, 4),
                          size, round(fee, 4), round(spread_cost, 4), round(slippage_cost, 4))

    @staticmethod
    def realized_pnl(fill: FillResult, win: bool) -> float:
        """Net PnL of a settled binary position. Win -> each share pays $1; the
        spread/slippage/fee are already baked into shares & fee."""
        if not fill.filled:
            return 0.0
        payout = fill.shares * (1.0 if win else 0.0)
        return round(payout - fill.size_usd - fill.fee_usd, 4)


if __name__ == "__main__":
    m = ExecutionCostModel(CostParams())
    # buy UP at mid 0.55, $50, no real book, mild adverse drift
    f = m.simulate_buy(0.55, 50.0, adverse_move=0.004)
    print("fill:", f)
    print("net PnL if WIN :", m.realized_pnl(f, True))
    print("net PnL if LOSS:", m.realized_pnl(f, False))
    # size beyond depth -> FOK miss
    print("big order:", m.simulate_buy(0.55, 5000.0))
