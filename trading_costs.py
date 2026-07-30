"""Shared execution-cost math for Polymarket binary contracts.

The prediction, risk, execution, and settlement layers all import this module
so a displayed midpoint can never silently become an assumed executable fill.
"""
from __future__ import annotations


def taker_fee_per_share(price: float, fee_rate: float) -> float:
    """Conservative USD-equivalent taker fee for one share.

    Polymarket's fee curve is zero at the endpoints and largest near 50 cents.
    A non-positive fee rate disables the fee.  Keeping the function here avoids
    four subtly different fee calculations in the trading pipeline.
    """
    p = min(max(float(price), 0.0), 1.0)
    r = max(0.0, float(fee_rate))
    return r * p * (1.0 - p)


def fee_usd(shares: float, price: float, fee_rate: float) -> float:
    return max(0.0, float(shares)) * taker_fee_per_share(price, fee_rate)


def notional_for_total_cost(total_cost_usd: float, price: float,
                            fee_rate: float) -> float:
    """Largest share notional whose price plus taker fee fits ``total_cost_usd``.

    Position limits are capital-at-risk limits, so a fee-bearing order must
    reserve both the share purchase and its match-time fee.
    """
    budget = max(0.0, float(total_cost_usd))
    p = float(price)
    if not 0.0 < p < 1.0:
        return 0.0
    all_in_per_share = p + taker_fee_per_share(p, fee_rate)
    return budget * p / all_in_per_share if all_in_per_share > 0.0 else 0.0


def net_edge(probability: float, price: float, fee_rate: float) -> float:
    """Expected profit in dollars per share after the taker fee."""
    return float(probability) - float(price) - taker_fee_per_share(price, fee_rate)


def max_price_for_net_edge(probability: float, required_edge: float,
                           fee_rate: float) -> float | None:
    """Highest buy price that preserves ``required_edge`` after fees.

    The cost curve is monotone for the fee rates used by Polymarket.  Binary
    search is used instead of an error-prone hand-derived quadratic and remains
    well behaved if the configured fee changes.
    """
    probability = min(max(float(probability), 0.0), 1.0)
    required_edge = max(0.0, float(required_edge))
    if net_edge(probability, 0.001, fee_rate) < required_edge:
        return None
    lo, hi = 0.001, 0.999
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if net_edge(probability, mid, fee_rate) >= required_edge:
            lo = mid
        else:
            hi = mid
    return lo
