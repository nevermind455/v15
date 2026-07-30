"""
maker_sim.py — Would MAKER execution beat TAKER, AFTER adverse selection?

Paper fills at the mid (+37%); live crosses to the ask (-15%). The prize is the
spread. But a resting maker BUY only fills when a taker crosses down to you —
often because the market moved AGAINST your side (adverse selection: you fill on
the losers, miss on the winners). This replays the per-tick PM price
(prediction_samples) to measure, for resting BUY limits at (mid - delta) on the
bot's chosen side:

    fill rate | win rate CONDITIONAL on filling | maker EV/posted vs taker EV

If win|fill sits well below the unconditional win rate, adverse selection is
eating the spread. Maker is worth building only if EV/posted clearly beats taker.

Approximations (it's a probe, not a backtest): mid = median-tick chosen-side
price; fill = a later tick reaches your limit; taker ask = mid + SPREAD. Reads
the active-mode DB (BOT_MODE). Run:  python maker_sim.py [spread]
"""
from __future__ import annotations

import json
import argparse
import math
from collections import defaultdict

from database import get_db

def _load() -> dict:
    db = get_db()
    rows = db.query(
        "SELECT m.market_id AS id, m.official_outcome AS o, "
        "COALESCE(m.side, m.prediction) AS side, s.ts_et AS t, s.features_json AS fj "
        "FROM markets m JOIN prediction_samples s ON s.market_id = m.market_id "
        "WHERE m.phase='SETTLED' AND m.settle_source='OFFICIAL' "
        "AND m.official_outcome IN ('UP','DOWN') "
        "AND COALESCE(m.side, m.prediction) IN ('UP','DOWN') "
        "AND s.features_json IS NOT NULL ORDER BY m.market_id, s.ts_et")
    mk: dict = defaultdict(lambda: {"o": None, "side": None, "px": []})
    for r in rows:
        try:
            f = json.loads(r["fj"])
        except (ValueError, TypeError):
            continue
        pu = f.get("market_p_up")
        if (not isinstance(pu, (int, float)) or isinstance(pu, bool)
                or not math.isfinite(float(pu)) or not 0.0 < float(pu) < 1.0):
            continue
        d = mk[r["id"]]
        d["o"], d["side"] = r["o"], r["side"]
        # chosen-side token price (buy THAT token); ordered by ts_et = chronological
        d["px"].append(float(pu) if r["side"] == "UP" else 1.0 - float(pu))
    return mk


def _maker_fill(prices: list[float], delta: float) -> tuple[bool, float]:
    """Return whether a strictly later tick reaches the posted maker limit."""
    mid = len(prices) // 2
    limit = prices[mid] - delta
    return any(price <= limit for price in prices[mid + 1:]), limit


def _default_spread() -> float:
    """Take the half-spread from the execution model rather than hardcoding it.

    These two files disagreeing is not a cosmetic problem: the spread IS the
    quantity under test, and a larger assumption flatters maker by making the
    taker baseline worse.
    """
    from execution_model import CostParams
    return float(CostParams.from_env().assumed_half_spread)


def main(spread: float | None = None) -> None:
    spread = _default_spread() if spread is None else spread
    spread = float(spread)
    if not math.isfinite(spread) or not 0.0 <= spread < 1.0:
        raise ValueError("spread must be finite and in [0,1)")
    mk = _load()
    markets = [d for d in mk.values() if len(d["px"]) >= 5]
    n = len(markets)
    print("=" * 60)
    print("MAKER vs TAKER SIMULATION (adverse-selection test)")
    print("=" * 60)
    if n < 20:
        print(f"only {n} settled markets with tick series — keep running.")
        return

    prep = [(1.0 if d["side"] == d["o"] else 0.0, d["px"]) for d in markets]
    base_win = sum(w for w, _ in prep) / n
    print(f"n={n} markets   unconditional win rate = {base_win:.0%}   spread={spread}\n")

    # taker baseline: buy at ask = decision mid + SPREAD, always fills
    tk = sum(won - min(px[len(px) // 2] + spread, 0.99) for won, px in prep) / n
    print(f"TAKER  (cross spread, ask=mid+{spread}):  EV/trade = {tk:+.3f}\n")

    print("MAKER  (rest BUY at mid - delta on chosen side):")
    print(f"  {'delta':>6}{'fill%':>8}{'win|fill':>10}{'EV/filled':>11}{'EV/posted':>11}")
    for delta in (0.0, 0.01, 0.02, 0.03, 0.05):
        fills = 0
        wins_f = 0.0
        pnl_f = 0.0
        for won, px in prep:
            filled, limit = _maker_fill(px, delta)
            if filled:
                fills += 1
                wins_f += won
                pnl_f += won - limit
        if fills:
            print(f"  {delta:>6.2f}{fills / n * 100:>7.0f}%{wins_f / fills:>10.0%}"
                  f"{pnl_f / fills:>+11.3f}{pnl_f / n:>+11.3f}")
        else:
            print(f"  {delta:>6.2f}{0:>7}%      (no fills)")

    print("\nREAD: EV/posted is the honest maker number (missed winners count as 0).")
    print("If win|fill sits well below the unconditional rate, adverse selection is")
    print("eating the spread. Build maker only if EV/posted clearly beats taker EV.")
    print("\nKNOWN BIASES — this is a probe, not a backtest:")
    print("  OVERSTATES maker: a tick touching your limit is treated as a fill.")
    print("    Real resting orders sit in a queue; a touch-and-bounce fills the")
    print("    front of it, not you. True fill rate is lower than shown.")
    print("  UNDERSTATES maker: a miss scores 0, but a real implementation would")
    print("    cross to taker near the deadline. The strategy worth costing is")
    print("    maker-with-taker-fallback, which is strictly better than this.")
    print("  MISPLACES the post: the posting moment is the median tick of the")
    print("    series, not the configured decision point — and early entry moves")
    print("    that decision earlier still.")
    print("  The two biases push opposite ways, so treat a NARROW margin either")
    print("  way as no verdict at all. Only a wide gap survives these.")


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare maker and taker execution on recorded markets")
    parser.add_argument("spread", nargs="?", type=float, default=None,
                        help="assumed taker half-spread in [0,1) "
                             "(default: execution_model's assumed_half_spread)")
    args = parser.parse_args()
    if args.spread is not None and (
            not math.isfinite(args.spread) or not 0.0 <= args.spread < 1.0):
        parser.error("spread must be finite and in [0,1)")
    main(args.spread)


if __name__ == "__main__":
    _main()
