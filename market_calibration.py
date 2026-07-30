"""
market_calibration.py — Is the Polymarket PRICE itself miscalibrated?

Tests favorite-longshot bias on the 5m BTC up/down market: buckets settled
markets by the market's OWN price and compares priced probability vs realized
frequency. If favorites systematically win LESS than their price, the market
overprices favorites -> the edge is to FADE them (buy the underdog), which needs
no speed and no prediction. Uses OFFICIAL settled markets already in the DB.

Run:  python market_calibration.py     (respects BOT_MODE -> live/paper DB)
"""
from __future__ import annotations

import json
import math

from database import get_db


def _load() -> list[tuple[float, float]]:
    """(outcome, market_p_up) for OFFICIAL settled markets."""
    db = get_db()
    rows = db.query(
        "SELECT m.official_outcome AS o, p.features_json AS fj "
        "FROM markets m JOIN predictions p ON p.id = ("
        "SELECT MAX(p2.id) FROM predictions p2 WHERE p2.market_id=m.market_id) "
        "WHERE m.phase='SETTLED' AND m.settle_source='OFFICIAL' "
        "AND m.official_outcome IN ('UP','DOWN') AND p.features_json IS NOT NULL "
        "ORDER BY m.settled_et ASC")
    out = []
    for r in rows:
        try:
            f = json.loads(r["fj"])
        except (ValueError, TypeError):
            continue
        mp = f.get("market_p_up")
        if isinstance(mp, bool):
            continue
        try:
            price = float(mp)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(price) or not 0.0 <= price <= 1.0:
            continue
        out.append((1.0 if r["o"] == "UP" else 0.0, price))
    return out


def main() -> None:
    data = _load()
    n = len(data)
    print("=" * 64)
    print("MARKET CALIBRATION — is the Polymarket price itself biased?")
    print("=" * 64)
    if n < 20:
        print(f"only {n} settled markets — need ~30+ to say anything. keep running.")
        return

    y = [d[0] for d in data]
    mp = [d[1] for d in data]
    print(f"n={n}  UP rate={sum(y) / n:.0%}\n")

    # 1) full calibration curve on the UP-token price
    print("1) MARKET PRICE CALIBRATION  (bucket by market_p_up)")
    print(f"   {'bucket':<12}{'n':>4}{'avg price':>11}{'realized UP':>13}{'gap':>8}")
    edges = [0.0, 0.2, 0.35, 0.45, 0.55, 0.65, 0.8, 1.01]
    for lo, hi in zip(edges, edges[1:]):
        idx = [i for i in range(n) if lo <= mp[i] < hi]
        if not idx:
            continue
        ap = sum(mp[i] for i in idx) / len(idx)
        rr = sum(y[i] for i in idx) / len(idx)
        print(f"   {lo:.2f}-{hi:.2f} {len(idx):>4}{ap:>11.3f}{rr:>13.0%}{rr - ap:>+8.2f}")

    # 2) favorite-longshot: bet the priced favorite every market
    fav_price = [max(mp[i], 1 - mp[i]) for i in range(n)]
    fav_won = [1.0 if (mp[i] >= 0.5) == (y[i] == 1) else 0.0 for i in range(n)]
    pnl = [fav_won[i] - fav_price[i] for i in range(n)]     # buy fav @ price, win=1
    mean_ev = sum(pnl) / n
    var = sum((p - mean_ev) ** 2 for p in pnl) / (n - 1)
    se = math.sqrt(var / n)
    z = mean_ev / se if se > 0 else 0.0
    verdict = ("favorites OVERPRICED -> FADE them" if mean_ev < -0.005 else
               "favorites UNDERPRICED -> back them" if mean_ev > 0.005 else
               "fairly priced")
    print("\n2) FAVORITE-LONGSHOT BIAS  (bet the priced favorite every market)")
    print(f"   avg favorite price = {sum(fav_price) / n:.3f}   (what you'd pay)")
    print(f"   favorite win rate  = {sum(fav_won) / n:.1%}")
    print(f"   favorite EV/trade  = {mean_ev:+.3f}   ({verdict})")
    print(f"   significance   z = {z:+.1f}   "
          f"({'MEANINGFUL' if abs(z) >= 2 else 'NOT significant at this n'})")
    print(f"   underdog EV/trade  = {-mean_ev:+.3f}   (= -favorite EV, before extra costs)")

    print("\nREAD: favorite EV clearly < 0 with |z| >= 2 = tradable overpricing")
    print("(fade favorites / buy the underdog). |z| < 2 = noise at this sample —")
    print("re-run as markets accumulate.")


if __name__ == "__main__":
    main()
