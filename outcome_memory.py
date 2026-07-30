"""
outcome_memory.py — Does the PREVIOUS market's outcome predict the next one,
BEYOND what the Polymarket price already reflects?

Tests the "look at past markets to call the running market" hypothesis in three
steps, because only the third means tradable edge:

  1. SERIAL CORRELATION  — P(up | prev up) vs P(up | prev down).
  2. ALREADY PRICED?     — does the market's decision price already shift by the
                           previous outcome? If yes, the pattern is priced in.
  3. RESIDUAL EDGE       — does adding prev-outcome to the market price improve
                           leave-one-out logloss? Positive => unpriced edge.

Reads the active-mode DB (respects BOT_MODE -> live/paper).
Run:  python outcome_memory.py
"""
from __future__ import annotations

import json
import math

from database import get_db
from edge_research import _logit, _loo_logloss


def _load_ordered() -> list[tuple[float, float]]:
    """(outcome, market_p_up) for OFFICIAL settled markets, oldest first."""
    db = get_db()
    rows = db.query(
        "SELECT m.official_outcome AS o, m.settled_et AS t, p.features_json AS fj "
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
    data = _load_ordered()
    n = len(data)
    print("=" * 66)
    print("OUTCOME MEMORY — does the previous market predict the next?")
    print("=" * 66)
    if n < 12:
        print(f"only {n} settled markets — need ~20+ to say anything. keep running.")
        return

    y = [d[0] for d in data]
    mp = [d[1] for d in data]
    base = sum(y) / n
    print(f"n={n}  base UP rate={base:.0%}")

    # 1) serial correlation
    after_up = [y[i] for i in range(1, n) if y[i - 1] == 1]
    after_dn = [y[i] for i in range(1, n) if y[i - 1] == 0]
    ru = sum(after_up) / len(after_up) if after_up else 0.0
    rd = sum(after_dn) / len(after_dn) if after_dn else 0.0
    kind = "momentum" if ru > rd else "mean-reversion" if ru < rd else "none"
    print("\n1) SERIAL CORRELATION")
    print(f"   P(up | prev UP)   = {ru:.0%}  (n={len(after_up)})")
    print(f"   P(up | prev DOWN) = {rd:.0%}  (n={len(after_dn)})")
    print(f"   lift = {ru - rd:+.0%}   ({kind})")

    # 2) already priced?
    mp_after_up = [mp[i] for i in range(1, n) if y[i - 1] == 1]
    mp_after_dn = [mp[i] for i in range(1, n) if y[i - 1] == 0]
    mu = sum(mp_after_up) / len(mp_after_up) if mp_after_up else 0.0
    md = sum(mp_after_dn) / len(mp_after_dn) if mp_after_dn else 0.0
    print("\n2) IS IT ALREADY IN THE PRICE?")
    print(f"   mean market_p_up after prev UP   = {mu:.3f}")
    print(f"   mean market_p_up after prev DOWN = {md:.3f}")
    print(f"   price already shifts {mu - md:+.3f} by previous outcome")

    # 3) residual edge: market-only vs market + prev-outcome (LOO logloss)
    X_m, X_mp, ys = [], [], []
    for i in range(1, n):
        X_m.append([_logit(mp[i])])
        X_mp.append([_logit(mp[i]), 1.0 if y[i - 1] == 1 else -1.0])
        ys.append(y[i])
    ll_m = _loo_logloss(X_m, ys, 1.0)
    ll_mp = _loo_logloss(X_mp, ys, 1.0)
    delta = ll_m - ll_mp
    verdict = "[EDGE?]" if delta > 0.003 else "noise" if abs(delta) <= 0.003 else "hurts"
    print("\n3) RESIDUAL EDGE (does prev-outcome beat the price?)")
    print(f"   market only     LOO logloss {ll_m:.4f}")
    print(f"   market + prev   LOO logloss {ll_mp:.4f}")
    print(f"   d-logloss = {delta:+.4f}   -> {verdict}")

    print("\nREAD: a big lift (step 1) that the price does NOT already reflect")
    print("(step 2 near 0) AND d-logloss > 0 (step 3) = unpriced serial")
    print("correlation = a real, buildable edge. Any one of those failing = no edge.")


if __name__ == "__main__":
    main()
