"""
edge_research.py — Does QPX have any edge OVER THE MARKET on 5m BTC up/down?

The right question is NOT "does signal X predict the outcome" — the Polymarket
price already predicts it, so a signal can look predictive while carrying zero
tradable edge. The right question is:

    "Does signal X predict the outcome BEYOND what the market price implies?"

Edge lives only in the residual. So the benchmark here is a model that uses ONLY
logit(market_p); a signal earns its keep only if ADDING it improves out-of-sample
log-loss over that market-only benchmark. Leave-one-out CV keeps the tiny-sample
estimate honest (no in-sample overfit credit).

Inputs: OFFICIAL, fully-logged settled markets
    (markets.settle_source='OFFICIAL' AND markets.p_raw IS NOT NULL),
joined to their logged feature vector (predictions.features_json).

This is the diagnostic that tells you WHERE to look for edge (which signal,
which time-to-expiry bucket). walkforward.py then gives the costed P&L verdict
once ~100 markets exist. Until then this is descriptive — read it for direction,
not for a go/no-go.

Run:  python edge_research.py
"""
from __future__ import annotations

import json
import math

from database import get_db
from logger import get_logger

log = get_logger("system")

# Logged engine signals to test for incremental edge (keys in features_json).
SIGNALS = ("order_flow", "trade_flow", "momentum", "volatility", "rsi",
           "macd", "pm_flow", "cross_exchange", "ensemble_score", "coherence")


def _finite(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    if x < -60:
        return 0.0
    if x > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def _fit_logreg(X: list[list[float]], y: list[float], l2: float = 1.0,
                iters: int = 1500, lr: float = 0.1) -> list[float]:
    """L2-regularized logistic regression by batch GD. Returns weights with the
    bias as the LAST element. L2 is not applied to the bias."""
    n = len(X)
    d = len(X[0]) if X else 0
    w = [0.0] * (d + 1)
    for _ in range(iters):
        g = [0.0] * (d + 1)
        for xr, yi in zip(X, y):
            z = w[d] + sum(w[j] * xr[j] for j in range(d))
            err = _sigmoid(z) - yi
            for j in range(d):
                g[j] += err * xr[j]
            g[d] += err
        for j in range(d):
            w[j] -= lr * (g[j] / n + l2 * w[j] / n)
        w[d] -= lr * g[d] / n
    return w


def _predict(w: list[float], xr: list[float]) -> float:
    d = len(xr)
    return _sigmoid(w[d] + sum(w[j] * xr[j] for j in range(d)))


def _logloss(y: list[float], p: list[float]) -> float:
    eps = 1e-12
    return -sum(yi * math.log(pi + eps) + (1 - yi) * math.log(1 - pi + eps)
               for yi, pi in zip(y, p)) / len(y)


def _brier(y: list[float], p: list[float]) -> float:
    return sum((pi - yi) ** 2 for yi, pi in zip(y, p)) / len(y)


def _loo_logloss(X: list[list[float]], y: list[float], l2: float) -> float:
    """Leave-one-out CV log-loss — each point is predicted by a model fit on the
    other n-1. Honest out-of-sample estimate for small samples."""
    n = len(y)
    preds = []
    for i in range(n):
        Xtr = [X[j] for j in range(n) if j != i]
        ytr = [y[j] for j in range(n) if j != i]
        if len(set(ytr)) < 2:        # degenerate fold (all one class) -> base rate
            preds.append(sum(ytr) / len(ytr) if ytr else 0.5)
            continue
        w = _fit_logreg(Xtr, ytr, l2=l2)
        preds.append(_predict(w, X[i]))
    return _logloss(y, preds)


_SOURCE_QUERIES = {
    "predictions": (
        "SELECT m.official_outcome AS o, m.settled_et AS t, "
        "p.features_json AS fj FROM markets m JOIN predictions p ON p.id = ("
        "SELECT MAX(p2.id) FROM predictions p2 WHERE p2.market_id=m.market_id) "
        "WHERE m.phase='SETTLED' AND m.settle_source='OFFICIAL' "
        "AND m.official_outcome IN ('UP','DOWN') AND m.p_raw IS NOT NULL "
        "AND p.features_json IS NOT NULL ORDER BY m.settled_et ASC"),
    "prediction_samples": (
        "SELECT m.official_outcome AS o, m.settled_et AS t, "
        "p.features_json AS fj FROM markets m JOIN prediction_samples p "
        "ON p.market_id = m.market_id WHERE m.phase='SETTLED' "
        "AND m.settle_source='OFFICIAL' "
        "AND m.official_outcome IN ('UP','DOWN') AND m.p_raw IS NOT NULL "
        "AND p.features_json IS NOT NULL ORDER BY m.settled_et ASC"),
}


def _load(table: str = "predictions") -> list[dict]:
    """Load (outcome, features) rows for OFFICIAL fully-logged markets.

    `predictions` = the single acted-on decision per market (independent
    outcomes — use for the signal/benchmark logistic fits). `prediction_samples`
    = one row per poll tick (use for time-to-expiry segmentation; rows from the
    same market share an outcome, so it's descriptive, not for the LOO fits).
    """
    if table not in _SOURCE_QUERIES:
        raise ValueError(f"unsupported research source table: {table}")
    db = get_db()
    rows = db.query(_SOURCE_QUERIES[table])
    out = []
    for r in rows:
        try:
            f = json.loads(r["fj"])
        except (ValueError, TypeError):
            continue
        mp = _finite(f.get("market_p_up"))
        if mp is None or not 0.0 <= mp <= 1.0:
            continue
        bridge = _finite(f.get("bridge_p"))
        out.append({
            "y": 1.0 if r["o"] == "UP" else 0.0,
            "market_logit": _logit(mp),
            "market_p": mp,
            "bridge_p": bridge,
            "secs": _finite(f.get("seconds_remaining")),
            "signals": {k: _finite(f.get(k)) for k in SIGNALS},
        })
    return out


def report() -> None:
    data = _load()
    n = len(data)
    print("=" * 70)
    print("EDGE RESEARCH - incremental predictive power OVER the market price")
    print("=" * 70)
    if n < 8:
        print(f"Only {n} OFFICIAL fully-logged markets — need ~8 to even describe, "
              f"~100 for a verdict (run walkforward.py then). Keep the bot running.")
        return

    y = [d["y"] for d in data]
    up_rate = sum(y) / n
    mk = [[d["market_logit"]] for d in data]

    # Benchmarks (raw probabilities, no fitting): how good is the market alone?
    market_p = [d["market_p"] for d in data]
    bridge_p = [d["bridge_p"] if d["bridge_p"] is not None else d["market_p"]
                for d in data]
    print(f"n={n}  UP rate={up_rate:.0%}")
    print("\nRAW probability quality (lower=better):")
    print(f"  market price    logloss {_logloss(y, market_p):.4f}   brier {_brier(y, market_p):.4f}")
    print(f"  bridge model    logloss {_logloss(y, bridge_p):.4f}   brier {_brier(y, bridge_p):.4f}")
    base = [up_rate] * n
    print(f"  base rate       logloss {_logloss(y, base):.4f}   brier {_brier(y, base):.4f}")

    # The benchmark to BEAT: a fitted market-only logistic (recalibrated market).
    l2 = 1.0
    market_only = _loo_logloss(mk, y, l2)
    print(f"\nBENCHMARK  market-only (recalibrated, LOO)  logloss {market_only:.4f}")
    print("\nINCREMENTAL EDGE per signal  (market + signal, LOO logloss):")
    print("  (d-logloss > 0 means the signal IMPROVES on the market alone)")
    print(f"  {'signal':<14} {'d-logloss':>10} {'n':>5}   verdict")
    results = []
    for s in SIGNALS:
        # Test each signal on the rows that HAVE it (skip nulls per-row instead of
        # dropping the whole signal), against a market-only benchmark refit on the
        # SAME rows so the delta is apples-to-apples.
        Xs, Xm, ys = [], [], []
        for d in data:
            v = d["signals"].get(s)
            if v is None:
                continue
            Xs.append([d["market_logit"], float(v)])
            Xm.append([d["market_logit"]])
            ys.append(d["y"])
        if len(ys) < 20 or len(set(ys)) < 2:
            continue
        mkt_only = _loo_logloss(Xm, ys, l2)   # matched-rows benchmark
        ll = _loo_logloss(Xs, ys, l2)
        delta = mkt_only - ll                 # positive = signal IMPROVES on market
        results.append((s, delta, len(ys)))
    for s, delta, ns in sorted(results, key=lambda kv: -kv[1]):
        verdict = ("[edge?]" if delta > 0.003 else
                   "noise" if abs(delta) <= 0.003 else "hurts")
        print(f"  {s:<14} {delta:>+10.4f} {ns:>5}   {verdict}")

    # All signals together vs market-only (does the ensemble add anything?).
    Xall, yall = [], []
    for d in data:
        vals = [d["signals"].get(s) for s in SIGNALS]
        if any(v is None for v in vals):
            continue
        Xall.append([d["market_logit"]] + [float(v) for v in vals])
        yall.append(d["y"])
    if len(yall) >= 20 and len(set(yall)) >= 2:
        mkt_all = _loo_logloss([[r[0]] for r in Xall], yall, l2)
        all_ll = _loo_logloss(Xall, yall, l2=2.0)
        print(f"\n  market + ALL signals (LOO, n={len(yall)})  logloss {all_ll:.4f}  "
              f"d vs market {mkt_all - all_ll:+.4f}")

    # Time-to-expiry segmentation — is edge concentrated near expiry (the
    # structural latency hypothesis)? Uses the multi-slice prediction_samples
    # (one row per poll tick) so each market spreads across ALL buckets; falls
    # back to the single decision row per market if no ticks are logged yet.
    slices = _load("prediction_samples")
    seg = slices or data
    src = (f"{len(slices)} per-tick samples across {n} markets" if slices
           else "decision-only — run the bot to log per-tick samples")
    print(f"\nBY TIME-TO-EXPIRY  (market brier per bucket; source: {src}):")
    buckets = {"<60s": [], "60-120s": [], "120-240s": [], ">240s": []}
    for d in seg:
        s = d["secs"]
        if s is None:
            continue
        key = ("<60s" if s < 60 else "60-120s" if s < 120
               else "120-240s" if s < 240 else ">240s")
        buckets[key].append(d)
    for k, ds in buckets.items():
        if not ds:
            continue
        yy = [d["y"] for d in ds]
        mm = [d["market_p"] for d in ds]
        print(f"  {k:<10} n={len(ds):<3} market brier {_brier(yy, mm):.4f}  "
              f"UP {sum(yy)/len(yy):.0%}")

    print("\nNOTE: leave-one-out on a small sample is directional, not conclusive.")
    print("A signal with consistent +d-logloss as n grows is a real edge candidate;")
    print("run walkforward.py once ~100 markets exist for the costed P&L verdict.")


if __name__ == "__main__":
    report()
