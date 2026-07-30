"""
walkforward.py — Walk-forward backtester for QUANTUM PRIME X.

Answers the only question that matters: does the strategy make money on REAL,
out-of-sample data after execution costs? Not raw accuracy.

Design (leakage-safe):
  * Records are sorted chronologically (by expiry). For each fold the model is
    FIT only on past data and EVALUATED only on strictly-future data:
        [ ...... train ...... | calib | test ]  -> walk forward by one test block
    The test block is never seen during fitting. Train fits the signal-model
    weights; calib fits the probability calibration; test is scored cold.
  * The fold reuses the SAME math as production (`quant_department` fitters), so
    the backtest reflects the live model, not a parallel reimplementation.
  * Each test market is turned into a realistic fill via `execution_model`
    (spread, slippage, latency, FOK misses) and marked to its OFFICIAL outcome.
  * Headline metric: realized NET edge after costs = Σ net_pnl / Σ size risked.
    Reported alongside the GROSS (mid-price, costless) edge so the cost drag is
    explicit, and grouped by volatility regime, time of day, liquidity, and
    seconds-remaining at entry.

Only OFFICIAL, fully-logged markets are used (see historical_dataset); legacy
SIM/TEST rows are quarantined. With too little real data the engine reports
exactly how many more outcomes it needs rather than printing a fake number.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime

from config import ET, get_config
from dataset_builder import DatasetBuilder
from execution_model import CostParams, ExecutionCostModel
from historical_dataset import SIGNAL_KEYS, MarketRecord, load_book_snapshots, load_records
from logger import get_logger
from quant_department import _Calibrator, _logit, _SignalModel, _sigmoid

log = get_logger("system")


def _i(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _f(key: str, default: float) -> float:
    try:
        value = float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


@dataclass
class WFConfig:
    min_train: int = _i("QPX_WF_MIN_TRAIN", 60)   # records before the first fold
    calib_size: int = _i("QPX_WF_CALIB", 20)      # calibration window (just before test)
    test_size: int = _i("QPX_WF_TEST", 20)        # markets scored per fold
    notional_usd: float = _f("QPX_WF_NOTIONAL", 50.0)


@dataclass
class TradeOutcome:
    market_id: str
    traded: bool
    filled: bool
    reason: str
    side: str
    p_up: float
    entry_mid: float            # implied price of the traded side at decision
    ev: float
    win: bool
    net_pnl: float
    gross_pnl: float            # costless (mid-price) PnL — for cost-drag attribution
    size_usd: float
    cost_usd: float
    # grouping axes
    vol_regime: str = "?"
    tod_bucket: str = "?"
    liq_bucket: str = "?"
    secs_bucket: str = "?"


# ---------------------------------------------------------------- scoring (mirrors predict())
def _ensemble_and_coherence(signals: dict, weights: dict) -> tuple[float, float]:
    terms = [(weights.get(k, 0.0), float(signals.get(k, 0.0))) for k in SIGNAL_KEYS]
    net = sum(w * s for w, s in terms)
    gross = sum(w * abs(s) for w, s in terms)
    coh = (abs(net) / gross) if gross > 1e-9 else 0.0
    return max(-1.0, min(1.0, net)), coh


def _raw_p(rec: MarketRecord, model_w, q) -> float:
    """Pre-calibration P(UP), exactly as quant_department.predict() computes it,
    using fold-fitted params (model_w) — or the market-anchored prior fallback."""
    bridge_p = min(max(rec.bridge_p, 0.02), 0.98)
    market_p = min(max(rec.market_p_up, 0.02), 0.98)
    if model_w is not None:
        xr = [float(rec.signals.get(k, 0.0)) for k in SIGNAL_KEYS]
        xr += [_logit(bridge_p), _logit(market_p)]
        d = len(xr)
        z = model_w[d] + sum(model_w[j] * xr[j] for j in range(d))
        return min(max(_sigmoid(z), 0.02), 0.98)
    wm = q.market_blend_weight
    prior_logit = wm * _logit(market_p) + (1 - wm) * _logit(bridge_p)
    score, coh = _ensemble_and_coherence(rec.signals, q.weights)
    return min(max(_sigmoid(prior_logit + q.tilt_k * score * coh), 0.02), 0.98)


def _design(records: list[MarketRecord]) -> tuple[list[list[float]], list[float]]:
    X, Y = [], []
    for r in records:
        if not r.has_full_features:
            continue
        bp, mp = min(max(r.bridge_p, 0.02), 0.98), min(max(r.market_p_up, 0.02), 0.98)
        xr = [float(r.signals[k]) for k in SIGNAL_KEYS] + [_logit(bp), _logit(mp)]
        X.append(xr)
        Y.append(float(r.outcome_up))
    return X, Y


# ---------------------------------------------------------------- grouping helpers
def _vol_regime(sigma) -> str:
    if sigma is None:
        return "unknown"
    return "low" if sigma < 0.0002 else "normal" if sigma < 0.0006 else "high"


def _tod_bucket(expiry_et: str) -> str:
    try:
        dt = datetime.fromisoformat(expiry_et)
        h = (dt if dt.tzinfo else dt.replace(tzinfo=ET)).astimezone(ET).hour
    except (ValueError, TypeError):
        return "unknown"
    if 0 <= h < 8:
        return "00-08 ET (Asia)"
    if 8 <= h < 16:
        return "08-16 ET (EU/US-am)"
    return "16-24 ET (US-pm)"


def _secs_bucket(secs) -> str:
    if secs is None:
        return "unknown"
    if secs >= 180:
        return ">=180s"
    if secs >= 90:
        return "90-180s"
    if secs >= 45:
        return "45-90s"
    return "<45s"


def _liq_bucket(depth_usd) -> str:
    if depth_usd is None:
        return "unknown"
    if depth_usd < 200:
        return "thin (<$200)"
    if depth_usd < 1000:
        return "mid ($200-1k)"
    return "deep (>$1k)"


def _book_for(rec: MarketRecord, side: str) -> dict | None:
    """Latest real book snapshot available no later than the decision."""
    snaps = [s for s in load_book_snapshots(rec.market_id) if s.get("side") == side]
    if not snaps or rec.seconds_remaining is None:
        return None
    return DatasetBuilder._nearest_book(
        {(rec.market_id, side): snaps}, rec.market_id, side,
        float(rec.seconds_remaining), rec.decision_ts_et)


# ---------------------------------------------------------------- engine
def _make_folds(records: list, cfg: WFConfig) -> list[tuple[list, list, list]]:
    """Expanding walk-forward folds: [..train.. | calib | test], stepping by one
    test block. Train+calib are always STRICTLY before test (no leakage)."""
    if cfg.min_train < 1 or cfg.calib_size < 0 or cfg.test_size < 1:
        raise ValueError(
            "walk-forward sizes require min_train>=1, calib_size>=0, test_size>=1")
    folds = []
    pos = cfg.min_train
    n = len(records)
    while pos + cfg.calib_size + cfg.test_size <= n:
        train = records[:pos]
        calib = records[pos:pos + cfg.calib_size]
        test = records[pos + cfg.calib_size: pos + cfg.calib_size + cfg.test_size]
        folds.append((train, calib, test))
        pos += cfg.test_size
    return folds


def run_walkforward(cfg: WFConfig | None = None, params: CostParams | None = None):
    cfg = cfg or WFConfig()
    if not math.isfinite(float(cfg.notional_usd)) or cfg.notional_usd <= 0.0:
        raise ValueError("walk-forward notional_usd must be finite and positive")
    q = get_config().quant
    exec_model = ExecutionCostModel(params)
    records = load_records(official_only=True, require_features=True)
    n = len(records)
    need = cfg.min_train + cfg.calib_size + cfg.test_size

    folds = _make_folds(records, cfg)

    trades: list[TradeOutcome] = []
    if not folds:
        return {"insufficient": True, "have": n, "need": need, "trades": trades}

    for train, calib, test in folds:
        # --- fit signal model on train (if enough), else None -> prior fallback ---
        model_w = None
        Xtr, Ytr = _design(train)
        if len(Xtr) >= q.signal_model_min_samples:
            model_w = _SignalModel._fit_logistic(Xtr, Ytr, q.signal_model_l2)
        # --- fit calibration on calib (raw p vs outcome), else identity ---
        a, b = 1.0, 0.0
        if len(calib) >= q.calib_min_samples:
            pairs = [(_raw_p(r, model_w, q), float(r.outcome_up)) for r in calib]
            a, b = _Calibrator._fit_platt(pairs, q.calib_half_life)
        # --- score + simulate the test block ---
        for r in test:
            trades.append(_simulate(r, model_w, a, b, q, cfg, exec_model))

    return {"insufficient": False, "have": n, "folds": len(folds),
            "trades": trades, "report": _aggregate(trades, cfg)}


def _simulate(r, model_w, a, b, q, cfg, exec_model) -> TradeOutcome:
    raw = _raw_p(r, model_w, q)
    p_up = min(max(_sigmoid(a * _logit(raw) + b), 0.02), 0.98)
    pm_up = min(max(r.market_p_up, 0.02), 0.98)
    pm_dn = 1 - pm_up
    ev_up, ev_dn = p_up - pm_up, (1 - p_up) - pm_dn
    side = "UP" if p_up >= 0.5 else "DOWN"
    ev = ev_up if side == "UP" else ev_dn
    entry_mid = pm_up if side == "UP" else pm_dn
    groups = dict(vol_regime=_vol_regime(r.sigma), tod_bucket=_tod_bucket(r.expiry_et),
                  secs_bucket=_secs_bucket(r.seconds_remaining))

    # gate: only trade when the edge clears the live threshold
    if ev < q.min_edge:
        return TradeOutcome(r.market_id, False, False, "below_min_edge", side, p_up,
                            entry_mid, ev, False, 0.0, 0.0, 0.0, 0.0,
                            liq_bucket="n/a", **groups)

    book = _book_for(r, side)
    depth = (book or {}).get("ask_depth_usd")
    fill = exec_model.simulate_buy(entry_mid, cfg.notional_usd, book=book, adverse_move=0.0)
    win = (side == "UP" and r.outcome_up == 1) or (side == "DOWN" and r.outcome_up == 0)
    net = exec_model.realized_pnl(fill, win)
    # gross: same outcome at the mid with zero costs (cost-drag baseline)
    gross_shares = cfg.notional_usd / max(entry_mid, 1e-6)
    gross = round(gross_shares * (1.0 if win else 0.0) - cfg.notional_usd, 4)
    return TradeOutcome(
        r.market_id, True, fill.filled, fill.reason, side, p_up, entry_mid, ev, win,
        net if fill.filled else 0.0, gross if fill.filled else 0.0,
        cfg.notional_usd if fill.filled else 0.0,
        fill.total_cost_usd if fill.filled else 0.0,
        liq_bucket=_liq_bucket(depth), **groups)


# ---------------------------------------------------------------- aggregation
def _edge(ts: list[TradeOutcome]) -> dict:
    filled = [t for t in ts if t.filled]
    risked = sum(t.size_usd for t in filled)
    net = sum(t.net_pnl for t in filled)
    gross = sum(t.gross_pnl for t in filled)
    wins = sum(1 for t in filled if t.win)
    rets = [t.net_pnl / t.size_usd for t in filled if t.size_usd > 0]
    sharpe = 0.0
    if len(rets) >= 2:
        mu = sum(rets) / len(rets)
        sd = math.sqrt(sum((x - mu) ** 2 for x in rets) / (len(rets) - 1))
        sharpe = (mu / sd * math.sqrt(len(rets))) if sd > 0 else 0.0
    return {
        "attempts": len(ts), "filled": len(filled),
        "fill_rate": round(len(filled) / len(ts), 3) if ts else 0.0,
        "hit_rate": round(wins / len(filled), 3) if filled else 0.0,
        "net_edge": round(net / risked, 4) if risked else 0.0,
        "gross_edge": round(gross / risked, 4) if risked else 0.0,
        "net_pnl": round(net, 2), "risked": round(risked, 2), "sharpe": round(sharpe, 3),
    }


def _aggregate(trades: list[TradeOutcome], cfg: WFConfig) -> dict:
    traded = [t for t in trades if t.traded]
    report = {"overall": _edge(traded), "by": {}}
    for axis in ("vol_regime", "tod_bucket", "liq_bucket", "secs_bucket"):
        groups: dict[str, list[TradeOutcome]] = {}
        for t in traded:
            groups.setdefault(getattr(t, axis), []).append(t)
        report["by"][axis] = {k: _edge(v) for k, v in sorted(groups.items())}
    return report


def _print_report(res: dict) -> None:
    if res.get("insufficient"):
        print(f"\nINSUFFICIENT REAL DATA for walk-forward: have {res['have']} "
              f"fully-logged OFFICIAL markets, need >= {res['need']} "
              f"(min_train + calib + test). The engine is ready; it will produce "
              f"results as the bot accumulates real settled markets.")
        return
    o = res["report"]["overall"]
    print(f"\n=== WALK-FORWARD ({res['folds']} folds, {res['have']} markets) ===")
    print(f"  attempts={o['attempts']} filled={o['filled']} fill_rate={o['fill_rate']:.0%}")
    print(f"  hit_rate={o['hit_rate']:.1%}  sharpe={o['sharpe']}")
    print(f"  GROSS edge (mid, costless): {o['gross_edge']:+.4f} per $1 risked")
    print(f"  NET   edge (after costs)  : {o['net_edge']:+.4f} per $1 risked   <-- headline")
    print(f"  net PnL ${o['net_pnl']} on ${o['risked']} risked")
    print(f"  cost drag: {o['gross_edge'] - o['net_edge']:+.4f} per $1")
    for axis, groups in res["report"]["by"].items():
        print(f"\n  -- by {axis} --")
        for k, e in groups.items():
            print(f"    {k:<22} n={e['filled']:<3} net_edge={e['net_edge']:+.4f} "
                  f"hit={e['hit_rate']:.0%} pnl=${e['net_pnl']}")


if __name__ == "__main__":
    _print_report(run_walkforward())
