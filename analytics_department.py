"""
analytics_department.py — Performance analytics for QUANTUM PRIME X.

Computes Sharpe ratio, profit factor, realized expected value, win rate broken
down by confidence / distance-to-beat / volatility regime / market regime, and
model calibration accuracy (Brier score + bucketed reliability). Joins the
predictions and settlements tables on market_id.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from database import get_db
from logger import get_logger

log = get_logger("system")

# Logged fields to correlate against the outcome. The eight engine signals plus
# the blended drivers — near-zero |corr| means that engine carries no short-
# horizon signal and is just adding variance to the ensemble.
_ATTRIB_KEYS = ("order_flow", "trade_flow", "momentum", "volatility", "rsi",
                "macd", "pm_flow", "cross_exchange", "ensemble_score",
                "bridge_p", "market_p_up")


def _finite(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(sxx * syy)
    return (sxy / denom) if denom > 1e-12 else 0.0


@dataclass
class AnalyticsReport:
    sharpe: float
    profit_factor: float
    expected_value: float
    brier_score: float
    market_brier: float | None = None     # the Polymarket mid's own Brier — the benchmark to beat
    bridge_brier: float | None = None     # our standalone Brownian-bridge Brier
    signal_correlations: dict = field(default_factory=dict)
    win_rate_by_confidence: dict = field(default_factory=dict)
    win_rate_by_distance: dict = field(default_factory=dict)
    win_rate_by_volatility: dict = field(default_factory=dict)
    win_rate_by_regime: dict = field(default_factory=dict)


class AnalyticsDepartment:
    def __init__(self) -> None:
        self.db = get_db()

    def _joined(self) -> list[dict]:
        # OFFICIAL only: legacy SIM and test rows are fabricated/synthetic and
        # must never enter the accuracy/Brier/attribution numbers.
        settlements = self.db.settled_trades(official_only=True)
        preds = self.db.query("SELECT * FROM predictions ORDER BY id ASC")
        pred_by_market: dict[str, dict] = {}
        for p in preds:
            pred_by_market[p["market_id"]] = dict(p)   # latest prediction per market
        out = []
        for s in settlements:
            row = dict(s)
            row["pred"] = pred_by_market.get(s["market_id"], {})
            out.append(row)
        return out

    @staticmethod
    def _winrate(rows: list[dict]) -> float:
        decided = [r for r in rows if r.get("result") in {"WIN", "LOSS"}]
        if not decided:
            return 0.0
        wins = sum(1 for r in decided if r["result"] == "WIN")
        return wins / len(decided)

    def report(self) -> AnalyticsReport:
        rows = self._joined()
        trade_rows = [
            r for r in rows if r.get("result") in {"WIN", "LOSS", "PUSH"}]
        pnls = [value for r in trade_rows
                if (value := _finite(r.get("pnl"))) is not None]

        # Sharpe (per-trade)
        if len(pnls) >= 2:
            mean = sum(pnls) / len(pnls)
            var = sum((x - mean) ** 2 for x in pnls) / (len(pnls) - 1)
            std = math.sqrt(var)
            sharpe = (mean / std * math.sqrt(len(pnls))) if std > 0 else 0.0
        else:
            sharpe = 0.0

        gross_win = sum(p for p in pnls if p > 0)
        gross_loss = -sum(p for p in pnls if p < 0)
        profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (
            float("inf") if gross_win > 0 else 0.0)
        ev = (sum(pnls) / len(pnls)) if pnls else 0.0

        # calibration / Brier
        brier_terms = []
        for r in rows:
            if r.get("official_outcome") not in {"UP", "DOWN"}:
                continue
            pred = r.get("pred") or {}
            p_up = _finite(pred.get("p_up"))
            if p_up is None or not 0.0 <= p_up <= 1.0:
                continue
            actual_up = 1.0 if r["official_outcome"] == "UP" else 0.0
            brier_terms.append((p_up - actual_up) ** 2)
        brier = (sum(brier_terms) / len(brier_terms)) if brier_terms else 0.0
        market_brier, bridge_brier = self._benchmark_briers(rows)

        return AnalyticsReport(
            sharpe=round(sharpe, 3),
            profit_factor=round(profit_factor, 3) if profit_factor != float("inf") else profit_factor,
            expected_value=round(ev, 3),
            brier_score=round(brier, 4),
            market_brier=market_brier,
            bridge_brier=bridge_brier,
            signal_correlations=self._signal_attribution(rows),
            win_rate_by_confidence=self._bucket_conf(rows),
            win_rate_by_distance=self._bucket_distance(rows),
            win_rate_by_volatility=self._bucket_vol(rows),
            win_rate_by_regime=self._bucket_regime(rows),
        )

    # -- model vs market vs bridge ------------------------------------------
    def _benchmark_briers(self, rows: list[dict]) -> tuple[float | None, float | None]:
        """Brier of the Polymarket mid and of our standalone bridge on the SAME
        settled markets — the bars the calibrated model must beat. Only available
        for markets logged after decision-input logging was expanded."""
        market_t, bridge_t = [], []
        for r in rows:
            if r.get("official_outcome") not in {"UP", "DOWN"}:
                continue
            feats = self._feats(r)
            if not feats:
                continue
            y = 1.0 if r["official_outcome"] == "UP" else 0.0
            mp, bp = _finite(feats.get("market_p_up")), _finite(feats.get("bridge_p"))
            if mp is not None and 0.0 <= mp <= 1.0:
                market_t.append((mp - y) ** 2)
            if bp is not None and 0.0 <= bp <= 1.0:
                bridge_t.append((bp - y) ** 2)
        mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
        return mean(market_t), mean(bridge_t)

    def _signal_attribution(self, rows: list[dict]) -> dict:
        """Pearson correlation of each logged signal with the UP outcome (1/0).
        |corr| near 0 = the engine adds noise, not signal."""
        series: dict[str, list[tuple[float, float]]] = {}
        for r in rows:
            if r.get("official_outcome") not in {"UP", "DOWN"}:
                continue
            feats = self._feats(r)
            if not feats:
                continue
            y = 1.0 if r["official_outcome"] == "UP" else 0.0
            for k in _ATTRIB_KEYS:
                value = _finite(feats.get(k))
                if value is not None:
                    series.setdefault(k, []).append((value, y))
        out = {}
        for k, pairs in series.items():
            if len(pairs) >= 10:   # too few to mean anything below this
                out[k] = round(_pearson([a for a, _ in pairs], [b for _, b in pairs]), 3)
        return out

    @staticmethod
    def _feats(row: dict) -> dict:
        raw = (row.get("pred") or {}).get("features_json")
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return {}

    # -- attribution buckets -------------------------------------------------
    def _bucket_conf(self, rows: list[dict]) -> dict:
        buckets = {"<55%": [], "55-65%": [], "65-75%": [], ">75%": []}
        for r in rows:
            c = _finite((r.get("pred") or {}).get("confidence"))
            if c is None:
                continue
            key = ("<55%" if c < 0.55 else "55-65%" if c < 0.65
                   else "65-75%" if c < 0.75 else ">75%")
            buckets[key].append(r)
        return {
            k: round(self._winrate(v), 3) for k, v in buckets.items()
            if any(r.get("result") in {"WIN", "LOSS"} for r in v)
        }

    def _bucket_distance(self, rows: list[dict]) -> dict:
        buckets = {"near (<$5)": [], "mid ($5-25)": [], "far (>$25)": []}
        for r in rows:
            d = _finite((r.get("pred") or {}).get("distance"))
            if d is None:
                continue
            ad = abs(d)
            key = "near (<$5)" if ad < 5 else "mid ($5-25)" if ad < 25 else "far (>$25)"
            buckets[key].append(r)
        return {
            k: round(self._winrate(v), 3) for k, v in buckets.items()
            if any(r.get("result") in {"WIN", "LOSS"} for r in v)
        }

    def _bucket_vol(self, rows: list[dict]) -> dict:
        buckets = {"low": [], "normal": [], "high": []}
        for r in rows:
            feats = self._feats(r)
            # new rows log raw per-second vol as "sigma"; legacy rows stored it as
            # "volatility" (which now holds the signed vol SCORE, range -1..1, so
            # only trust it as sigma when it's in the raw-vol range).
            sigma = _finite(feats.get("sigma"))
            if sigma is None:
                value = _finite(feats.get("volatility"))
                sigma = value if value is not None and abs(value) < 0.01 else None
            if sigma is None:
                continue
            key = "low" if sigma < 0.0002 else "normal" if sigma < 0.0006 else "high"
            buckets[key].append(r)
        return {
            k: round(self._winrate(v), 3) for k, v in buckets.items()
            if any(r.get("result") in {"WIN", "LOSS"} for r in v)
        }

    def _bucket_regime(self, rows: list[dict]) -> dict:
        buckets = {"trending": [], "choppy": []}
        for r in rows:
            score = _finite(self._feats(r).get("ensemble_score"))
            if score is None:
                continue
            key = "trending" if abs(score) > 0.4 else "choppy"
            buckets[key].append(r)
        return {
            k: round(self._winrate(v), 3) for k, v in buckets.items()
            if any(r.get("result") in {"WIN", "LOSS"} for r in v)
        }


if __name__ == "__main__":
    rep = AnalyticsDepartment().report()
    print("Sharpe:", rep.sharpe, "| PF:", rep.profit_factor,
          "| EV:", rep.expected_value, "| Brier:", rep.brier_score)
    print("Brier  model:", rep.brier_score,
          "| market:", rep.market_brier, "| bridge:", rep.bridge_brier,
          "  (lower=better; beat 'market' to have edge)")
    print("signal corr w/ outcome:", rep.signal_correlations)
    print("by confidence:", rep.win_rate_by_confidence)
