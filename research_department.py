"""
research_department.py — Backtesting & strategy validation for QUANTUM PRIME X.

Provides a self-contained harness to evaluate the core signal (Brownian-bridge
baseline tilted by momentum + order/trade flow proxies) over a price series:

    * historical database analysis (historical_market_data) or synthetic series
    * signal / feature testing
    * backtesting of sequential 5-minute markets
    * walk-forward testing (rolling train/test splits)
    * performance attribution by regime
    * strategy validation summary

This is an offline research tool; it does not place trades.
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field

from config import get_config
from database import get_db
from logger import get_logger

log = get_logger("system")


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass
class BacktestResult:
    markets: int
    wins: int
    win_rate: float
    total_ev: float
    avg_ev: float
    profit_factor: float
    by_regime: dict = field(default_factory=dict)
    by_distance: dict = field(default_factory=dict)
    by_momentum: dict = field(default_factory=dict)
    by_volatility: dict = field(default_factory=dict)
    by_final_minute: dict = field(default_factory=dict)


class ResearchDepartment:
    def __init__(self) -> None:
        self.cfg = get_config()
        self.db = get_db()

    # -- data ----------------------------------------------------------------
    def load_price_series(self, limit: int = 6000,
                          allow_synthetic: bool | None = None) -> list[float]:
        if allow_synthetic is None:
            allow_synthetic = os.getenv("QPX_RESEARCH_ALLOW_SYNTHETIC", "0") == "1"
        rows = self.db.query(
            "SELECT value FROM historical_market_data "
            "WHERE source IN ('binance','coinbase','chainlink','primary') AND field='price' "
            "ORDER BY id ASC LIMIT ?", (limit,))
        series = [r["value"] for r in rows]
        if len(series) < 600:
            if allow_synthetic:
                stored = self.db.query(
                    "SELECT value FROM historical_market_data "
                    "WHERE source='synthetic' AND field='price' "
                    "ORDER BY id ASC LIMIT ?", (limit,))
                series = [r["value"] for r in stored]
                if len(series) < 600:
                    series = self.synthetic_series(6000)
                log.warning("[research] SYNTHETIC DEMO enabled; results are not evidence of edge")
            else:
                log.error("[research] insufficient real stored data (%d points); "
                          "refusing to fabricate a backtest", len(series))
                return []
        return series

    @staticmethod
    def synthetic_series(n: int, start: float = 68000.0, vol: float = 0.0005) -> list[float]:
        price = start
        out = [price]
        for _ in range(n - 1):
            price *= (1 + random.gauss(0.0, vol))
            out.append(price)
        return out

    # -- core signal (research proxy) ---------------------------------------
    def _signal_prob_up(self, window: list[float], horizon_secs: float) -> float:
        S = window[-1]
        K = window[0]                       # price-to-beat = price at market open
        rets = [math.log(window[i + 1] / window[i]) for i in range(len(window) - 1)
                if window[i] > 0]
        if len(rets) < 2:
            return 0.5
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        sigma = math.sqrt(var) * math.sqrt(max(len(rets) / max(horizon_secs, 1), 1))
        sigma_T = max(sigma * math.sqrt(horizon_secs), 1e-9)
        bridge = _phi(math.log(S / K) / sigma_T) if S > 0 and K > 0 else 0.5
        momentum = math.tanh((rets[-1] if rets else 0) * 400)
        # logit tilt
        b = min(max(bridge, 1e-6), 1 - 1e-6)
        logit = math.log(b / (1 - b)) + 1.0 * momentum
        return 1 / (1 + math.exp(-logit))

    # -- backtest ------------------------------------------------------------
    def backtest(self, series: list[float] | None = None,
                 ticks_per_market: int = 50, decision_tick: int = 5) -> BacktestResult:
        series = series or self.load_price_series()
        if (isinstance(ticks_per_market, bool) or isinstance(decision_tick, bool)
                or not isinstance(ticks_per_market, int)
                or not isinstance(decision_tick, int)
                or ticks_per_market < 2
                or not 1 <= decision_tick < ticks_per_market):
            raise ValueError(
                "backtest requires integer ticks_per_market>=2 and "
                "1<=decision_tick<ticks_per_market")
        cleaned = []
        for value in series:
            try:
                price = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(price) and price > 0.0:
                cleaned.append(price)
        series = cleaned
        wins = markets = 0
        total_ev = 0.0
        gross_win = gross_loss = 0.0
        attr: dict[str, dict[str, list[int]]] = {
            "regime": {"trending": [], "choppy": []},
            "distance": {"near": [], "mid": [], "far": []},
            "momentum": {"up": [], "flat": [], "down": []},
            "volatility": {"low": [], "normal": [], "high": []},
            "final_minute": {"reversal": [], "continuation": []},
        }

        i = 0
        while i + ticks_per_market < len(series):
            window = series[i:i + decision_tick + 1]
            if len(window) < 2:
                break
            open_price = series[i]
            decision_window = series[i:i + decision_tick + 1]
            remaining = ticks_per_market - decision_tick
            p_up = self._signal_prob_up([open_price] + decision_window[1:], remaining)
            side = "UP" if p_up >= 0.5 else "DOWN"
            final = series[i + ticks_per_market]
            outcome = "UP" if final >= open_price else "DOWN"
            win = side == outcome

            ev = (p_up - 0.5) if side == "UP" else (0.5 - p_up)
            total_ev += ev
            if win:
                wins += 1
                gross_win += abs(ev)
            else:
                gross_loss += abs(ev)
            w = 1 if win else 0

            # ---- attribution ----
            decision_price = decision_window[-1]
            dist = abs(decision_price - open_price) / open_price
            rets = [math.log(decision_window[k + 1] / decision_window[k])
                    for k in range(len(decision_window) - 1) if decision_window[k] > 0]
            mom = sum(rets) if rets else 0.0
            vol = (math.sqrt(sum((r - (sum(rets) / len(rets))) ** 2 for r in rets) / len(rets))
                   if len(rets) > 1 else 0.0)
            # final-minute pressure: did the last 20% of the window reverse the lead?
            late = series[i + int(ticks_per_market * 0.8):i + ticks_per_market]
            late_dir = "UP" if (late and late[-1] >= late[0]) else "DOWN"
            mid_dir = "UP" if decision_price >= open_price else "DOWN"

            attr["regime"]["trending" if abs(p_up - 0.5) > 0.15 else "choppy"].append(w)
            attr["distance"]["near" if dist < 0.0005 else "mid" if dist < 0.002 else "far"].append(w)
            attr["momentum"]["up" if mom > 1e-4 else "down" if mom < -1e-4 else "flat"].append(w)
            attr["volatility"]["low" if vol < 0.0003 else "normal" if vol < 0.0008 else "high"].append(w)
            attr["final_minute"]["reversal" if late_dir != mid_dir else "continuation"].append(w)

            markets += 1
            i += ticks_per_market

        win_rate = wins / markets if markets else 0.0
        pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

        def summarize(d: dict) -> dict:
            return {k: round(sum(v) / len(v), 3) for k, v in d.items() if v}

        return BacktestResult(
            markets=markets, wins=wins, win_rate=round(win_rate, 3),
            total_ev=round(total_ev, 3), avg_ev=round(total_ev / markets, 4) if markets else 0.0,
            profit_factor=round(pf, 3) if pf != float("inf") else pf,
            by_regime=summarize(attr["regime"]),
            by_distance=summarize(attr["distance"]),
            by_momentum=summarize(attr["momentum"]),
            by_volatility=summarize(attr["volatility"]),
            by_final_minute=summarize(attr["final_minute"]),
        )

    # -- walk-forward --------------------------------------------------------
    def walk_forward(self, folds: int = 4) -> list[BacktestResult]:
        if isinstance(folds, bool) or not isinstance(folds, int) or folds < 1:
            raise ValueError("walk-forward folds must be a positive integer")
        series = self.load_price_series()
        n = len(series) // folds
        results = []
        for f in range(folds):
            seg = series[f * n:(f + 1) * n]
            if len(seg) > 100:
                results.append(self.backtest(seg))
        return results

    def validate_strategy(self) -> dict:
        full = self.backtest()
        wf = self.walk_forward()
        wf_winrates = [r.win_rate for r in wf]
        stability = (max(wf_winrates) - min(wf_winrates)) if wf_winrates else 0.0
        verdict = "STABLE" if stability < 0.15 and full.win_rate >= 0.5 else "REVIEW"
        return {
            "full": full,
            "walk_forward_winrates": wf_winrates,
            "stability_spread": round(stability, 3),
            "verdict": verdict,
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Offline QPX research harness")
    parser.add_argument("--synthetic", action="store_true",
                        help="run a clearly labelled random-data demonstration")
    args = parser.parse_args()
    if args.synthetic:
        os.environ["QPX_RESEARCH_ALLOW_SYNTHETIC"] = "1"
    research = ResearchDepartment()
    res = research.backtest()
    print(f"backtest: {res.markets} markets | win {res.win_rate:.1%} "
          f"| avgEV {res.avg_ev:+.4f} | PF {res.profit_factor} | regime {res.by_regime}")
    v = research.validate_strategy()
    print("walk-forward win rates:", [f"{w:.1%}" for w in v["walk_forward_winrates"]],
          "| spread", v["stability_spread"], "| verdict", v["verdict"])
