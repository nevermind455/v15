"""
portfolio_department.py — Portfolio accounting for QUANTUM PRIME X.

Reads settled results from the DB and maintains running totals: trades, wins,
losses, win rate, daily/weekly/monthly PnL, ROI, drawdown, average confidence
and edge, and the full trade history. Also exposes the gating helpers the risk
department uses (current bankroll, daily-loss breach, consecutive losses).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from config import ET, get_config, now_et
from database import get_db
from logger import get_logger

log = get_logger("system")


@dataclass
class PortfolioSnapshot:
    bankroll: float
    trades: int
    wins: int
    losses: int
    win_rate: float
    # split by settlement source so a real (OFFICIAL) win rate is distinguishable
    # from sim-proxy settlements (which are coin-flips on real markets)
    official_wins: int
    official_trades: int
    official_win_rate: float
    official_pnl: float          # PnL from OFFICIAL settlements only (the real number)
    official_roi: float
    # Qualified strategy trades exclude DRY_RUN fallback entries. Forced entries
    # remain in the official money ledger, but must not claim model performance.
    normal_wins: int
    normal_trades: int
    normal_win_rate: float
    normal_pnl: float
    forced_wins: int
    forced_trades: int
    forced_win_rate: float
    forced_pnl: float
    sim_wins: int
    sim_trades: int
    sim_win_rate: float
    sim_pnl: float               # PnL from non-OFFICIAL (SIM/TEST) settlements (quarantined)
    daily_pnl: float
    weekly_pnl: float
    monthly_pnl: float
    total_pnl: float
    roi: float
    max_drawdown: float
    avg_confidence: float
    avg_edge: float
    normal_avg_confidence: float
    normal_avg_edge: float


class PortfolioDepartment:
    def __init__(self) -> None:
        self.cfg = get_config()
        self.db = get_db()
        self._snap: PortfolioSnapshot | None = None
        # LIVE: exact real wallet USDC balance, refreshed every ~20s by the
        # balance-refresher task. When set, the dashboard shows this (and the real
        # money PnL = balance - starting capital) instead of starting + realized PnL.
        self.live_balance: float | None = None
        self.refresh()

    def set_live_balance(self, bal: float | None) -> None:
        """Update the live wallet balance (called by the 20s refresher). Triggers
        an immediate snapshot recompute so the dashboard reflects it at once."""
        if bal is None:
            self.live_balance = None
        else:
            try:
                value = float(bal)
            except (TypeError, ValueError):
                return
            if not math.isfinite(value) or value < 0.0:
                return
            self.live_balance = value
        self.refresh()

    # -- computation ---------------------------------------------------------
    def refresh(self) -> PortfolioSnapshot:
        rows = self.db.settled_trades()
        start = self.cfg.risk.starting_bankroll

        def amount(value) -> float:
            """Keep a corrupt legacy SQLite numeric from poisoning all risk math."""
            try:
                number = float(value or 0.0)
            except (TypeError, ValueError):
                return 0.0
            return number if math.isfinite(number) else 0.0

        # A forced DRY_RUN entry is deliberately auditable via its order_ref. It
        # belongs in official PnL accounting after the market resolves, but it is
        # not a strategy-qualified trade and therefore cannot count toward model
        # win rate, confidence, or edge.
        forced_market_rows = self.db.query(
            "SELECT DISTINCT m.market_id FROM markets m "
            "JOIN trades t ON t.id=m.trade_db_id "
            "WHERE t.order_ref LIKE 'dry-forced-%'")
        forced_market_ids = {
            str(r["market_id"]) for r in forced_market_rows if r["market_id"] is not None
        }

        keys = rows[0].keys() if rows else []
        official_rows = [
            r for r in rows if "source" in keys and r["source"] == "OFFICIAL"
        ]
        sim_rows = [
            r for r in rows if not ("source" in keys and r["source"] == "OFFICIAL")
        ]
        forced_rows = [
            r for r in official_rows if str(r["market_id"]) in forced_market_ids
        ]
        normal_rows = [
            r for r in official_rows if str(r["market_id"]) not in forced_market_ids
        ]

        def _summarize(source_rows) -> tuple[int, int, float, float]:
            decided = [r for r in source_rows if r["result"] in ("WIN", "LOSS")]
            w = sum(1 for r in decided if r["result"] == "WIN")
            n = len(decided)
            # SPLIT/PUSH has no directional win/loss but can have non-zero PnL
            # after entry cost and fees, so it belongs in money accounting.
            pnl = sum(amount(r["pnl"]) for r in source_rows
                      if r["result"] in ("WIN", "LOSS", "PUSH"))
            return w, n, (w / n if n else 0.0), round(pnl, 2)

        official_wins, official_trades, official_win_rate, official_pnl = (
            _summarize(official_rows)
        )
        normal_wins, normal_trades, normal_win_rate, normal_pnl = (
            _summarize(normal_rows)
        )
        forced_wins, forced_trades, forced_win_rate, forced_pnl = (
            _summarize(forced_rows)
        )
        sim_wins, sim_trades, sim_win_rate, sim_pnl = _summarize(sim_rows)
        official_roi = (official_pnl / start) if start else 0.0

        # HEADLINE money/risk numbers use OFFICIAL settlements ONLY — this is the
        # real bankroll the bot Kelly-sizes against and the drawdown/PnL the risk
        # breakers gate on. Counting SIM/TEST rows here would silently corrupt live
        # sizing and the loss stops (the rest of the system already filters
        # OFFICIAL; the portfolio must too). A "trade" = a market that settled
        # WIN/LOSS (result 'N/A' = no position taken, not a trade).
        off_rows = [r for r in rows if r["result"] in ("WIN", "LOSS", "PUSH")
                    and "source" in keys and r["source"] == "OFFICIAL"]
        wins = official_wins
        losses = official_trades - official_wins
        trades = official_trades
        total_pnl = official_pnl
        win_rate = official_win_rate

        now = now_et()
        day_cut = now - timedelta(days=1)
        week_cut = now - timedelta(days=7)
        month_cut = now - timedelta(days=30)

        def pnl_since(cut: datetime) -> float:
            tot = 0.0
            for r in off_rows:
                ts = self._parse(r["ts_et"])
                if ts and ts >= cut:
                    tot += amount(r["pnl"])
            return tot

        daily = pnl_since(day_cut)
        weekly = pnl_since(week_cut)
        monthly = pnl_since(month_cut)

        # equity curve + max drawdown (OFFICIAL only — the real equity path)
        equity = start
        peak = start
        max_dd = 0.0
        for r in off_rows:
            equity += amount(r["pnl"])
            peak = max(peak, equity)
            if peak > 0:
                dd = (peak - equity) / peak
                max_dd = max(max_dd, dd)

        # avg confidence / edge from one official market row per settled trade.
        # This keeps SIM/TEST rows and scale-in add rows from biasing the headline
        # model-performance number.
        agg = self.db.query(
            "SELECT AVG(confidence) c, AVG(edge) e FROM markets "
            "WHERE settle_source='OFFICIAL' AND result IN ('WIN','LOSS')")
        avg_conf = amount(agg[0]["c"]) if agg else 0.0
        avg_edge = amount(agg[0]["e"]) if agg else 0.0
        normal_agg = self.db.query(
            "SELECT AVG(m.confidence) c, AVG(m.edge) e FROM markets m "
            "LEFT JOIN trades t ON t.id=m.trade_db_id "
            "WHERE m.settle_source='OFFICIAL' AND m.result IN ('WIN','LOSS') "
            "AND COALESCE(t.order_ref,'') NOT LIKE 'dry-forced-%'")
        normal_avg_conf = amount(normal_agg[0]["c"]) if normal_agg else 0.0
        normal_avg_edge = amount(normal_agg[0]["e"]) if normal_agg else 0.0

        bankroll = start + total_pnl
        roi = (total_pnl / start) if start else 0.0

        # LIVE override: show the EXACT wallet balance + real-money PnL (= balance
        # - starting capital), refreshed every ~20s. Breakers are untouched — they
        # still gate on realized daily_pnl and DB loss counts, not these display
        # values — so risk limits keep working off settled outcomes.
        if self.live_balance is not None:
            bankroll = self.live_balance
            total_pnl = round(self.live_balance - start, 2)
            roi = (total_pnl / start) if start else 0.0

        self._snap = PortfolioSnapshot(
            bankroll=round(bankroll, 2), trades=trades, wins=wins, losses=losses,
            win_rate=win_rate,
            official_wins=official_wins, official_trades=official_trades,
            official_win_rate=official_win_rate, official_pnl=official_pnl,
            official_roi=official_roi,
            normal_wins=normal_wins, normal_trades=normal_trades,
            normal_win_rate=normal_win_rate, normal_pnl=normal_pnl,
            forced_wins=forced_wins, forced_trades=forced_trades,
            forced_win_rate=forced_win_rate, forced_pnl=forced_pnl,
            sim_wins=sim_wins, sim_trades=sim_trades, sim_win_rate=sim_win_rate,
            sim_pnl=sim_pnl,
            daily_pnl=round(daily, 2), weekly_pnl=round(weekly, 2),
            monthly_pnl=round(monthly, 2), total_pnl=round(total_pnl, 2),
            roi=roi, max_drawdown=max_dd, avg_confidence=avg_conf, avg_edge=avg_edge,
            normal_avg_confidence=normal_avg_conf, normal_avg_edge=normal_avg_edge,
        )
        return self._snap

    @staticmethod
    def _parse(s: str) -> datetime | None:
        try:
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=ET)
        except (ValueError, TypeError):
            return None

    # -- accessors used elsewhere -------------------------------------------
    def snapshot(self) -> PortfolioSnapshot:
        return self._snap or self.refresh()

    def current_bankroll(self) -> float:
        return self.snapshot().bankroll

    def daily_loss_breached(self, limit_frac: float) -> bool:
        snap = self.snapshot()
        return snap.daily_pnl <= -(limit_frac * self.cfg.risk.starting_bankroll)

    def consecutive_losses(self) -> int:
        # OFFICIAL-only: the circuit breaker must count real on-chain losses, not
        # SIM/TEST rows (which would otherwise spuriously trip or mask the breaker).
        rows = self.db.settled_trades(official_only=True)
        count = 0
        for r in reversed(rows):
            if r["result"] == "LOSS":
                count += 1
            elif r["result"] == "WIN":
                break
        return count


_PORTFOLIO: PortfolioDepartment | None = None


def get_portfolio() -> PortfolioDepartment:
    global _PORTFOLIO
    if _PORTFOLIO is None:
        _PORTFOLIO = PortfolioDepartment()
    return _PORTFOLIO


if __name__ == "__main__":
    p = get_portfolio()
    s = p.snapshot()
    print(f"bankroll ${s.bankroll} | trades {s.trades} | win {s.win_rate:.0%} "
          f"| ROI {s.roi:+.1%} | maxDD {s.max_drawdown:.1%}")
    print("consecutive losses:", p.consecutive_losses())
