from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import conftest  # noqa: F401 - isolates pytest execution before project imports
del conftest  # import side effects above are the test-runtime bootstrap
from config import BotMode, ET, now_et
from data_department import MarketData
from execution_department import ExecutionDepartment
from logger import _ETFormatter
from portfolio_department import PortfolioDepartment
from risk_department import RiskDepartment
from state_manager import Market


def _prediction(side: str = "UP") -> SimpleNamespace:
    return SimpleNamespace(
        trade_side=side,
        prediction=side,
        p_up=0.65,
        p_down=0.35,
        confidence=0.40,
        expected_value=-0.10,
        market=SimpleNamespace(fees_enabled=True, taker_fee_rate=0.07),
    )


def test_forced_dry_run_is_disabled_by_default() -> None:
    data = MarketData()
    risk = RiskDepartment(data)

    assert risk.trade_every_market is False
    assert risk.force_dry_run_decision(_prediction(), "rejected") is None


def test_forced_dry_run_decision_is_small_and_labelled() -> None:
    data = MarketData()
    data.set_pm(0.70, 0.30)
    risk = RiskDepartment(data)
    risk.trade_every_market = True

    decision = risk.force_dry_run_decision(
        _prediction("UP"), "confidence below floor")

    assert decision is not None
    assert decision.approved is True
    assert decision.forced is True
    assert decision.side == "UP"
    assert decision.price == 0.70
    assert 0.0 < decision.size_usd <= 10.0
    assert decision.net_edge < 0.0
    assert decision.reason.startswith("FORCED_DRY_RUN:")


def test_forced_decision_cannot_escape_dry_run() -> None:
    data = MarketData()
    data.set_pm(0.70, 0.30)
    risk = RiskDepartment(data)
    risk.trade_every_market = True

    risk.cfg = replace(risk.cfg, mode=BotMode.PAPER_TRADING)
    assert risk.force_dry_run_decision(_prediction(), "rejected") is None

    risk.cfg = replace(risk.cfg, mode=BotMode.LIVE_TRADING)
    assert risk.force_dry_run_decision(_prediction(), "rejected") is None


def test_forced_simulation_has_auditable_order_reference() -> None:
    data = MarketData()
    execution = ExecutionDepartment(data)
    market = Market(
        "FORCED-REF", "event", 65_000.0,
        now_et(), now_et(), 1,
    )

    ref = asyncio.run(execution._place(
        market, "UP", 0.50, 5.0, 10.0,
        simulation_tag="dry-forced"))

    assert ref is not None
    assert ref.startswith("dry-forced-FORCED-REF-")


class _PortfolioDB:
    def settled_trades(self):
        ts = now_et().isoformat()
        return [
            {"market_id": "FORCED", "result": "WIN", "pnl": 3.0,
             "source": "OFFICIAL", "ts_et": ts},
            {"market_id": "NORMAL-W", "result": "WIN", "pnl": 4.0,
             "source": "OFFICIAL", "ts_et": ts},
            {"market_id": "NORMAL-L", "result": "LOSS", "pnl": -5.0,
             "source": "OFFICIAL", "ts_et": ts},
        ]

    def query(self, sql: str):
        if "order_ref LIKE 'dry-forced-%'" in sql:
            return [{"market_id": "FORCED"}]
        if "NOT LIKE 'dry-forced-%'" in sql:
            return [{"c": 0.60, "e": 0.04}]
        return [{"c": 0.70, "e": -0.01}]


def test_forced_results_are_excluded_from_model_performance() -> None:
    portfolio = PortfolioDepartment.__new__(PortfolioDepartment)
    portfolio.cfg = SimpleNamespace(
        risk=SimpleNamespace(starting_bankroll=1_000.0))
    portfolio.db = _PortfolioDB()
    portfolio._snap = None
    portfolio.live_balance = None

    snap = portfolio.refresh()

    assert snap.official_trades == 3
    assert snap.official_wins == 2
    assert snap.official_pnl == 2.0
    assert snap.normal_trades == 2
    assert snap.normal_wins == 1
    assert snap.normal_win_rate == 0.5
    assert snap.normal_pnl == -1.0
    assert snap.forced_trades == 1
    assert snap.forced_wins == 1
    assert snap.forced_pnl == 3.0
    assert snap.normal_avg_confidence == 0.60
    assert snap.normal_avg_edge == 0.04


def test_log_formatter_uses_server_clock_offset() -> None:
    record = logging.LogRecord(
        "clock-test", logging.INFO, __file__, 1, "message", (), None)
    record.created = datetime(2026, 7, 19, 12, 0, tzinfo=ET).timestamp()
    formatter = _ETFormatter(datefmt="%Y-%m-%d %H:%M:%S")

    with patch("logger.get_clock_offset", return_value=52.0):
        rendered = formatter.formatTime(record, "%Y-%m-%d %H:%M:%S")

    assert rendered == "2026-07-19 12:00:52"
