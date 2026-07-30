from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import settlement_department as settlement_module
from config import now_et
from data_department import MarketData
from database import Database
from settlement_department import SettlementChecker


def test_pending_count_excludes_unexpired_traded_market(tmp_path):
    db = Database(tmp_path / "background-pnl.db")
    try:
        common = {
            "event_id": "btc-updown-5m-test",
            "cycle": 1,
            "price_to_beat": 68_000.0,
            "up_token_id": "UP",
            "down_token_id": "DOWN",
            "side": "UP",
            "entry_price": 0.5,
            "size_usd": 5.0,
            "shares": 10.0,
        }
        db.record_market(
            "OPEN",
            **common,
            expiry_et=(now_et() + timedelta(minutes=5)).isoformat(),
            phase="TRADED",
        )
        assert db.pending_settlement_count() == 0

        db.record_market(
            "EXPIRED",
            **common,
            expiry_et=(now_et() - timedelta(minutes=5)).isoformat(),
            phase="TRADED",
        )
        assert db.pending_settlement_count() == 1
    finally:
        db.close()


def test_deferred_resolution_notice_is_rate_limited(monkeypatch):
    checker = SettlementChecker(MarketData())
    clock = iter((100.0, 120.0, 161.0))
    monkeypatch.setattr(settlement_module.time, "monotonic", lambda: next(clock))

    assert checker._deferred_notice_due("MARKET", "official-resolution")
    assert not checker._deferred_notice_due("MARKET", "official-resolution")
    assert checker._deferred_notice_due("MARKET", "official-resolution")


def test_sweep_reports_background_pnl_heartbeat():
    reports = []
    dashboard = SimpleNamespace(
        set_pnl_monitor_status=lambda **status: reports.append(status)
    )
    checker = SettlementChecker(MarketData(), dashboard=dashboard)
    checker.db = SimpleNamespace(
        pending_settlement_count=lambda: 2,
        markets_in_phase=lambda *phases: [],
    )

    asyncio.run(checker._sweep())

    assert reports
    assert reports[-1] == {"pending": 2, "settled_count": 0}
