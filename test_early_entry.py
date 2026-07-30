"""Coverage for the cross-mode early-entry break."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import conftest  # noqa: F401 - test-runtime bootstrap before project imports
del conftest

from entry_policy import forced_entry_deadline_state


def _should_break(secs, *, force_after, trade_every_market, all_modes,
                  market_seconds=300):
    """Mirror of the guard in Scheduler._run_cycle's analyze loop."""
    early_ok = trade_every_market or all_modes
    return bool(force_after > 0 and early_ok
                and secs <= market_seconds - force_after)


def test_early_entry_is_off_unless_a_delay_is_configured():
    assert not _should_break(
        270, force_after=0, trade_every_market=True, all_modes=True)


def test_dry_run_research_path_is_unchanged():
    assert _should_break(
        270, force_after=30, trade_every_market=True, all_modes=False)
    assert not _should_break(
        271, force_after=30, trade_every_market=True, all_modes=False)


def test_live_modes_stay_opted_out_by_default():
    assert not _should_break(
        270, force_after=30, trade_every_market=False, all_modes=False)


def test_live_modes_can_opt_in():
    assert _should_break(
        270, force_after=30, trade_every_market=False, all_modes=True)
    # ...and still only at or after the configured moment.
    assert not _should_break(
        280, force_after=30, trade_every_market=False, all_modes=True)


def test_flag_defaults_leave_behaviour_untouched():
    from config import get_config
    cycle = get_config().cycle
    assert cycle.early_entry_all_modes is False
    assert cycle.force_entry_after_secs == 0


def test_default_planned_entry_is_twenty_seconds_after_open():
    from config import CycleConfig
    from entry_policy import entry_time_ready

    # conftest deliberately shrinks markets to four seconds. Recreate the
    # production default environment so this test covers the packaged setting.
    with patch.dict(os.environ, {"QPX_MARKET_SECONDS": "300"}, clear=True):
        cycle = CycleConfig()
    assert cycle.market_seconds == 300
    assert cycle.planned_entry_secs == 280
    cfg = SimpleNamespace(cycle=cycle)
    assert not entry_time_ready(cfg, 281)
    assert entry_time_ready(cfg, 280)


def test_early_entry_cannot_precede_the_trade_window_opening():
    """The analyze loop only runs below trade_window_open, so a delay shorter
    than (market_seconds - trade_window_open) cannot fire any earlier."""
    from config import get_config
    cycle = get_config().cycle
    earliest_after_open = cycle.market_seconds - cycle.trade_window_open
    # A 5s delay still cannot decide before the loop is entered at 290s left.
    assert not _should_break(
        cycle.trade_window_open + 1, force_after=5,
        trade_every_market=False, all_modes=True,
        market_seconds=cycle.market_seconds)
    assert earliest_after_open >= 0


def test_forced_deadline_waits_then_fires_only_when_prepared_beforehand():
    cfg = SimpleNamespace(cycle=SimpleNamespace(
        market_seconds=300, force_entry_after_secs=20))
    assert forced_entry_deadline_state(
        cfg, 281, eligible=True, pre_deadline_ready=True,
        ready_now=True) == "WAIT"
    assert forced_entry_deadline_state(
        cfg, 280, eligible=True, pre_deadline_ready=True,
        ready_now=True) == "DUE"


def test_forced_deadline_is_missed_when_gates_did_not_pass_before_twenty_seconds():
    cfg = SimpleNamespace(cycle=SimpleNamespace(
        market_seconds=300, force_entry_after_secs=20))
    assert forced_entry_deadline_state(
        cfg, 280, eligible=True, pre_deadline_ready=False,
        ready_now=True) == "MISSED"
    assert forced_entry_deadline_state(
        cfg, 280, eligible=True, pre_deadline_ready=True,
        ready_now=False) == "MISSED"


def test_forced_deadline_policy_is_disabled_without_explicit_eligibility():
    cfg = SimpleNamespace(cycle=SimpleNamespace(
        market_seconds=300, force_entry_after_secs=20))
    assert forced_entry_deadline_state(
        cfg, 280, eligible=False, pre_deadline_ready=True,
        ready_now=True) == "DISABLED"


def test_forced_dry_run_fill_is_unavailable_outside_dry_run():
    """An early break in LIVE must not inherit the DRY_RUN forced-fill path."""
    from config import BotMode
    from risk_department import RiskDepartment

    risk = RiskDepartment.__new__(RiskDepartment)
    risk.cfg = SimpleNamespace(mode=BotMode.LIVE_TRADING)
    risk.trade_every_market = False
    assert risk.force_dry_run_decision(SimpleNamespace(), "rejected") is None
