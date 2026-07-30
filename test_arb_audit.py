"""Coverage for the arbitrage audit hook and the maker probe's assumptions."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import conftest  # noqa: F401 - test-runtime bootstrap before project imports
del conftest

from scheduler import Scheduler


def _stub(enabled: bool):
    sched = Scheduler.__new__(Scheduler)
    sched.cfg = SimpleNamespace(cycle=SimpleNamespace(arb_audit_enabled=enabled))
    sched.data = SimpleNamespace()
    sched._arb_tasks = set()
    sched._running = True
    return sched


def test_audit_is_skipped_when_disabled():
    sched = _stub(False)
    sched._spawn_arb_audit(SimpleNamespace(market_id="m1"))
    assert sched._arb_tasks == set()


def test_audit_is_detached_so_it_cannot_delay_discovery():
    async def go():
        from http_client import close_http_clients
        try:
            sched = _stub(True)
            sched._spawn_arb_audit(SimpleNamespace(market_id="m1"))
            # Spawned, not awaited: discovery continues while the REST call runs.
            assert len(sched._arb_tasks) == 1
            await asyncio.sleep(0.05)
            # Self-cleaning once complete.
            assert sched._arb_tasks == set()
        finally:
            await close_http_clients()

    asyncio.run(go())


def test_audit_failure_never_escapes_into_the_cycle():
    """The detector will raise here (no real MarketData). The cycle must not
    see it — an advisory audit cannot be allowed to break trading."""
    async def go():
        from http_client import close_http_clients
        try:
            sched = _stub(True)
            sched._spawn_arb_audit(SimpleNamespace(market_id="m1"))
            task = next(iter(sched._arb_tasks))
            await asyncio.sleep(0.05)
            assert task.done()
            assert task.exception() is None
        finally:
            await close_http_clients()

    asyncio.run(go())


def test_stop_cancels_inflight_audits():
    async def go():
        sched = _stub(True)

        async def _forever():
            await asyncio.sleep(30)

        task = asyncio.create_task(_forever())
        sched._arb_tasks.add(task)
        sched.stop()
        await asyncio.sleep(0)
        assert task.cancelled() or task.cancelling()

    asyncio.run(go())


def test_maker_probe_shares_the_execution_model_spread():
    """The spread is the quantity under test. A probe assuming a wider spread
    than the execution model flatters maker by worsening the taker baseline."""
    from execution_model import CostParams
    from maker_sim import _default_spread

    assert _default_spread() == float(CostParams.from_env().assumed_half_spread)
