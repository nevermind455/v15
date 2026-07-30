"""
monitoring_department.py — System health & recovery for QUANTUM PRIME X.

Periodically checks feed staleness and latency, counts errors, raises alerts,
and flags unhealthy feeds (STALE) so the data department's auto-reconnect can
recover them. Subscribes to ERROR_DETECTED on the event bus and protects the
main loop from cascading failures.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque


from config import get_config
from data_department import DataDepartment
from event_bus import Event, EventType, get_bus
from logger import get_logger
from state_manager import FeedStatus, get_state

log = get_logger("system")
err_log = get_logger("error")


class MonitoringDepartment:
    def __init__(self, data_dept: DataDepartment) -> None:
        self.cfg = get_config()
        self.data_dept = data_dept
        self.state = get_state()
        self.bus = get_bus()
        self._running = False
        self._task: asyncio.Task | None = None
        self.error_count = 0
        self._error_times: deque[float] = deque()
        self._last_error: str = ""
        self.alerts: list[str] = []
        self.api_healthy: bool = True
        self._stale_alerted = False
        self.bus.subscribe(EventType.ERROR_DETECTED, self._on_error)

    def alert(self, severity: str, message: str) -> None:
        """Generate an alert: console+error log, DB event, in-memory ring."""
        stamp = f"[{severity}] {message}"
        self.alerts.append(stamp)
        self.alerts = self.alerts[-50:]
        err_log.error("[ALERT]%s", stamp)
        try:
            from database import get_db
            get_db().record_ws_event("system", "ALERT", stamp[:200])
        except Exception:  # noqa: BLE001
            pass

    async def _on_error(self, evt: Event) -> None:
        self.error_count += 1
        self._error_times.append(time.monotonic())
        self._last_error = str(evt.payload)
        err_log.error("[monitor] error #%d: %s", self.error_count, self._last_error)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="qpx-monitor")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        stale_limit = self.cfg.feeds.stale_feed_seconds
        # DEGRADED alerting uses hysteresis: latency that merely flaps across the
        # 1000ms line should NOT spam CRITICAL every poll. We alert once health has
        # been bad for several consecutive polls, then stay quiet until it recovers
        # (a single recovery note), so a genuinely-degraded run reports one alert,
        # not a red wall.
        degrade_polls = 3       # ~6s sustained bad (loop sleeps 2s) before we alert
        recover_polls = 2       # ~4s sustained healthy before we clear
        unhealthy_streak = 0
        healthy_streak = 0
        degraded = False
        while self._running:
            try:
                data = self.data_dept.data
                # Lifetime errors remain useful telemetry, but must never make a
                # recovered long-running process permanently DEGRADED.
                error_times = getattr(self, "_error_times", deque())
                self._error_times = error_times
                cutoff = time.monotonic() - 300.0
                while error_times and error_times[0] < cutoff:
                    error_times.popleft()
                stale = data.is_stale(stale_limit)
                stale_feeds = data.stale_price_feeds(stale_limit)
                primary_age = data.primary_price_age()

                if stale and not self._stale_alerted:
                    for feed in stale_feeds:
                        if getattr(self.state.feeds, feed, None) == FeedStatus.LIVE:
                            self.state.set_feed(feed, FeedStatus.STALE)
                    source = ",".join(stale_feeds) if stale_feeds else "price"
                    age_txt = f", age={primary_age:.1f}s" if primary_age is not None else ""
                    self.alert("WARN", f"{source} feed STALE "
                               f"(>{stale_limit:.0f}s no price{age_txt})")
                    await self.bus.publish(EventType.ERROR_DETECTED,
                                           feed=source, error="stale_feed",
                                           age_seconds=(
                                               round(primary_age, 1)
                                               if primary_age is not None else None))
                    self._stale_alerted = True

                # Price health follows actual price age. Socket status for a
                # trade channel can be STALE during a quiet but healthy ticker.
                ages = data.price_feed_ages()
                self.api_healthy = any(
                    age is not None and age <= stale_limit
                    for age in ages.values()
                )

                latency = self.state.feeds.latency_ms
                healthy = ((not stale) and latency < 1000
                           and len(error_times) < 50 and self.api_healthy)
                self.state.set_health(healthy)

                # Track consecutive good/bad polls so transient blips don't alert.
                if healthy:
                    healthy_streak += 1
                    unhealthy_streak = 0
                else:
                    unhealthy_streak += 1
                    healthy_streak = 0

                if not degraded and unhealthy_streak >= degrade_polls:
                    degraded = True
                    self.alert("CRITICAL", f"system DEGRADED (lat={latency:.0f}ms "
                               f"errs5m={len(error_times)} total={self.error_count} "
                               f"api={self.api_healthy})")
                elif degraded and healthy_streak >= recover_polls:
                    degraded = False
                    self.alert("INFO", f"system recovered (lat={latency:.0f}ms)")

                if not stale and self._stale_alerted:
                    for feed, age in ages.items():
                        if (getattr(self.state.feeds, feed, None) == FeedStatus.STALE
                                and age is not None and age <= stale_limit):
                            self.state.set_feed(feed, FeedStatus.LIVE)
                            await self.bus.publish(EventType.RECOVERY_COMPLETED, feed=feed)
                    self._stale_alerted = False
                    self.alert("INFO", "feed recovered")

            except Exception as exc:  # noqa: BLE001 — monitor must never crash
                err_log.error("[monitor] loop error: %r", exc)
            await asyncio.sleep(2.0)


if __name__ == "__main__":
    import os
    os.environ["QPX_SIMULATE"] = "1"

    async def _demo() -> None:
        dd = DataDepartment(); await dd.start()
        mon = MonitoringDepartment(dd); await mon.start()
        await asyncio.sleep(3)
        print("health_ok:", get_state().health_ok, "| errors:", mon.error_count,
              "| latency:", round(get_state().feeds.latency_ms, 1), "ms")
        await mon.stop(); await dd.stop()

    asyncio.run(_demo())
