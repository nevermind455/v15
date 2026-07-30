"""
main.py — Orchestrator for QUANTUM PRIME X (Hedge Edition).

Wires every department together and runs the full pipeline:

    Data -> Event Bus -> Market Discovery -> State -> Scheduler -> Quant ->
    Risk -> Execution -> Settlement -> Portfolio -> Analytics -> Dashboard

Default mode is DRY_RUN. Set BOT_MODE=LIVE_TRADING (with credentials in .env)
to trade for real. Set QPX_SIMULATE=1 to run against a synthetic feed with no
network — useful for verifying the full lifecycle offline.

Usage:
    python main.py                     # DRY_RUN, live feeds
    python main.py --headless          # DRY_RUN, no terminal dashboard (VPS/service)
    QPX_SIMULATE=1 python main.py      # DRY_RUN, synthetic feed
    QPX_SIMULATE=1 QPX_MARKET_SECONDS=8 QPX_TRADE_OPEN=6 QPX_TRADE_CLOSE=2 \
      QPX_LOCK=1 QPX_GRACE=1 QPX_REQUIRE_PREPARED_MARKET=0 \
      QPX_STARTUP_WARMUP_SEC=0 python main.py                            # fast demo
"""
from __future__ import annotations

import asyncio
import json
import math
import platform
import signal
import sys
import time

from config import BotMode, LOG_DIR, et_stamp, get_config
from data_department import DataDepartment
from dashboard_department import DashboardDepartment
from database import get_db
from event_recorder import EventRecorder
from logger import get_logger
from monitoring_department import MonitoringDepartment
from portfolio_department import get_portfolio
from scheduler import Scheduler
from settlement_department import SettlementChecker

log = get_logger("system")


BANNER = r"""
  ___  _   _   _   _  _____ _   _ __  __    ____  ____  ___ __  __ _____   __  __
 / _ \| | | | / \ | \| |_   _| | | |  \/  |  |  _ \|  _ \|_ _|  \/  | ____| / / / /
| | | | | | |/ _ \|  .  | | | | | | | |\/| |  | |_) | |_) || || |\/| |  _|  / / / /
| |_| | |_| / ___ \ |\  | | | | |_| | |  | |  |  __/|  _ < | || |  | | |___/_/ /_/
 \__\_\\___/_/   \_\_| \_| |_|  \___/|_|  |_|  |_|   |_| \_\___|_|  |_|_____(_)(_)
                        P R I M E   X   —   H E D G E   E D I T I O N
"""



class SingleInstanceGuard:
    """Hold a local socket bind so only one bot instance runs per machine."""

    def __init__(self, port: int = 47391) -> None:
        self.port = port
        self._sock = None

    def acquire(self) -> bool:
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", self.port))
            sock.listen(1)
        except OSError:
            sock.close()
            return False
        self._sock = sock
        return True

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

class QuantumPrimeX:
    def __init__(self, dashboard_mode: str | None = "quant") -> None:
        self.cfg = get_config()
        self.db = get_db()
        self.recorder = EventRecorder()
        self.data_dept = DataDepartment()
        self.portfolio = get_portfolio()
        self.monitor = MonitoringDepartment(self.data_dept)
        if dashboard_mode in (None, "", "none", "off", "headless"):
            self.dashboard = None
        else:
            self.dashboard = DashboardDepartment(
                self.data_dept.data, self.portfolio,
                mode=dashboard_mode, monitor=self.monitor)
        self.checker = SettlementChecker(self.data_dept.data, self.portfolio,
                                         dashboard=self.dashboard)
        self.scheduler = Scheduler(self.data_dept, self.portfolio, self.dashboard)
        self._stop = asyncio.Event()
        self._shutdown_complete = False

    @staticmethod
    def _insecure_env_file() -> str | None:
        """Return an error string if a present .env is group/world accessible.

        POSIX only; on platforms without meaningful file modes this is a no-op.
        Missing .env is not an error here (credentials may come from the
        environment/systemd); only an over-permissive on-disk file is blocked.
        """
        from config import env_file_security_error
        return env_file_security_error()

    def _preflight(self) -> bool:
        from safety import safety_status, force_dry_run
        st = safety_status()
        log.info("preflight @ %s | mode=%s | safety=%s", et_stamp(),
                 self.cfg.mode.value, st)
        print(f"  SAFETY: real_orders={st['real_orders']}  "
              f"live_allowed={st['live_allowed']}  force_dry_run={st['force_dry_run']}")
        from http_client import configure_process_proxy_policy
        proxy_status = configure_process_proxy_policy()
        print(f"  NETWORK: proxy={proxy_status}")
        config_errors = self.cfg.validation_errors()
        if config_errors:
            for error in config_errors:
                log.error("invalid configuration: %s", error)
            print("\n[ABORT] Invalid/unsafe configuration:\n  - "
                  + "\n  - ".join(config_errors) + "\n")
            return False
        if force_dry_run() and self.cfg.mode != BotMode.DRY_RUN:
            log.error("QPX_FORCE_DRY_RUN set but mode=%s — aborting", self.cfg.mode.value)
            print(f"\n[ABORT] QPX_FORCE_DRY_RUN requires DRY_RUN, got {self.cfg.mode.value}\n")
            return False
        if self.cfg.mode == BotMode.LIVE_TRADING:
            from config import clock_status
            clock_safe, clock_detail = clock_status()
            print(f"  CLOCK: {'corroborated' if clock_safe else 'pending'} "
                  f"({clock_detail}) — signing remains locked until safe")
            # M-2 (CWE-732): .env carries the private key and the QPX_ALLOW_LIVE
            # gate. Refuse to trade live if it is group/world readable or
            # writable — a weak mode is equivalent to handing over the wallet.
            env_mode_error = self._insecure_env_file()
            if env_mode_error:
                log.error("LIVE_TRADING blocked: %s", env_mode_error)
                print(f"\n[ABORT] {env_mode_error}\n")
                return False
            missing = self.cfg.require_live_credentials()
            if missing:
                log.error("LIVE_TRADING requested but missing credentials: %s", missing)
                print(f"\n[ABORT] LIVE_TRADING needs credentials in .env: {missing}\n")
                return False
            if not st["live_allowed"]:
                log.warning("LIVE_TRADING mode but QPX_ALLOW_LIVE!=1 — real orders are "
                            "HARD-BLOCKED; the bot will run but place no orders.")
            else:
                log.warning("LIVE_TRADING safety key enabled — model/execution gates still apply.")
            if (self.cfg.learning.require_validated_live_model
                    or self.cfg.learning.require_validated_live_execution):
                probability_ok = bool(
                    self.scheduler.quant._v2_model.live_approved
                    and not self.scheduler.quant._v2_model.is_stale(
                        self.cfg.learning.artifact_max_age_days)
                    and self.cfg.learning.model_mode == "VALIDATED")
                execution_ok = bool(
                    self.scheduler.guard.execution_model.live_approved
                    and not self.scheduler.guard.execution_model.is_stale(
                        self.cfg.learning.artifact_max_age_days))
                probability_promotion = str(
                    self.scheduler.quant._v2_model.metadata.get("promotion_id") or "")
                execution_promotion = str(
                    self.scheduler.guard.execution_model.metadata.get("promotion_id") or "")
                promotion_pair_ok = bool(
                    probability_promotion
                    and probability_promotion == execution_promotion)
                required_probability_ok = (
                    probability_ok
                    or not self.cfg.learning.require_validated_live_model)
                required_execution_ok = (
                    execution_ok
                    or not self.cfg.learning.require_validated_live_execution)
                if not (required_probability_ok and required_execution_ok
                        and promotion_pair_ok):
                    log.warning("LIVE MODEL LOCK: new orders remain blocked while data/shadow "
                                "collection continues (probability=%s execution=%s pair=%s "
                                "mode=%s)",
                                probability_ok, execution_ok, promotion_pair_ok,
                                self.cfg.learning.model_mode)
                    print("  MODEL LOCK: live orders blocked until outcome + execution models "
                          "pass walk-forward/shadow validation and are explicitly promoted")
        return True

    async def start(self) -> bool:
        if not self._preflight():
            return False
        print(BANNER)
        print(f"  mode={self.cfg.mode.value}  bankroll=${self.cfg.risk.starting_bankroll:,.2f}"
              f"  started {et_stamp()}\n")

        tasks: list[asyncio.Task] = []
        scheduler_failure: BaseException | None = None
        try:
            from http_client import prewarm_http_pool
            await prewarm_http_pool()
            await self.scheduler.execution.start()
            await self.recorder.start()
            await self.data_dept.start()
            await asyncio.sleep(2.0)        # let feeds warm up before first decision
            # Recover live submissions from a previous crash before settlement or a
            # new market can advance. This includes intents from already-expired
            # markets, whose confirmed fills must still enter the settlement ledger.
            await self.scheduler.execution.reconcile_all_orders()
            await self.monitor.start()
            await self.checker.start()      # independent settlement task
            if self.dashboard:
                await self.dashboard.start()

            bal_task = asyncio.create_task(
                self._refresh_live_balance(), name="qpx-balance-refresh")
            sched_task = asyncio.create_task(
                self.scheduler.run(), name="qpx-scheduler")
            stop_task = asyncio.create_task(self._stop.wait(), name="qpx-stop-wait")
            tasks = [bal_task, sched_task, stop_task]
            done, _ = await asyncio.wait(
                {sched_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
            if sched_task in done:
                try:
                    await sched_task
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:  # surface an unexpected scheduler death
                    scheduler_failure = exc
                    log.critical("scheduler task terminated unexpectedly: %r", exc)
                    self._stop.set()
        finally:
            self.scheduler.stop()
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await self.shutdown()
        if scheduler_failure is not None:
            raise scheduler_failure
        return True

    async def _refresh_live_balance(self) -> None:
        """LIVE only: every ~20s re-fetch the real Polymarket USDC balance so the
        dashboard shows the EXACT wallet balance + PnL, not just the startup seed.
        The blocking CLOB read runs in a thread so the event loop never stalls."""
        if self.cfg.mode != BotMode.LIVE_TRADING:
            return
        from live_balance import fetch_live_usdc_balance
        interval = max(5.0, float(self.cfg.risk.live_balance_refresh_sec))
        redeem_interval = max(30.0, float(self.cfg.risk.redemption_check_sec))
        last_redeem_check = 0.0
        while not self._stop.is_set():
            try:
                bal = await asyncio.to_thread(fetch_live_usdc_balance)
                if bal is not None and math.isfinite(float(bal)) and bal >= 0:
                    self.portfolio.set_live_balance(bal)
                await self.scheduler.execution.reconcile_all_orders()
            except Exception as exc:  # noqa: BLE001 — refresher must never crash the bot
                log.debug("[balance] live refresh skipped: %r", exc)
            if (self.cfg.pm_funder
                    and time.monotonic() - last_redeem_check >= redeem_interval):
                last_redeem_check = time.monotonic()
                try:
                    from portfolio_check import get_redeemable_positions
                    rows = await asyncio.to_thread(
                        get_redeemable_positions, self.cfg.pm_funder)
                    if rows:
                        log.warning("[redemption] %d resolved position(s) are redeemable. "
                                    "Redeem them in Polymarket; the bot does not sign "
                                    "fund-moving transactions automatically.", len(rows))
                except Exception as exc:  # noqa: BLE001
                    log.debug("[redemption] read-only check skipped: %r", exc)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    async def shutdown(self) -> None:
        if self._shutdown_complete:
            return
        self._shutdown_complete = True
        log.info("shutting down @ %s", et_stamp())
        stops = []
        if self.dashboard:
            stops.append(("dashboard", self.dashboard.stop))
        stops.extend((("settlement", self.checker.stop),
                      ("monitor", self.monitor.stop),
                      ("execution", self.scheduler.execution.stop),
                      ("data", self.data_dept.stop),
                      ("recorder", self.recorder.stop)))
        for name, stop in stops:
            try:
                await asyncio.wait_for(
                    stop(), timeout=max(
                        1.0, float(self.cfg.feeds.ws_shutdown_timeout)))
            except asyncio.TimeoutError:
                log.error("shutdown of %s exceeded bounded timeout", name)
            except Exception as exc:  # one failed stop must not strand the others
                log.error("shutdown of %s failed: %r", name, exc)
        try:
            from latency_metrics import get_latency_registry
            payload = {
                "schema": 1,
                "generated_at_unix": time.time(),
                "platform": platform.system(),
                "python": sys.version.split()[0],
                "mode": self.cfg.mode.value,
                "websocket": self.data_dept.ws_metrics_snapshot(),
                "latency": get_latency_registry().snapshot(),
            }
            target = LOG_DIR / "runtime_metrics.json"
            temporary = target.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            temporary.replace(target)
            # The file remains available for diagnostics without adding a
            # misleading console line beside normal WebSocket close output.
            log.debug("runtime metrics written to %s", target)
        except Exception as exc:
            log.error("runtime metrics write failed: %r", exc)
        try:
            snap = self.portfolio.refresh()
            print(f"\nFinal: model trades={snap.normal_trades} "
                  f"win={snap.normal_win_rate:.0%} "
                  f"forced={snap.forced_trades} excluded "
                  f"bankroll=${snap.bankroll:,.2f} ROI={snap.roi:+.1%} "
                  f"maxDD={snap.max_drawdown:.1%}")
        except Exception as exc:  # DB/network cleanup still has to run
            log.error("final portfolio refresh failed: %r", exc)
        try:
            from http_client import close_http_clients
            await close_http_clients()
        except Exception as exc:
            log.error("HTTP pool close failed: %r", exc)
        try:
            self.db.close()
        except Exception as exc:
            log.error("database close failed: %r", exc)

    def request_stop(self) -> None:
        self._stop.set()


async def _amain(dashboard_mode: str | None, fresh_logs: bool = False,
                 fresh_data: bool = False) -> int:
    guard = SingleInstanceGuard()
    if not guard.acquire():
        log.error("another QPX main.py instance is already running; aborting duplicate")
        print("\n[ABORT] Another QPX bot instance is already running. Stop it before starting a new one.\n")
        return 2
    # Fix the proxy policy before any live-balance/CLOB SDK import constructs an
    # HTTP pool.  DISABLED is the conservative default and clears inherited
    # proxy variables only inside this process.
    from http_client import configure_process_proxy_policy
    configure_process_proxy_policy()
    # Reject unsafe configuration before any startup balance request can touch
    # the network or derive wallet authentication.  The full preflight runs
    # again after construction to verify promoted models and runtime state.
    from config import BotMode as _BotMode, get_config as _get_config
    from safety import force_dry_run as _force_dry_run
    _boot_cfg = _get_config()
    _boot_errors = _boot_cfg.validation_errors()
    if _boot_errors:
        for _error in _boot_errors:
            log.error("invalid startup configuration: %s", _error)
        print("\n[ABORT] Invalid/unsafe configuration:\n  - "
              + "\n  - ".join(_boot_errors) + "\n")
        guard.close()
        return 2
    if _force_dry_run() and _boot_cfg.mode != _BotMode.DRY_RUN:
        log.error("QPX_FORCE_DRY_RUN set but mode=%s — aborting before auth/network",
                  _boot_cfg.mode.value)
        guard.close()
        return 2
    if _boot_cfg.mode == _BotMode.LIVE_TRADING:
        _env_mode_error = QuantumPrimeX._insecure_env_file()
        if _env_mode_error:
            log.error("LIVE_TRADING blocked before auth/network: %s", _env_mode_error)
            print(f"\n[ABORT] {_env_mode_error}\n")
            guard.close()
            return 2
        _missing = _boot_cfg.require_live_credentials()
        if _missing:
            log.error("LIVE_TRADING missing credentials before auth/network: %s", _missing)
            print(f"\n[ABORT] LIVE_TRADING needs credentials in .env: {_missing}\n")
            guard.close()
            return 2
    if fresh_data:
        from database import reset_database
        bpath = reset_database()
        print(f"  FRESH DATA: all run history wiped — backup saved to {bpath}")
        fresh_logs = True   # a clean-history run gets clean logs too
    if fresh_logs:
        from logger import reset_logs
        cleared = reset_logs()
        print(f"  FRESH LOGS: cleared {len(cleared)} log files in logs/")

    # LIVE: seed bankroll from the REAL Polymarket USDC balance so sizing and the
    # risk breakers gate on actual capital, not the static STARTING_BANKROLL. Done
    # BEFORE the bot (and its config) are built. If unavailable, the bot may keep
    # collecting data but risk sizing fails closed until a refresh succeeds.
    # Read-only — never places an order.
    import os
    _live_balance = None
    if _get_config().mode == _BotMode.LIVE_TRADING:
        from live_balance import fetch_live_usdc_balance
        _bal = fetch_live_usdc_balance()
        if (_bal is not None and math.isfinite(float(_bal)) and _bal > 0):
            _live_balance = float(_bal)
            # The live wallet ALREADY reflects realized PnL. The dashboard shows
            # bankroll = starting + pnl, so seed starting = real_balance - recorded
            # PnL — otherwise prior losses are double-counted (once in the balance,
            # once in pnl) and the dashboard understates the real bankroll. This
            # also makes the seed reconstruct the ORIGINAL capital, stable across
            # restarts (bankroll always == real wallet, ROI uses the right base).
            _prior_pnl = 0.0
            try:
                from database import get_db as _get_db
                _rows = _get_db().settled_trades(official_only=True)
                _values = []
                for _row in _rows:
                    if _row["result"] not in ("WIN", "LOSS", "PUSH"):
                        continue
                    try:
                        _value = float(_row["pnl"] or 0.0)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(_value):
                        _values.append(_value)
                _prior_pnl = sum(_values)
            except Exception:  # noqa: BLE001
                _prior_pnl = 0.0
            _seed = round(_bal - _prior_pnl, 2)
            os.environ["STARTING_BANKROLL"] = f"{_seed:.2f}"
            import config as _config_mod
            _config_mod._CONFIG = None      # rebuild config so real balance propagates
            print(f"  LIVE BANKROLL: real USDC ${_bal:,.2f}  (start seed ${_seed:,.2f} "
                  f"backs out ${_prior_pnl:+.2f} recorded PnL -> dashboard = real wallet)")
            log.info("[balance] seeded start=$%.2f (real USDC $%.2f - recorded pnl $%.2f)",
                     _seed, _bal, _prior_pnl)
        else:
            if _bal is not None and math.isfinite(float(_bal)) and _bal == 0:
                _live_balance = 0.0
                print("  LIVE BANKROLL: wallet balance is $0.00 — orders blocked")
                log.warning("[balance] live wallet is empty; orders blocked")
            else:
                print("  LIVE BANKROLL: real-balance read unavailable — orders blocked "
                      "until a refresh succeeds")
                log.error("[balance] live bankroll unavailable; risk sizing locked")

    bot = QuantumPrimeX(dashboard_mode=dashboard_mode)
    if bot.cfg.mode == _BotMode.LIVE_TRADING and _live_balance is not None:
        bot.portfolio.set_live_balance(_live_balance)
    loop = asyncio.get_running_loop()
    _install_shutdown_handlers(loop, bot.request_stop)
    try:
        started = await bot.start()
        return 0 if started else 2
    finally:
        guard.close()


def _parse_args():
    import argparse
    import os
    choices = ["quant", "full", "compact", "focus", "debug", "none"]
    default_dashboard = os.getenv("QPX_DASHBOARD", "quant").strip().lower() or "quant"
    if default_dashboard not in choices:
        default_dashboard = "quant"
    parser = argparse.ArgumentParser(
        description="QUANTUM PRIME X — Hedge Edition")
    parser.add_argument("--dashboard", choices=choices, default=default_dashboard,
                        help="dashboard view mode, or 'none' for service/headless mode")
    parser.add_argument("--headless", action="store_true",
                        help="alias for --dashboard none; intended for VPS/systemd")
    parser.add_argument("--fresh-logs", action="store_true",
                        help="truncate all logs/ files at startup for a clean run")
    parser.add_argument("--fresh-data", action="store_true",
                        help="WIPE all DB history (backs up first) for a clean-history "
                             "run; implies --fresh-logs. Resets the edge-data clock to 0.")
    args = parser.parse_args()
    headless = args.headless or os.getenv("QPX_HEADLESS", "0").strip().lower() in (
        "1", "true", "yes", "on")
    dashboard = "none" if headless else args.dashboard
    return dashboard, args.fresh_logs, args.fresh_data


def _install_fast_event_loop() -> None:
    """Use uvloop when available on POSIX; retain native asyncio elsewhere."""
    import os
    if os.name != "posix":
        return
    try:
        import uvloop
    except Exception:  # noqa: BLE001 - optional; absent on Windows/dev
        return
    try:
        uvloop.install()
        log.info("[net] uvloop event loop active (low-latency mode)")
    except Exception as exc:  # noqa: BLE001 - never block startup on this
        log.warning("[net] uvloop present but not installed: %r", exc)


def _install_shutdown_handlers(loop, callback) -> None:
    """Install clean SIGTERM/Ctrl+C handling on POSIX and Windows."""
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, callback)
            continue
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        try:
            signal.signal(
                sig,
                lambda _signum, _frame, cb=callback: loop.call_soon_threadsafe(cb))
        except (OSError, RuntimeError, ValueError):
            log.debug("shutdown handler unavailable for signal %s", sig)


if __name__ == "__main__":
    try:
        _install_fast_event_loop()
        _dash, _fresh, _fresh_data = _parse_args()
        raise SystemExit(asyncio.run(_amain(_dash, _fresh, _fresh_data)))
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(0)
