"""
vps_preflight.py - read-only VPS readiness checks for QUANTUM PRIME X.

This script never signs or places an order and does not mutate trading state.
A read-only balance check uses pre-issued L2 credentials, or performs a wallet
authentication signature only when its separate safety key is explicitly set.
Run it on a server before starting the bot under systemd.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import socket
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from config import DB_PATH, LOG_DIR, PROJECT_ROOT, BotMode, get_config, now_et
from safety import force_dry_run, safety_status


REQUIRED_IMPORTS = {
    "websockets": "websockets",
    "aiohttp": "aiohttp",
    "aiodns": "aiodns",
    "dotenv": "python-dotenv",
    "numpy": "numpy",
    "scipy": "scipy",
    "pyarrow": "pyarrow",
    "rich": "rich",
}
LIVE_IMPORTS = {
    "py_clob_client_v2": "py-clob-client-v2",
}
AUDITED_CLOB_VERSION = "1.1.0"


class Report:
    def __init__(self, strict: bool = False) -> None:
        self.strict = strict
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def ok(self, msg: str) -> None:
        print(f"[OK]   {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"[WARN] {msg}")

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"[FAIL] {msg}")

    def exit_code(self) -> int:
        if self.failures:
            return 1
        if self.strict and self.warnings:
            return 2
        return 0


def _has_import(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _check_imports(report: Report, live: bool) -> None:
    for mod, pkg in REQUIRED_IMPORTS.items():
        if _has_import(mod):
            report.ok(f"package import available: {pkg}")
        else:
            report.fail(f"missing package: {pkg} (run: python -m pip install -r requirements.txt)")
    for mod, pkg in LIVE_IMPORTS.items():
        if _has_import(mod):
            report.ok(f"live package import available: {pkg}")
        elif live:
            report.fail(f"missing live package: {pkg}")
        else:
            report.warn(f"live-only package not importable: {pkg}")
    if _has_import("py_clob_client_v2"):
        try:
            installed = metadata.version("py-clob-client-v2")
        except metadata.PackageNotFoundError:
            report.fail("py-clob-client-v2 import exists but package metadata is missing")
        else:
            if installed != AUDITED_CLOB_VERSION:
                report.fail(
                    f"py-clob-client-v2 {installed} installed; audited release is "
                    f"{AUDITED_CLOB_VERSION} (reinstall requirements.txt)")
            else:
                report.ok(f"audited CLOB client version: {installed}")
        try:
            from py_clob_client_v2.client import ClobClient
            from py_clob_client_v2.clob_types import (
                AssetType, BalanceAllowanceParams, MarketOrderArgs, OrderType)
            from py_clob_client_v2.config import get_contract_config
            from py_clob_client_v2.order_utils import ExchangeOrderBuilderV2
            required_methods = (
                "create_or_derive_api_key", "set_api_creds", "get_tick_size",
                "get_neg_risk", "get_balance_allowance", "create_market_order",
                "post_order", "get_order", "get_open_orders", "get_trades")
            missing = [name for name in required_methods
                       if not callable(getattr(ClobClient, name, None))]
            if missing:
                report.fail(f"CLOB client API surface missing: {', '.join(missing)}")
            elif not all((AssetType, BalanceAllowanceParams,
                          MarketOrderArgs, OrderType,
                          callable(get_contract_config),
                          callable(getattr(ExchangeOrderBuilderV2,
                                           "build_order_typed_data", None)),
                          callable(getattr(ExchangeOrderBuilderV2,
                                           "build_order_hash", None)))):
                report.fail("CLOB client order types are unavailable")
            else:
                report.ok("CLOB client order/hash/reconciliation API surface verified")
        except Exception as exc:  # noqa: BLE001
            report.fail(f"CLOB client API import failed: {type(exc).__name__}: {exc}")


def _check_writable(report: Report, path: Path, label: str) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix="qpx-preflight-", dir=path, delete=True) as tmp:
            tmp.write(b"ok")
            tmp.flush()
        report.ok(f"{label} writable: {path}")
    except Exception as exc:  # noqa: BLE001
        report.fail(f"{label} not writable: {path} ({type(exc).__name__}: {exc})")


def _check_single_instance_port(report: Report, port: int = 47391) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("127.0.0.1", port))
        report.ok(f"single-instance port available: 127.0.0.1:{port}")
    except OSError as exc:
        report.fail(f"single-instance port already in use: 127.0.0.1:{port} ({exc})")
    finally:
        sock.close()


def run_local_checks(report: Report, check_instance: bool = True) -> None:
    cfg = get_config()
    live = cfg.mode == BotMode.LIVE_TRADING

    print("=" * 72)
    print(f"QUANTUM PRIME X VPS PREFLIGHT  {now_et().strftime('%Y-%m-%d %H:%M:%S ET')}")
    print("=" * 72)
    print(f"project: {PROJECT_ROOT}")
    print(f"mode:    {cfg.mode.value}")
    print(f"safety:  {safety_status()}")

    config_errors = cfg.validation_errors()
    if config_errors:
        for error in config_errors:
            report.fail(f"invalid configuration: {error}")
    else:
        report.ok("configuration ranges and lifecycle ordering are valid")

    if sys.version_info < (3, 10):
        report.fail(f"Python >=3.10 required, got {sys.version.split()[0]}")
    else:
        report.ok(f"Python version: {sys.version.split()[0]}")

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        report.ok(f".env present: {env_path}")
    else:
        report.warn(".env missing; copy .env.example to .env before live/paper service runs")

    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0:
        report.warn("running as root; systemd service should use a dedicated qpx user")

    if force_dry_run() and cfg.mode != BotMode.DRY_RUN:
        report.fail("QPX_FORCE_DRY_RUN=1 requires BOT_MODE=DRY_RUN")

    if live:
        missing = cfg.require_live_credentials()
        if missing:
            report.fail(f"LIVE_TRADING missing credentials: {missing}")
        else:
            report.ok("LIVE_TRADING credentials present")
        if not safety_status()["live_allowed"]:
            report.warn("BOT_MODE=LIVE_TRADING but QPX_ALLOW_LIVE!=1; service will not place orders")
        from execution_model_v2 import ExecutionModelV2
        from probability_model import ProbabilityModel
        probability = ProbabilityModel(cfg.learning.model_artifact)
        execution = ExecutionModelV2(cfg.learning.execution_artifact)
        probability_ok = (cfg.learning.model_mode == "VALIDATED"
                          and probability.live_approved
                          and not probability.is_stale(cfg.learning.artifact_max_age_days))
        execution_ok = (execution.live_approved
                        and not execution.is_stale(cfg.learning.artifact_max_age_days))
        probability_promotion = str(probability.metadata.get("promotion_id") or "")
        execution_promotion = str(execution.metadata.get("promotion_id") or "")
        pair_ok = bool(probability_promotion
                       and probability_promotion == execution_promotion)
        if probability_ok and execution_ok and pair_ok:
            report.ok("validated outcome + execution artifacts are fresh and promoted")
        else:
            message = ("model lock active "
                       f"(mode={cfg.learning.model_mode}, outcome={probability_ok}, "
                       f"execution={execution_ok}, promotion_pair={pair_ok}); no live orders")
            if safety_status()["live_allowed"]:
                report.fail(message)
            else:
                report.warn(message)
        # Verify the REAL bankroll the bot seeds from — confirms the balance read
        # works AND that sizing / daily-loss breaker gate on real capital, not $1000.
        try:
            from live_balance import fetch_live_usdc_balance
            _bal = fetch_live_usdc_balance()
        except Exception:  # noqa: BLE001
            _bal = None
        if _bal is not None and _bal > 0:
            report.ok(f"LIVE bankroll (real USDC): ${_bal:,.2f} — sizing/breakers gate on this")
        else:
            message = ("LIVE wallet is empty" if _bal == 0
                       else "LIVE balance read unavailable")
            report.warn(f"{message} — real-money sizing remains locked until a "
                        "positive authoritative balance is read")
    else:
        report.ok("not in LIVE_TRADING mode; real orders remain safety-blocked")

    _check_imports(report, live=live)
    _check_writable(report, LOG_DIR, "log directory")
    _check_writable(report, DB_PATH.parent, "database directory")
    _check_writable(report, cfg.learning.event_dir, "event-recording directory")
    if check_instance:
        _check_single_instance_port(report)
    else:
        report.warn("single-instance port check skipped")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QPX VPS readiness preflight")
    parser.add_argument("--network", action="store_true",
                        help="also run read-only external network diagnostics")
    parser.add_argument("--strict", action="store_true",
                        help="exit nonzero on warnings as well as failures")
    parser.add_argument("--skip-instance-check", action="store_true",
                        help="do not fail if another bot is already running locally")
    return parser.parse_args()


async def amain() -> int:
    args = parse_args()
    report = Report(strict=args.strict)
    run_local_checks(report, check_instance=not args.skip_instance_check)

    if args.network:
        print("\n" + "=" * 72)
        print("READ-ONLY NETWORK DIAGNOSTICS")
        print("=" * 72)
        from connection_check import main as network_main
        await network_main()

    print("\n" + "=" * 72)
    print(f"SUMMARY: failures={len(report.failures)} warnings={len(report.warnings)}")
    if report.failures:
        for msg in report.failures:
            print(f"  FAIL: {msg}")
    if report.warnings:
        for msg in report.warnings:
            print(f"  WARN: {msg}")
    print("=" * 72)
    return report.exit_code()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
