#!/usr/bin/env python3
"""Cross-platform bounded DRY_RUN/PAPER_TRADING soak launcher.

The launcher refuses LIVE_TRADING and always clears the real-order opt-in.  It
sends SIGTERM on POSIX or CTRL_BREAK on Windows, then enforces a bounded cleanup
deadline.  It never supplies credentials and doesn't inspect wallet material.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def _duration(args) -> float:
    if args.seconds is not None:
        return max(1.0, float(args.seconds))
    return max(1.0, float(args.hours) * 3600.0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a bounded non-live QPX soak and stop it cleanly")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--mode", choices=("DRY_RUN", "PAPER_TRADING"),
                        default="PAPER_TRADING")
    parser.add_argument("--simulate", action="store_true",
                        help="use the offline synthetic feed")
    parser.add_argument("--db-path")
    parser.add_argument("--log-dir")
    parser.add_argument("--event-dir")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    env = dict(os.environ)
    env.update({
        "BOT_MODE": args.mode,
        "QPX_ALLOW_LIVE": "0",
        "QPX_ALLOW_WALLET_AUTH": "0",
        "QPX_FORCE_DRY_RUN": "1" if args.mode == "DRY_RUN" else "0",
        "QPX_SIMULATE": "1" if args.simulate else "0",
        "QPX_HEADLESS": "1",
        "QPX_DASHBOARD": "none",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    for key, value in (
            ("QPX_DB_PATH", args.db_path), ("QPX_LOG_DIR", args.log_dir),
            ("QPX_EVENT_DIR", args.event_dir)):
        if value:
            env[key] = str(Path(value).expanduser().resolve())
    if env["BOT_MODE"] == "LIVE_TRADING" or env["QPX_ALLOW_LIVE"] == "1":
        raise SystemExit("refusing to launch a live-enabled soak")

    creationflags = 0
    start_new_session = False
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        start_new_session = True
    command = [sys.executable, "-B", str(root / "main.py"), "--headless"]
    process = subprocess.Popen(  # noqa: S603 - fixed local interpreter/script
        command, cwd=root, env=env, creationflags=creationflags,
        start_new_session=start_new_session)
    deadline = time.monotonic() + _duration(args)
    print(f"soak pid={process.pid} mode={args.mode} simulate={args.simulate} "
          f"duration={_duration(args):.0f}s")
    try:
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
    except KeyboardInterrupt:
        pass

    if process.poll() is None:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    code = int(process.returncode or 0)
    print(f"soak complete returncode={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
