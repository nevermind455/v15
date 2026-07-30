#!/usr/bin/env python3
"""Deterministic offline WebSocket-path benchmark for baseline/patched QPX trees.

No sockets, credentials, wallet operations, or order methods are used.  Run each
project in a fresh process so module singletons and environment-derived config
cannot leak between comparisons.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time


def percentile(values: list[int], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = (len(ordered) - 1) * pct
    lo = int(rank)
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return (ordered[lo] + (ordered[hi] - ordered[lo]) * frac) / 1_000.0


def summary(samples_ns: list[int]) -> dict[str, float | int]:
    if not samples_ns:
        return {"count": 0, "median_us": 0.0, "p95_us": 0.0,
                "p99_us": 0.0, "max_us": 0.0}
    return {
        "count": len(samples_ns),
        "median_us": round(statistics.median(samples_ns) / 1_000.0, 3),
        "p95_us": round(percentile(samples_ns, 0.95), 3),
        "p99_us": round(percentile(samples_ns, 0.99), 3),
        "max_us": round(max(samples_ns, default=0) / 1_000.0, 3),
    }


class BurstSocket:
    def __init__(self, frames: list[str]) -> None:
        self.frames = iter(frames)

    async def recv(self) -> str:
        try:
            return next(self.frames)
        except StopIteration:
            await asyncio.sleep(3600)
            raise AssertionError("unreachable")


async def monitor_lag(stop: asyncio.Event, interval: float = 0.001) -> list[int]:
    samples: list[int] = []
    target = time.monotonic_ns() + int(interval * 1e9)
    while not stop.is_set():
        await asyncio.sleep(interval)
        now = time.monotonic_ns()
        samples.append(max(0, now - target))
        target = now + int(interval * 1e9)
    return samples


async def run(count: int) -> dict:
    from data_department import DataDepartment

    # The patched tree instruments a frame from socket receipt through shared
    # state. The baseline has no telemetry module; use the same wrapper as a
    # no-op there so both trees still receive byte-identical payloads.
    try:
        from latency_metrics import begin_ws_frame, end_ws_frame
    except ImportError:
        begin_ws_frame = end_ws_frame = None
    acceptance_observable = begin_ws_frame is not None

    async def invoke_async(feed, callback, frame):
        token = (begin_ws_frame(feed, time.monotonic_ns())
                 if begin_ws_frame is not None else None)
        try:
            return await callback(frame)
        finally:
            if token is not None:
                end_ws_frame(token)

    def invoke_sync(feed, callback, frame):
        token = (begin_ws_frame(feed, time.monotonic_ns())
                 if begin_ws_frame is not None else None)
        try:
            return callback(frame)
        finally:
            if token is not None:
                end_ws_frame(token)

    dept = DataDepartment()
    now_ms = int(time.time() * 1000)
    trade_samples: list[int] = []
    depth_samples: list[int] = []
    pm_samples: list[int] = []
    accepted_trades = 0
    accepted_depth = 0
    accepted_pm_deltas = 0

    # Warm parser/interpreter paths before collecting samples.
    for i in range(200):
        frame = json.dumps({"e": "trade", "E": now_ms, "T": now_ms,
                            "t": i + 1, "p": "68000.1", "q": "0.001",
                            "m": bool(i & 1)}, separators=(",", ":"))
        await invoke_async("binance", dept._on_binance_trade, frame)

    stop = asyncio.Event()
    lag_task = asyncio.create_task(monitor_lag(stop))
    wall_start = time.monotonic_ns()
    for i in range(count):
        frame = json.dumps({"e": "trade", "E": now_ms, "T": now_ms,
                            "t": i + 201, "p": f"{68000 + (i % 7) * 0.1:.1f}",
                            "q": "0.001", "m": bool(i & 1)},
                           separators=(",", ":"))
        start = time.monotonic_ns()
        accepted = await invoke_async("binance", dept._on_binance_trade, frame)
        trade_samples.append(time.monotonic_ns() - start)
        accepted_trades += int(bool(accepted))

    for i in range(count):
        frame = json.dumps({
            "lastUpdateId": i,
            "E": now_ms,
            "bids": [[f"{67999.9 - j * 0.1:.1f}", "1.0"] for j in range(10)],
            "asks": [[f"{68000.1 + j * 0.1:.1f}", "1.0"] for j in range(10)],
        }, separators=(",", ":"))
        start = time.monotonic_ns()
        accepted = await invoke_async(
            "binance_depth", dept._on_binance_depth, frame)
        depth_samples.append(time.monotonic_ns() - start)
        accepted_depth += int(bool(accepted))

    dept.set_pm_tokens("UP_TOKEN", "DOWN_TOKEN")
    invoke_sync("polymarket", dept._parse_pm, json.dumps([
        {"event_type": "book", "asset_id": "UP_TOKEN",
         "bids": [{"price": "0.49", "size": "100"}],
         "asks": [{"price": "0.51", "size": "100"}]},
        {"event_type": "book", "asset_id": "DOWN_TOKEN",
         "bids": [{"price": "0.48", "size": "100"}],
         "asks": [{"price": "0.52", "size": "100"}]},
    ], separators=(",", ":")))
    for i in range(count):
        price = 0.51 + (i % 3) * 0.001
        frame = json.dumps({
            "event_type": "price_change",
            "price_changes": [{"asset_id": "UP_TOKEN", "side": "SELL",
                                "price": f"{price:.3f}",
                                "size": f"{100 + i / 1000:.3f}",
                                "best_bid": "0.49", "best_ask": "0.51"}],
        }, separators=(",", ":"))
        start = time.monotonic_ns()
        accepted = invoke_sync("polymarket", dept._parse_pm, frame)
        pm_samples.append(time.monotonic_ns() - start)
        accepted_pm_deltas += int(bool(accepted))

    wall_ns = time.monotonic_ns() - wall_start
    # Let the watchdog observe any starvation accumulated during the burst.
    await asyncio.sleep(0.003)
    stop.set()
    lag_samples = await lag_task

    frames = [str(i) for i in range(100)]
    newest = await dept._recv_live_edge(
        BurstSocket(frames), 1.0, coalesce=True, drain_ms=20.0)
    kwargs = dept._ws_kwargs()
    metrics = getattr(dept, "ws_metrics_snapshot", lambda: {})()
    return {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "messages_per_case": count,
        "binance_trade": summary(trade_samples),
        "binance_depth": summary(depth_samples),
        "polymarket_delta": summary(pm_samples),
        "event_loop_lag": summary(lag_samples),
        "all_cases_wall_ms": round(wall_ns / 1e6, 3),
        # Legacy callbacks mutate state but return None, so the baseline cannot
        # prove per-message acceptance. Patched callbacks have a Boolean contract.
        "acceptance_observable": acceptance_observable,
        "accepted_trade_messages": (
            accepted_trades if acceptance_observable else None),
        "rejected_trade_messages": (
            count - accepted_trades if acceptance_observable else None),
        "accepted_depth_messages": (
            accepted_depth if acceptance_observable else None),
        "accepted_polymarket_deltas": (
            accepted_pm_deltas if acceptance_observable else None),
        "rolling_trade_tape_size": len(dept.data.trades),
        "latest_snapshot_frame": newest,
        "ws_max_queue": kwargs.get("max_queue"),
        "ws_max_size": kwargs.get("max_size"),
        "runtime_metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("--count", type=int, default=5000)
    args = parser.parse_args()
    project = args.project.resolve()
    if not (project / "data_department.py").is_file():
        raise SystemExit(f"not a QPX project: {project}")
    tmp = tempfile.TemporaryDirectory(prefix="qpx-bench-")
    os.environ.update({
        "BOT_MODE": "DRY_RUN",
        "QPX_SIMULATE": "1",
        "QPX_DB_PATH": str(Path(tmp.name) / "bench.db"),
        "QPX_LOG_DIR": str(Path(tmp.name) / "logs"),
        "QPX_EVENT_DIR": str(Path(tmp.name) / "events"),
    })
    sys.path.insert(0, str(project))
    result = asyncio.run(run(max(100, args.count)))
    print(json.dumps(result, sort_keys=True, indent=2))
    tmp.cleanup()


if __name__ == "__main__":
    main()
