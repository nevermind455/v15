#!/usr/bin/env python3
"""Deterministic offline resilience benchmark; never opens an exchange socket."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_TMP = tempfile.TemporaryDirectory(prefix="qpx-fault-bench-")
os.environ.update({
    "BOT_MODE": "DRY_RUN", "QPX_SIMULATE": "1", "QPX_ALLOW_LIVE": "0",
    "QPX_ALLOW_WALLET_AUTH": "0",
    "QPX_DB_PATH": str(Path(_TMP.name) / "fault.db"),
    "QPX_LOG_DIR": str(Path(_TMP.name) / "logs"),
    "QPX_EVENT_DIR": str(Path(_TMP.name) / "events"),
})


def _summary(samples: list[int]) -> dict[str, float | int]:
    ordered = sorted(samples)
    if not ordered:
        return {"count": 0}

    def pct(q: float) -> float:
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * q))] / 1000

    return {
        "count": len(ordered),
        "median_us": round(statistics.median(ordered) / 1000, 3),
        "p95_us": round(pct(0.95), 3),
        "p99_us": round(pct(0.99), 3),
        "max_us": round(max(ordered) / 1000, 3),
    }


class BurstSocket:
    def __init__(self, frames: list[str]) -> None:
        self.frames = iter(frames)

    async def recv(self) -> str:
        try:
            return next(self.frames)
        except StopIteration:
            await asyncio.sleep(60)
            raise AssertionError("unreachable")


async def main() -> int:
    from data_department import DataDepartment
    from latency_metrics import event_loop_lag_monitor, get_latency_registry
    from ws_runtime import ReconnectBackoff, get_ws_runtime, validate_text_frame

    get_latency_registry().reset()
    get_ws_runtime().reset()
    department = DataDepartment()
    now_ms = int(time.time() * 1000)
    samples = []
    accepted = 0
    for identifier in range(1, 2001):
        frame = json.dumps({
            "p": "68000", "q": "0.001", "m": bool(identifier & 1),
            "t": identifier, "T": now_ms, "E": now_ms,
        }, separators=(",", ":"))
        start = time.monotonic_ns()
        accepted += int(await department._on_binance_trade(frame))
        samples.append(time.monotonic_ns() - start)
        if identifier % 250 == 0:
            await department._on_binance_trade(frame)  # exact duplicate
            await department._on_binance_trade("{")   # malformed JSON
            future = json.dumps({
                "p": "68000", "q": "0.001", "m": False,
                "t": identifier + 1, "T": now_ms + 60_000,
                "E": now_ms + 60_000,
            })
            await department._on_binance_trade(future)

    validate_text_frame(
        b"x" * (department.feeds.ws_max_frame_bytes + 1),
        department.feeds.ws_max_frame_bytes, "fault", get_ws_runtime())

    newest = await department._recv_live_edge(
        BurstSocket([str(i) for i in range(500)]), 1.0,
        coalesce=True, drain_ms=25.0, feed="fault_snapshot")

    department.set_pm_tokens("FAULT-UP", "FAULT-DOWN")
    delta_without_base = department._parse_pm(json.dumps({
        "event_type": "price_change",
        "price_changes": [{"asset_id": "FAULT-UP", "side": "SELL",
                           "price": "0.51", "size": "10"}],
    }))

    stop = asyncio.Event()
    lag_task = asyncio.create_task(event_loop_lag_monitor(stop, 0.005))
    await asyncio.sleep(0.01)
    time.sleep(0.025)
    await asyncio.sleep(0.01)
    stop.set()
    await lag_task

    backoff = ReconnectBackoff(1.0, 8.0, 0.0, 3)
    reconnect_delays = [backoff.next_delay() for _ in range(6)]
    backoff.connected()
    recovery_reset = [backoff.valid_data() for _ in range(3)]

    result = {
        "safe_mode": {
            "mode": os.environ["BOT_MODE"],
            "allow_live": os.environ["QPX_ALLOW_LIVE"],
            "wallet_auth": os.environ["QPX_ALLOW_WALLET_AUTH"],
        },
        "valid_trades_accepted": accepted,
        "trade_processing": _summary(samples),
        "newest_snapshot": newest,
        "delta_without_base_accepted": delta_without_base,
        "pm_resync_required": department._pm_resync_required,
        "reconnect_delays_seconds": reconnect_delays,
        "recovery_reset_after_messages": recovery_reset,
        "runtime": department.ws_metrics_snapshot(),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    _TMP.cleanup()
    return 0 if (accepted == 2000 and newest == "499"
                 and not delta_without_base and department._pm_resync_required
                 and recovery_reset == [False, False, True]) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
