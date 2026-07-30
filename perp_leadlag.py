"""
perp_leadlag.py — Does the Binance BTC PERP lead SPOT? (fast live probe)

Captures a short live window of Binance spot and USDT-M perpetual aggTrades,
forward-fills both onto a fine uniform grid, and cross-correlates their returns:

    corr( perp_ret[t] , spot_ret[t+k] )

Peak at k>0  => PERP LEADS SPOT by k -> a leading signal worth wiring into the
               bot (perps usually move before spot; that lead is the edge).
Peak at k<=0 => no lead -> drop the perp idea.

This is spot-vs-perp only (both feeds are free and immediate). If the perp leads
spot here, the next step is to log perp into prediction_samples and run the same
test against the Polymarket price. Run from Amsterdam VPS (no US geo-block).

Run:  python perp_leadlag.py [seconds] [bin_ms]     (defaults 180, 250)
"""
from __future__ import annotations

import asyncio
import json
import sys
import time

import numpy as np

# Bybit (both sides, same venue/clock) — Binance futures (fstream) is blocked
# from the VPS datacenter IP, so we use Bybit spot vs Bybit linear perp.
SPOT_URL = "wss://stream.bybit.com/v5/public/spot"
PERP_URL = "wss://stream.bybit.com/v5/public/linear"
_SUB = {"op": "subscribe", "args": ["publicTrade.BTCUSDT"]}


async def _collect(url: str, events: list, stop_at: float, label: str) -> None:
    """Append (trade_time_ms, price) from Bybit publicTrade until stop_at."""
    import websockets
    try:
        async with websockets.connect(url, open_timeout=10, ping_interval=15,
                                      close_timeout=5) as ws:
            await ws.send(json.dumps(_SUB))
            while time.time() < stop_at:
                remaining = stop_at - time.time()
                if remaining <= 0:
                    break
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=remaining + 1)
                except asyncio.TimeoutError:
                    break
                try:
                    m = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if not (isinstance(m, dict)
                        and str(m.get("topic", "")).startswith("publicTrade")):
                    continue
                for d in m.get("data") or []:
                    try:
                        events.append((int(d["T"]), float(d["p"])))
                    except (KeyError, ValueError, TypeError):
                        continue
    except Exception as e:  # noqa: BLE001 — probe must report, not crash
        print(f"  [warn] {label} stream error: {type(e).__name__}: {e}")


def _grid_returns(events: list, t0: int, t1: int, bin_ms: int) -> np.ndarray:
    """Forward-fill last price onto [t0, t1) grid, return per-bin log returns."""
    events.sort()
    et = [e[0] for e in events]
    ep = [e[1] for e in events]
    grid = np.arange(t0, t1, bin_ms)
    px = np.full(len(grid), np.nan)
    idx = 0
    last = None
    for i, g in enumerate(grid):
        while idx < len(et) and et[idx] <= g:
            last = ep[idx]
            idx += 1
        if last is not None:
            px[i] = last
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.diff(np.log(px))


def _xcorr(a: np.ndarray, b: np.ndarray, k: int):
    """corr(a[t], b[t+k]) over the overlap, ignoring NaNs."""
    n = len(a)
    if k >= 0:
        x, y = a[: n - k] if k > 0 else a, b[k:]
    else:
        x, y = a[-k:], b[: n + k]
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 30:
        return None, len(x)
    if x.std() == 0 or y.std() == 0:
        return 0.0, len(x)
    return float(np.corrcoef(x, y)[0, 1]), len(x)


async def main() -> None:
    dur = int(sys.argv[1]) if len(sys.argv) > 1 else 180
    bin_ms = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    stop_at = time.time() + dur
    spot: list = []
    perp: list = []
    print(f"capturing {dur}s of Bybit spot + perp trades (bin {bin_ms}ms) ...")
    await asyncio.gather(
        _collect(SPOT_URL, spot, stop_at, "spot"),
        _collect(PERP_URL, perp, stop_at, "perp"),
    )
    print(f"trades captured — spot={len(spot)}  perp={len(perp)}")
    if len(spot) < 50 or len(perp) < 50:
        print("too few trades — run longer at an active time: python perp_leadlag.py 300")
        return

    t0 = max(spot[0][0], perp[0][0])
    t1 = min(spot[-1][0], perp[-1][0])
    if t1 - t0 < 30_000:
        print("overlap window too short — try a longer capture.")
        return
    sr = _grid_returns(spot, t0, t1, bin_ms)
    pr = _grid_returns(perp, t0, t1, bin_ms)

    max_lag = int(round(2000 / bin_ms))          # +/- 2 seconds
    print(f"\nCROSS-CORRELATION  corr( perp_ret[t] , spot_ret[t+k] )   bin={bin_ms}ms")
    print("  k>0 = PERP LEADS SPOT (edge) | k=0 = together | k<0 = spot leads")
    best = (0, -9.0)
    for k in range(-max_lag, max_lag + 1):
        c, n = _xcorr(pr, sr, k)
        secs = k * bin_ms / 1000.0
        if c is None:
            print(f"   {secs:+.2f}s   (too few, n={n})")
            continue
        bar = "#" * int(abs(c) * 50)
        print(f"   {secs:+.2f}s   {c:+.3f}  n={n:4}  {bar}")
        if c > best[1]:
            best = (k, c)
    peak_s = best[0] * bin_ms / 1000.0
    print(f"\nPEAK at k={peak_s:+.2f}s  (corr {best[1]:+.3f})")
    if best[0] > 0 and best[1] > 0.10:
        print("=> PERP LEADS SPOT. Worth wiring perp into the bot and testing vs Polymarket.")
    else:
        print("=> no usable perp lead at this resolution. Perp directional edge unlikely.")


if __name__ == "__main__":
    asyncio.run(main())
