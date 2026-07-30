"""
connectivity_check.py — Read-only Polymarket and global BTC feed probe.

Run this in an environment WITH network access to produce the live connection
report. It performs READ-ONLY probes (REST GET + a short WS read). It NEVER
signs, never places orders. It also confirms the safety lock blocks live orders.

Usage:
    python connectivity_check.py
"""
from __future__ import annotations

import asyncio
import time

from config import get_config, now_et
from safety import safety_status, guard_real_order, RealOrderBlocked


async def _probe_rest(name: str, url: str) -> dict:
    from http_client import aiohttp_session
    t0 = time.monotonic_ns()
    try:
        async with aiohttp_session(timeout=10) as s:
            async with s.get(url) as r:
                await r.read()
                ok = 200 <= r.status < 300
                return {"feed": name, "status": "OK" if ok else "BLOCKED",
                        "http": r.status,
                        "latency_ms": round((time.monotonic_ns() - t0) / 1e6, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"feed": name, "status": "UNREACHABLE", "error": type(exc).__name__,
                "latency_ms": round((time.monotonic_ns() - t0) / 1e6, 1)}


async def _probe_ws(name: str, url: str, sub: str | None = None) -> dict:
    from http_client import websocket_connect
    feeds = get_config().feeds
    t0 = time.monotonic_ns()
    try:
        async with websocket_connect(
                url, open_timeout=10, close_timeout=5,
                max_size=feeds.ws_max_frame_bytes,
                max_queue=feeds.ws_critical_queue,
                compression=None, ping_interval=None) as ws:
            if sub:
                await ws.send(sub)
            msg = await asyncio.wait_for(ws.recv(), timeout=8)
            return {"feed": name, "status": "OK", "first_msg_bytes": len(msg),
                    "latency_ms": round((time.monotonic_ns() - t0) / 1e6, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"feed": name, "status": "UNREACHABLE", "error": type(exc).__name__,
                "latency_ms": round((time.monotonic_ns() - t0) / 1e6, 1)}


async def main() -> None:
    from http_client import configure_process_proxy_policy
    configure_process_proxy_policy()
    cfg = get_config()
    f = cfg.feeds
    print("=" * 64)
    print(f"QUANTUM PRIME X — LIVE CONNECTIVITY PROBE  {now_et().strftime('%Y-%m-%d %H:%M:%S ET')}")
    print(f"SAFETY: {safety_status()}")
    print("=" * 64)

    # 1) safety lock proof — a real order attempt must raise
    try:
        guard_real_order("connectivity_check probe")
        print("  [WARN] safety guard did NOT raise — QPX_ALLOW_LIVE is set!")
    except RealOrderBlocked:
        print("  [PASS] safety lock active: real-order path raises RealOrderBlocked")

    # 2) read-only connectivity probes
    import json
    chainlink_sub = json.dumps({
        "action": "subscribe",
        "subscriptions": [{
            "topic": "crypto_prices_chainlink",
            "type": "*",
            "filters": json.dumps({"symbol": "btc/usd"}),
        }],
    })
    okx_sub = json.dumps({"id": "qpx-check", "op": "subscribe", "args": [{
        "channel": "trades", "instId": f.okx_symbol}]})
    bybit_sub = json.dumps({"op": "subscribe", "args": [
        f"publicTrade.{f.bybit_symbol}"]})
    kraken_sub = json.dumps({"method": "subscribe", "params": {
        "channel": "trade", "symbol": [f.kraken_symbol], "snapshot": False}})
    bitfinex_sub = json.dumps({"event": "subscribe", "channel": "trades",
                              "symbol": f.bitfinex_symbol})
    bitstamp_sub = json.dumps({"event": "bts:subscribe", "data": {
        "channel": f.bitstamp_channel}})
    deribit_sub = json.dumps({"jsonrpc": "2.0", "id": 73,
                              "method": "public/subscribe", "params": {
                                  "channels": [
                                      f"trades.{f.deribit_instrument}.raw"]}})
    probes = await asyncio.gather(
        _probe_rest("Polymarket-Gamma", f"{f.polymarket_gamma_rest}/markets?limit=1"),
        _probe_rest("Polymarket-CLOB", f"{f.polymarket_clob_rest}/ok"),
        _probe_rest("Binance-REST", "https://api.binance.com/api/v3/time"),
        _probe_ws("Binance-WS", f.binance_ws),
        _probe_ws("Coinbase-WS", f.coinbase_ws,
                  json.dumps({"type": "subscribe",
                              "product_ids": [f.coinbase_product], "channels": ["ticker"]})),
        _probe_ws("OKX-Spot-WS", f.okx_ws, okx_sub),
        _probe_ws("Bybit-Spot-WS", f.bybit_ws, bybit_sub),
        _probe_ws("Kraken-Spot-WS", f.kraken_ws, kraken_sub),
        _probe_ws("Bitfinex-Spot-WS", f.bitfinex_ws, bitfinex_sub),
        _probe_ws("Bitstamp-Spot-WS", f.bitstamp_ws, bitstamp_sub),
        _probe_ws("Binance-Perp-WS", f.binance_futures_ws),
        _probe_ws("Deribit-Perp-WS", f.deribit_ws, deribit_sub),
        _probe_ws("Polymarket-WS", f.polymarket_ws),
        _probe_ws("Polymarket-Live-WS", f.polymarket_live_ws, chainlink_sub),
    )
    print("\nCONNECTION REPORT:")
    for p in probes:
        print(f"  {p['feed']:20} {p['status']:12} {p.get('latency_ms','?')}ms "
              f"{p.get('error','')}{p.get('http','')}")
    reachable = sum(1 for p in probes if p["status"] == "OK")
    print(f"\n  {reachable}/{len(probes)} endpoints reachable")
    if reachable == 0:
        print("  >>> No live endpoints reachable from this environment. Run where "
              "network egress to the configured exchanges and Polymarket is permitted.")
    from http_client import close_http_clients
    await close_http_clients()


if __name__ == "__main__":
    asyncio.run(main())
