"""
connection_check.py — Layered network diagnostics for QUANTUM PRIME X.

For each external endpoint the bot uses, this probes every network layer
independently so a failure can be attributed precisely:

    DNS  -> TCP -> TLS -> HTTP (REST)  or  WS upgrade (WebSocket)

and classifies the error source as one of:

    BOT     — a defect in this diagnostic / our code (exception in our logic)
    NETWORK — DNS or TCP failure (no route / firewall / offline)
    PROXY   — an egress proxy intercepted/denied (e.g. HTTP 403 + deny header,
              TLS interception, or a blocked WS upgrade despite TCP success)
    API     — endpoint reachable but returned an application error (4xx/5xx)
    OK      — fully reachable

READ-ONLY. Never signs, never trades. Safe to run anywhere.

Usage:  python connection_check.py
"""
from __future__ import annotations

import asyncio
import socket
import ssl
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

try:
    from config import get_config, now_et
    _FEEDS = get_config().feeds
    _STAMP = now_et().strftime("%Y-%m-%d %H:%M:%S ET")
except Exception:  # diagnostic must run even if config import fails
    _FEEDS = None
    import datetime
    _STAMP = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

TIMEOUT = 8.0
DENY_HEADERS = ("x-deny-reason", "x-blocked-by", "x-proxy-deny", "x-squid-error")


@dataclass
class Endpoint:
    name: str
    kind: str          # REST | WS
    url: str
    sub: str | None = None


@dataclass
class Result:
    name: str
    kind: str
    stages: dict = field(default_factory=dict)   # stage -> (ok, detail, ms)
    source: str = "?"

    def line(self, stage: str) -> str:
        if stage not in self.stages:
            return f"    {stage:5} —"
        ok, detail, ms = self.stages[stage]
        tag = "OK " if ok else "FAIL"
        return f"    {stage:5} {tag} ({ms:.0f}ms) {detail}"


def _split(url: str) -> tuple[str, str, int, str, bool]:
    p = urlparse(url)
    scheme = p.scheme.lower()
    if scheme not in {"http", "https", "ws", "wss"}:
        raise ValueError(f"unsupported or missing URL scheme: {scheme or '(none)'}")
    host = p.hostname
    if not host:
        raise ValueError("URL hostname is missing")
    try:
        port = p.port or (443 if scheme in ("https", "wss") else 80)
    except ValueError as exc:
        raise ValueError(f"invalid URL port: {exc}") from exc
    path = p.path or "/"
    if p.query:
        path += "?" + p.query
    secure = scheme in ("https", "wss")
    return scheme, host, port, path, secure


def _dns(host: str):
    t0 = time.perf_counter()
    try:
        infos = socket.getaddrinfo(host, None)
        ms = (time.perf_counter() - t0) * 1000
        ip = infos[0][4][0]
        return True, f"-> {ip}", ms
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}", (time.perf_counter() - t0) * 1000


def _tcp(host: str, port: int):
    t0 = time.perf_counter()
    try:
        # connect to a single resolved address with a hard per-socket timeout
        addr = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)[0]
        s = socket.socket(addr[0], socket.SOCK_STREAM)
        s.settimeout(TIMEOUT)
        s.connect(addr[4])
        s.close()
        return True, f":{port}", (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}", (time.perf_counter() - t0) * 1000


def _tls(host: str, port: int):
    t0 = time.perf_counter()
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, port), timeout=TIMEOUT) as raw:
            with ctx.wrap_socket(raw, server_hostname=host) as tls:
                ver = tls.version()
                return True, f"{ver}", (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}", (time.perf_counter() - t0) * 1000


def _http(host: str, port: int, path: str, secure: bool):
    import http.client
    t0 = time.perf_counter()
    try:
        conn = (http.client.HTTPSConnection(host, port, timeout=TIMEOUT) if secure
                else http.client.HTTPConnection(host, port, timeout=TIMEOUT))
        conn.request("GET", path, headers={"User-Agent": "qpx-conncheck/1.0"})
        resp = conn.getresponse()
        resp.read(256)  # drain
        headers = {k.lower(): v for k, v in resp.getheaders()}
        deny = next((f"{h}={headers[h]}" for h in DENY_HEADERS if h in headers), None)
        conn.close()
        detail = f"HTTP {resp.status}" + (f" [{deny}]" if deny else "")
        return (200 <= resp.status < 300), detail, (time.perf_counter() - t0) * 1000, resp.status, deny
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}", (time.perf_counter() - t0) * 1000, None, None


async def _ws(url: str, sub: str | None):
    import websockets

    async def _do():
        async with websockets.connect(url, open_timeout=TIMEOUT, close_timeout=3) as ws:
            if sub:
                await ws.send(sub)
            msg = await asyncio.wait_for(ws.recv(), timeout=TIMEOUT)
            return len(msg)

    t0 = time.perf_counter()
    try:
        n = await asyncio.wait_for(_do(), timeout=TIMEOUT + 2)
        return True, f"upgraded, first msg {n}B", (time.perf_counter() - t0) * 1000, None
    except Exception as exc:  # noqa: BLE001
        status = getattr(exc, "status_code", None) or getattr(
            getattr(exc, "response", None), "status_code", None)
        detail = f"{type(exc).__name__}" + (f" {status}" if status else "")
        return False, detail, (time.perf_counter() - t0) * 1000, status


def _classify(kind: str, stages: dict, http_status=None, deny=None, ws_status=None) -> str:
    if not stages.get("DNS", (False,))[0]:
        return "NETWORK"
    if not stages.get("TCP", (False,))[0]:
        return "NETWORK"            # DNS ok but no TCP -> firewall / route / offline
    if "TLS" in stages and not stages["TLS"][0]:
        return "PROXY"              # TCP ok but TLS blocked -> interception / egress block
    if kind == "REST":
        if deny or http_status == 403:
            return "PROXY"          # reached HTTP layer but denied by an egress proxy
        if http_status and 200 <= http_status < 300:
            return "OK"
        if http_status:
            return "API"            # endpoint answered with an app error
        return "PROXY"              # no HTTP response despite TLS -> proxy swallowed it
    else:  # WS
        if stages.get("WS", (False,))[0]:
            return "OK"
        if ws_status in (403, 401, 407):
            return "PROXY"
        if ws_status:
            return "API"
        return "PROXY"              # TCP/TLS ok but upgrade failed/timed out -> egress block


async def probe(ep: Endpoint) -> Result:
    r = Result(ep.name, ep.kind)
    if ep.kind not in {"REST", "WS"}:
        r.stages["URL"] = (False, f"invalid endpoint kind {ep.kind!r}", 0.0)
        r.source = "BOT"
        return r
    try:
        scheme, host, port, path, secure = _split(ep.url)
        if ((ep.kind == "REST" and scheme not in {"http", "https"})
                or (ep.kind == "WS" and scheme not in {"ws", "wss"})):
            raise ValueError(f"{ep.kind} endpoint has incompatible {scheme} scheme")
    except (TypeError, ValueError) as exc:
        r.stages["URL"] = (False, str(exc), 0.0)
        r.source = "BOT"
        return r
    r.stages["DNS"] = _dns(host)
    if r.stages["DNS"][0]:
        r.stages["TCP"] = _tcp(host, port)
        if r.stages["TCP"][0] and secure:
            r.stages["TLS"] = _tls(host, port)
    http_status = deny = ws_status = None
    tls_ok = r.stages.get("TLS", (True,))[0]
    if r.stages.get("TCP", (False,))[0] and tls_ok:
        if ep.kind == "REST":
            ok, detail, ms, http_status, deny = _http(host, port, path, secure)
            r.stages["HTTP"] = (ok, detail, ms)
        else:
            ok, detail, ms, ws_status = await _ws(ep.url, ep.sub)
            r.stages["WS"] = (ok, detail, ms)
    r.source = _classify(ep.kind, r.stages, http_status, deny, ws_status)
    return r


async def main() -> None:
    f = _FEEDS
    gamma = f.polymarket_gamma_rest if f else "https://gamma-api.polymarket.com"
    clob = f.polymarket_clob_rest if f else "https://clob.polymarket.com"
    pm_ws = f.polymarket_ws if f else "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    pm_live_ws = f.polymarket_live_ws if f else "wss://ws-live-data.polymarket.com"
    bin_ws = f.binance_ws if f else "wss://stream.binance.com:9443/ws/btcusdt@trade"
    cb_ws = f.coinbase_ws if f else "wss://ws-feed.exchange.coinbase.com"
    okx_ws = f.okx_ws if f else "wss://ws.okx.com:8443/ws/v5/public"
    bybit_ws = f.bybit_ws if f else "wss://stream.bybit.com/v5/public/spot"
    kraken_ws = f.kraken_ws if f else "wss://ws.kraken.com/v2"
    bitfinex_ws = f.bitfinex_ws if f else "wss://api-pub.bitfinex.com/ws/2"
    bitstamp_ws = f.bitstamp_ws if f else "wss://ws.bitstamp.net"
    binance_perp_ws = (f.binance_futures_ws if f else
                       "wss://fstream.binance.com/ws/btcusdt@aggTrade")
    deribit_ws = f.deribit_ws if f else "wss://www.deribit.com/ws/api/v2"
    import json
    cb_sub = json.dumps({"type": "subscribe", "product_ids": ["BTC-USD"],
                         "channels": ["ticker"]})
    okx_sub = json.dumps({"id": "qpx-check", "op": "subscribe", "args": [{
        "channel": "trades", "instId": f.okx_symbol if f else "BTC-USDT"}]})
    bybit_sub = json.dumps({"op": "subscribe", "args": [
        f"publicTrade.{f.bybit_symbol if f else 'BTCUSDT'}"]})
    kraken_sub = json.dumps({"method": "subscribe", "params": {
        "channel": "trade", "symbol": [f.kraken_symbol if f else "BTC/USD"],
        "snapshot": False}})
    bitfinex_sub = json.dumps({"event": "subscribe", "channel": "trades",
                              "symbol": f.bitfinex_symbol if f else "tBTCUSD"})
    bitstamp_sub = json.dumps({"event": "bts:subscribe", "data": {
        "channel": f.bitstamp_channel if f else "live_trades_btcusd"}})
    deribit_sub = json.dumps({"jsonrpc": "2.0", "id": 73,
                              "method": "public/subscribe", "params": {
                                  "channels": [
                                      f"trades.{f.deribit_instrument if f else 'BTC-PERPETUAL'}.raw"]}})
    chainlink_sub = json.dumps({
        "action": "subscribe",
        "subscriptions": [{
            "topic": "crypto_prices_chainlink",
            "type": "*",
            "filters": json.dumps({"symbol": "btc/usd"}),
        }],
    })

    eps = [
        Endpoint("Polymarket-Gamma", "REST", f"{gamma}/markets?limit=1"),
        Endpoint("Polymarket-CLOB", "REST", f"{clob}/ok"),
        Endpoint("Polymarket-WS", "WS", pm_ws),
        Endpoint("Polymarket-Live-WS", "WS", pm_live_ws, chainlink_sub),
        Endpoint("Binance-REST", "REST", "https://api.binance.com/api/v3/time"),
        Endpoint("Binance-WS", "WS", bin_ws),
        Endpoint("Coinbase-WS", "WS", cb_ws, cb_sub),
        Endpoint("OKX-Spot-WS", "WS", okx_ws, okx_sub),
        Endpoint("Bybit-Spot-WS", "WS", bybit_ws, bybit_sub),
        Endpoint("Kraken-Spot-WS", "WS", kraken_ws, kraken_sub),
        Endpoint("Bitfinex-Spot-WS", "WS", bitfinex_ws, bitfinex_sub),
        Endpoint("Bitstamp-Spot-WS", "WS", bitstamp_ws, bitstamp_sub),
        Endpoint("Binance-Perp-WS", "WS", binance_perp_ws),
        Endpoint("Deribit-Perp-WS", "WS", deribit_ws, deribit_sub),
    ]

    print("=" * 70)
    print(f"QUANTUM PRIME X — NETWORK DIAGNOSTICS   {_STAMP}")
    print("=" * 70)
    results = await asyncio.gather(*(probe(e) for e in eps))
    counts = {}
    for r in results:
        print(f"\n{r.name}  [{r.kind}]")
        for stage in ("URL", "DNS", "TCP", "TLS", "HTTP", "WS"):
            if stage in r.stages:
                print(r.line(stage))
        print(f"    SOURCE: {r.source}")
        counts[r.source] = counts.get(r.source, 0) + 1

    print("\n" + "=" * 70)
    print("SUMMARY:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    ok = counts.get("OK", 0)
    if ok == len(eps):
        print("ALL ENDPOINTS REACHABLE — bot can run live data here.")
    elif counts.get("PROXY", 0) or counts.get("NETWORK", 0):
        print("EXTERNAL CONNECTIVITY BLOCKED BY ENVIRONMENT (PROXY/NETWORK), "
              "not a bot defect. Re-run on a host/VPS with open egress to "
              "the configured exchange and Polymarket domains.")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
