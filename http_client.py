"""HTTP/network client helpers for resilient REST and WebSocket calls.

Aiohttp and websockets normally use the operating system resolver. When
Windows/system DNS is unavailable ("Could not contact DNS servers"), the
optional aiodns/c-ares resolver can query configured DNS servers directly by IP.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import ipaddress
import os
import socket
import time as _time
from typing import AsyncIterator, Any
from urllib.parse import urlparse

from config import get_config
from logger import get_logger

log = get_logger("system")

_DNS_WARNED = False
_DNS_ACTIVE_LOGGED = False
_DNS_FALLBACK_LOGGED: set[str] = set()
_WS_DNS_CACHE: dict[str, tuple[tuple[str, ...], float]] = {}
_WS_DNS_CURSOR: dict[str, int] = {}
_WS_DNS_LOGGED: set[str] = set()
_WS_DNS_FAILURE_LOGGED: set[str] = set()
_PROXY_POLICY_APPLIED = False
_HTTP_SESSIONS: dict[tuple[asyncio.AbstractEventLoop, float | None], object] = {}
_HTTP_SESSION_LOCKS: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}
_PROXY_ENV_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    "http_proxy", "https_proxy", "all_proxy",
)


def _nameservers(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


class _FallbackResolver:
    """Use Windows/OS DNS first, then configured direct resolvers.

    aiohttp accepts one resolver per connector. Selecting ``AsyncResolver``
    outright made a transient c-ares/UDP failure fatal even when Windows DNS
    was healthy. This composite keeps the system resolver as the primary path
    and uses the configured IP resolvers only for the failure it was intended
    to cover.
    """

    def __init__(self, aiohttp_module: Any, servers: list[str]) -> None:
        self._system = aiohttp_module.ThreadedResolver()
        self._direct = None
        if servers:
            try:
                self._direct = aiohttp_module.AsyncResolver(nameservers=servers)
                _log_dns_active(servers)
            except Exception as exc:  # noqa: BLE001 - aiodns may be absent
                _warn_dns_unavailable(exc)

    async def resolve(self, host: str, port: int = 0,
                      family: socket.AddressFamily = socket.AF_INET) -> list[Any]:
        try:
            return await self._system.resolve(host, port, family)
        except Exception as system_exc:  # noqa: BLE001 - independent DNS path
            if self._direct is None:
                raise
            try:
                result = await self._direct.resolve(host, port, family)
            except Exception as direct_exc:  # noqa: BLE001
                raise OSError(
                    f"DNS failed for {host} via OS and configured resolvers"
                ) from direct_exc
            if host not in _DNS_FALLBACK_LOGGED:
                _DNS_FALLBACK_LOGGED.add(host)
                log.warning("[net] OS DNS failed for %s (%r); direct DNS recovered",
                            host, system_exc)
            return result

    async def close(self) -> None:
        await self._system.close()
        if self._direct is not None:
            await self._direct.close()


@asynccontextmanager
async def aiohttp_session(timeout: float | None = None) -> AsyncIterator[object]:
    """Yield a reused aiohttp ClientSession with bounded DNS/connection pools.

    Set QPX_DNS_SERVERS="" to force the OS resolver only. With the default
    non-empty value, installing aiodns enables direct resolver queries to those
    DNS servers; without aiodns, this falls back cleanly to aiohttp's default.
    """
    session = await _shared_aiohttp_session(timeout)
    yield session


async def _shared_aiohttp_session(timeout: float | None = None):
    import aiohttp

    loop = asyncio.get_running_loop()
    normalized_timeout = None if timeout is None else max(0.1, float(timeout))
    key = (loop, normalized_timeout)
    lock = _HTTP_SESSION_LOCKS.setdefault(loop, asyncio.Lock())
    async with lock:
        existing = _HTTP_SESSIONS.get(key)
        if existing is not None and not existing.closed:
            return existing
        cfg = get_config().feeds
        servers = _nameservers(cfg.dns_nameservers)
        resolver = _FallbackResolver(aiohttp, servers) if servers else None
        family = socket.AF_INET if cfg.dns_force_ipv4 else 0
        connector = aiohttp.TCPConnector(
            resolver=resolver,
            ttl_dns_cache=cfg.dns_cache_ttl,
            family=family,
            limit=cfg.http_pool_limit,
            limit_per_host=cfg.http_pool_per_host,
            keepalive_timeout=cfg.http_keepalive_timeout,
        )
        kwargs = {"connector": connector,
                  "trust_env": cfg.proxy_mode == "AUTO"}
        if cfg.proxy_mode == "EXPLICIT":
            kwargs["proxy"] = cfg.proxy_url
        if normalized_timeout is not None:
            kwargs["timeout"] = aiohttp.ClientTimeout(total=normalized_timeout)
        session = aiohttp.ClientSession(**kwargs)
        _HTTP_SESSIONS[key] = session
        return session


async def prewarm_http_pool() -> None:
    """Create the current loop's DNS/HTTP pool without sending a request."""
    await _shared_aiohttp_session()


async def close_http_clients() -> None:
    """Close every pooled session owned by the current event loop."""
    loop = asyncio.get_running_loop()
    sessions = [session for (owner, _), session in list(_HTTP_SESSIONS.items())
                if owner is loop]
    for key in [key for key in _HTTP_SESSIONS if key[0] is loop]:
        _HTTP_SESSIONS.pop(key, None)
    _HTTP_SESSION_LOCKS.pop(loop, None)
    if sessions:
        await asyncio.gather(
            *(session.close() for session in sessions), return_exceptions=True)


@asynccontextmanager
async def websocket_connect(uri: str, **kwargs) -> AsyncIterator[object]:
    """Open a WebSocket with the same direct DNS fallback used for REST calls."""
    import websockets

    connect_kwargs = dict(kwargs)
    connect_kwargs.setdefault("proxy", websocket_proxy_value())
    overrides = await _websocket_dns_overrides(uri)
    for key, value in overrides.items():
        connect_kwargs.setdefault(key, value)
    async with websockets.connect(uri, **connect_kwargs) as ws:
        yield ws


def websocket_proxy_value() -> str | bool | None:
    """Return an explicit websockets 15 proxy policy.

    ``None`` disables environment discovery, ``True`` opts into it for non-live
    diagnostic use, and a string is a validated operator-supplied proxy URL.
    """
    cfg = get_config().feeds
    if cfg.proxy_mode == "EXPLICIT":
        return cfg.proxy_url
    if cfg.proxy_mode == "AUTO":
        return True
    return None


def configure_process_proxy_policy() -> str:
    """Apply the configured policy to this process before the CLOB SDK imports.

    The audited SDK owns a module-level httpx pool whose proxy mounts are created
    at import time.  Making the environment deterministic here prevents that pool
    from silently inheriting a desktop/VPS proxy.  This never changes OS, registry,
    firewall, or systemd configuration.
    """
    global _PROXY_POLICY_APPLIED
    cfg = get_config().feeds
    if cfg.proxy_mode == "DISABLED":
        for key in _PROXY_ENV_KEYS:
            os.environ.pop(key, None)
        result = "disabled"
    elif cfg.proxy_mode == "EXPLICIT":
        for key in _PROXY_ENV_KEYS:
            os.environ.pop(key, None)
        parsed = urlparse(cfg.proxy_url)
        try:
            proxy_port = parsed.port
        except ValueError:
            proxy_port = -1
        if (not parsed.hostname or proxy_port == -1
                or parsed.scheme.lower() not in {
                    "http", "https", "socks", "socks4", "socks4a",
                    "socks5", "socks5h"}):
            result = "invalid explicit proxy (blocked by preflight)"
            if not _PROXY_POLICY_APPLIED:
                _PROXY_POLICY_APPLIED = True
                log.error("[net] proxy policy: %s", result)
            return result
        # httpx honors HTTPS_PROXY for the CLOB HTTPS endpoint.  ALL_PROXY also
        # covers SOCKS URLs when the operator explicitly selected one.
        os.environ["HTTPS_PROXY"] = cfg.proxy_url
        os.environ["ALL_PROXY"] = cfg.proxy_url
        result = (f"explicit {parsed.scheme}://{parsed.hostname}:"
                  f"{proxy_port or 'default'}")
    else:
        result = "automatic environment discovery"
    if not _PROXY_POLICY_APPLIED:
        _PROXY_POLICY_APPLIED = True
        log.info("[net] proxy policy: %s", result)
    return result


async def _websocket_dns_overrides(uri: str) -> dict[str, object]:
    # A proxy owns the TCP destination and DNS policy. Supplying a pre-resolved
    # origin address alongside it can bypass proxy routing or confuse CONNECT.
    if get_config().feeds.proxy_mode != "DISABLED":
        return {}
    parsed = urlparse(uri)
    host = parsed.hostname
    if not host or _is_ip_literal(host):
        return {}
    if parsed.scheme not in ("ws", "wss"):
        return {}
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    resolved = await _resolve_ws_host(host)
    if not resolved:
        return {}
    overrides: dict[str, object] = {"host": resolved, "port": port}
    if parsed.scheme == "wss":
        # Keep TLS SNI/cert verification on the original hostname while the TCP
        # dial goes to the cached IP.
        overrides["server_hostname"] = host
    return overrides


async def _resolve_ws_host(host: str) -> str | None:
    cfg = get_config().feeds
    servers = _nameservers(cfg.dns_nameservers)
    if not servers:
        return None

    now = _time.monotonic()
    cached = _WS_DNS_CACHE.get(host)
    if cached and cached[1] > now:
        return _next_ws_address(host, cached[0])

    addresses: list[str] = []
    system_exc: Exception | None = None
    try:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(
            host, None,
            family=socket.AF_INET if cfg.dns_force_ipv4 else socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )
        addresses = _unique_addresses(info[4][0] for info in infos)
        if not addresses:
            raise OSError(f"no addresses for {host}")
    except Exception as exc:  # noqa: BLE001 - direct DNS is independent fallback
        system_exc = exc

    if not addresses:
        try:
            import aiodns

            resolver = aiodns.DNSResolver(nameservers=servers)
            result = await resolver.gethostbyname(host, socket.AF_INET)
            addresses = _unique_addresses(
                getattr(result, "addresses", []) or [])
            if not addresses:
                raise OSError(f"no A records for {host}")
            if host not in _DNS_FALLBACK_LOGGED:
                _DNS_FALLBACK_LOGGED.add(host)
                log.warning("[net] OS WS DNS failed for %s (%r); direct DNS recovered",
                            host, system_exc)
        except Exception as exc:  # noqa: BLE001 - stale cache or normal WS DNS
            if isinstance(exc, ImportError):
                _warn_dns_unavailable(exc)
            if cached:
                if host not in _WS_DNS_FAILURE_LOGGED:
                    _WS_DNS_FAILURE_LOGGED.add(host)
                    log.warning(
                        "[net] WS DNS refresh failed for %s (OS=%r, direct=%r); "
                        "rotating stale cache %s",
                        host, system_exc, exc, ",".join(cached[0]))
                return _next_ws_address(host, cached[0])
            if host not in _WS_DNS_FAILURE_LOGGED:
                _WS_DNS_FAILURE_LOGGED.add(host)
                log.warning(
                    "[net] WS DNS failed for %s (OS=%r, direct=%r); "
                    "letting websockets resolve it",
                    host, system_exc, exc)
            return None

    resolved = tuple(addresses)
    _WS_DNS_CACHE[host] = (
        resolved, now + max(1, int(cfg.dns_cache_ttl)))
    _WS_DNS_FAILURE_LOGGED.discard(host)
    if host not in _WS_DNS_LOGGED:
        _WS_DNS_LOGGED.add(host)
        log.info("[net] WS DNS resolved %s -> %s", host, ",".join(resolved))
    return _next_ws_address(host, resolved)


def _unique_addresses(values) -> list[str]:
    result: list[str] = []
    for value in values:
        address = str(value or "").strip()
        if address and address not in result:
            result.append(address)
    return result


def _next_ws_address(host: str, addresses: tuple[str, ...]) -> str | None:
    """Round-robin cached A records so reconnects don't stick to one bad edge."""
    if not addresses:
        return None
    cursor = _WS_DNS_CURSOR.get(host, 0)
    _WS_DNS_CURSOR[host] = cursor + 1
    return addresses[cursor % len(addresses)]


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _log_dns_active(servers: list[str]) -> None:
    global _DNS_ACTIVE_LOGGED
    if not _DNS_ACTIVE_LOGGED:
        _DNS_ACTIVE_LOGGED = True
        log.info("[net] using aiohttp DNS resolver via %s", ",".join(servers))


def _warn_dns_unavailable(exc: Exception) -> None:
    global _DNS_WARNED
    if not _DNS_WARNED:
        _DNS_WARNED = True
        log.warning("[net] QPX_DNS_SERVERS configured but aiodns resolver is unavailable "
                    "(%r); install aiodns or set QPX_DNS_SERVERS= to use OS DNS only", exc)
