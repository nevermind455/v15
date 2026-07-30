"""
config.py — Central configuration for QUANTUM PRIME X (Hedge Edition).

Single import surface for every department. Loads from .env, exposes the
ET timezone, execution modes, the 5-minute cycle lifecycle windows, feed
endpoints, and risk/quant parameters.

NEVER mix UTC and ET in user-facing output. Use `now_et()` / `to_et()` from
this module everywhere a timestamp is shown or logged.
"""
from __future__ import annotations

import math
import os
import warnings
import ipaddress
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent


def env_file_security_error(path: Path | None = None) -> str | None:
    """Return why an existing dotenv file is unsafe to load.

    The check intentionally happens before ``load_dotenv`` so an attacker cannot
    use an unsafe/symlinked file to select output paths or a proxy before live
    preflight runs. Windows ACL policy remains an operator check; here we still
    require a readable regular file and reject links.
    """
    import stat

    candidate = PROJECT_ROOT / ".env" if path is None else Path(path)
    if not candidate.exists() and not candidate.is_symlink():
        return None
    try:
        info = candidate.lstat()
    except OSError as exc:
        return f"cannot verify .env security: {type(exc).__name__}"
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        return ".env must be a regular, non-symlink file"
    if os.name != "posix":
        if not os.access(candidate, os.R_OK):
            return ".env is not readable by the bot process"
        return None
    mode = stat.S_IMODE(info.st_mode)
    if mode & (stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH):
        return (f".env is group/world accessible (mode {mode:o}); "
                "run 'chmod 600 .env' before live trading")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        return (f".env owner uid {info.st_uid} differs from process uid "
                f"{os.getuid()}")
    try:
        parent = candidate.parent.stat()
    except OSError as exc:
        return f"cannot verify .env directory security: {type(exc).__name__}"
    parent_mode = stat.S_IMODE(parent.st_mode)
    if parent_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return f".env directory is group/world writable (mode {parent_mode:o})"
    return None


try:
    from dotenv import load_dotenv
    # Only load this project's .env. The default python-dotenv search walks up
    # parent directories, which can accidentally import unrelated live-trading
    # credentials or unsafe knobs from a Desktop-level .env.
    _ENV_SECURITY_ERROR = env_file_security_error()
    if _ENV_SECURITY_ERROR:
        warnings.warn(
            f"Project .env was not loaded: {_ENV_SECURITY_ERROR}",
            RuntimeWarning, stacklevel=1)
    else:
        load_dotenv(PROJECT_ROOT / ".env")
except Exception as exc:  # dotenv optional; env vars may be set externally
    warnings.warn(
        f"Project .env could not be loaded ({type(exc).__name__}); using process environment only",
        RuntimeWarning, stacklevel=1)


# ----------------------------------------------------------------------------
# Time standard — America/New_York everywhere
# ----------------------------------------------------------------------------
ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

# Offset (seconds) added to the local clock to recover true/server time. The
# discovery layer measures this from the API's HTTP Date header and calls
# set_clock_offset(), so a drifting PC clock can't break market discovery
# (end_date_min filtering) or the countdown. Default 0 == use the local clock.
_CLOCK_OFFSET_S = 0.0
_CLOCK_SAFE = False
_CLOCK_CORROBORATED = False
_CLOCK_STATUS = "not yet corroborated"


def set_clock_offset(seconds: float) -> None:
    global _CLOCK_OFFSET_S
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return
    if math.isfinite(value):
        _CLOCK_OFFSET_S = value


def get_clock_offset() -> float:
    return _CLOCK_OFFSET_S


def set_clock_status(
        safe: bool, detail: str = "", *,
        corroborated: bool | None = None) -> None:
    global _CLOCK_SAFE, _CLOCK_CORROBORATED, _CLOCK_STATUS
    _CLOCK_SAFE = bool(safe)
    _CLOCK_CORROBORATED = (
        bool(safe) if corroborated is None else bool(corroborated))
    _CLOCK_STATUS = str(detail or ("corroborated" if safe else "unsafe"))[:240]


def clock_status() -> tuple[bool, str]:
    return _CLOCK_SAFE, _CLOCK_STATUS


def corrected_clock_status() -> tuple[bool, str]:
    """Whether server-corrected time is corroborated for non-live execution."""
    return _CLOCK_CORROBORATED, _CLOCK_STATUS


def now_et() -> datetime:
    """Current time as a timezone-aware ET datetime, server-anchored."""
    return datetime.now(tz=ET) + timedelta(seconds=_CLOCK_OFFSET_S)


def to_et(dt: datetime) -> datetime:
    """Convert any datetime (naive assumed UTC) to ET."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(ET)


def et_stamp(dt: datetime | None = None) -> str:
    """Human-facing ET timestamp string."""
    return (dt or now_et()).astimezone(ET).strftime("%Y-%m-%d %H:%M:%S ET")


# ----------------------------------------------------------------------------
# Execution modes
# ----------------------------------------------------------------------------
class BotMode(str, Enum):
    DRY_RUN = "DRY_RUN"            # simulate everything, no orders, no paper PnL ledger pressure
    PAPER_TRADING = "PAPER_TRADING"  # simulate fills against live book, track paper PnL
    LIVE_TRADING = "LIVE_TRADING"    # real CLOB orders

    @classmethod
    def from_env(cls) -> "BotMode":
        raw = os.getenv("BOT_MODE", "DRY_RUN").strip().upper()
        try:
            return cls(raw)
        except ValueError:
            return cls.DRY_RUN


def _f(key: str, default: float) -> float:
    try:
        value = float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default
    # ``float('nan')`` and infinities parse successfully but defeat nearly every
    # safety comparison (both ``nan < limit`` and ``nan > limit`` are false).
    # Treat non-finite environment input exactly like malformed input.
    return value if math.isfinite(value) else default


def _i(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _b(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# ----------------------------------------------------------------------------
# Paths (flat project — no nested folders, per spec)
# ----------------------------------------------------------------------------
# MODE-SEGREGATED STORAGE: LIVE_TRADING writes to its OWN database + logs, so
# real-money history NEVER mixes with paper (DRY_RUN / PAPER_TRADING). Switching
# BOT_MODE switches files automatically; clearing one (--fresh-data/--fresh-logs)
# only ever touches the active mode. Live  -> quantum_prime_x_live.db  + logs/live/
#                                    Paper -> quantum_prime_x_paper.db + logs/paper/
_MODE_TAG = "live" if os.getenv("BOT_MODE", "DRY_RUN").strip().upper() == "LIVE_TRADING" else "paper"
# QPX_DB_PATH/QPX_LOG_DIR redirect runtime artifacts wholesale — used by module
# self-tests (and pytest) so diagnostics never contaminate operational history.
# Empty/unset -> the per-mode database and log directory.
_DB_OVERRIDE = os.getenv("QPX_DB_PATH", "").strip()
_LOG_OVERRIDE = os.getenv("QPX_LOG_DIR", "").strip()
DB_PATH = Path(_DB_OVERRIDE) if _DB_OVERRIDE else PROJECT_ROOT / f"quantum_prime_x_{_MODE_TAG}.db"
LOG_DIR = Path(_LOG_OVERRIDE) if _LOG_OVERRIDE else PROJECT_ROOT / "logs" / _MODE_TAG
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Cycle lifecycle (seconds) — a BTC 5-minute market is 300s
# Windows are measured as seconds-remaining until settlement.
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class CycleConfig:
    market_seconds: int = field(default_factory=lambda: _i("QPX_MARKET_SECONDS", 300))
    discovery_lead: int = field(default_factory=lambda: _i("QPX_DISCOVERY_LEAD", 20))
    trade_window_open: int = field(default_factory=lambda: _i("QPX_TRADE_OPEN", 290))
    trade_window_close: int = field(default_factory=lambda: _i("QPX_TRADE_CLOSE", 45))
    # Planned entry time (seconds-remaining): the default 280 means 20 seconds
    # after a 300-second BTC market opens. HOLD FIRE until this many seconds
    # remain, then COMMIT only if the signal is still strong (confidence + the
    # time-decaying required edge). The watch loop re-predicts and recomputes
    # confidence EVERY tick the whole time — it just won't ENTER before this point.
    # Between planned_entry and trade_window_close it commits on the first strong
    # read (fallback). Set >= trade_window_open to disable the hold and restore
    # "commit on the first cleared edge anywhere in the window".
    planned_entry_secs: int = field(default_factory=lambda: _i("QPX_PLANNED_ENTRY", 280))
    # Concurrent market pipeline. While the current market remains active, a
    # read-only standby lane resolves only the immediately following market,
    # validates isolated CLOB snapshots, and warms execution metadata. The
    # prepared identity is revalidated at expiry before it may become active.
    next_market_prep_enabled: bool = field(
        default_factory=lambda: _b("QPX_NEXT_PREP_ENABLED", True))
    next_market_prep_lead_seconds: float = field(
        default_factory=lambda: _f("QPX_NEXT_PREP_LEAD_SEC", 90.0))
    next_market_prep_poll_seconds: float = field(
        default_factory=lambda: _f("QPX_NEXT_PREP_POLL_SEC", 5.0))
    next_market_book_max_age_seconds: float = field(
        default_factory=lambda: _f("QPX_NEXT_PREP_BOOK_MAX_AGE", 10.0))
    next_market_prep_http_timeout_seconds: float = field(
        default_factory=lambda: _f("QPX_NEXT_PREP_HTTP_TIMEOUT", 5.0))
    # Fail closed on a cold/unprepared active market. A startup warmup also
    # prevents a late boot from trading before the global/oracle feeds have
    # accumulated enough history, even when a short standby handoff succeeds.
    require_prepared_market: bool = field(
        default_factory=lambda: _b("QPX_REQUIRE_PREPARED_MARKET", True))
    # Independent of the handoff requirement above. Disabling the prepared
    # market (e.g. to trade cold discovery after a restart) must not silently
    # also disable the V15 synchronized-sample contract, which is what decides
    # whether a live decision may reach an order at all.
    require_synchronized_sample: bool = field(
        default_factory=lambda: _b("QPX_REQUIRE_SYNCHRONIZED_SAMPLE", True))
    startup_warmup_seconds: float = field(
        default_factory=lambda: _f("QPX_STARTUP_WARMUP_SEC", 90.0))
    # DRY_RUN research strategy: 0 = off (default). When > 0 and forced dry-run
    # entries are enabled, decide this many seconds AFTER the market opens —
    # buy the model's side early (cheap), then let scale-in add only while the
    # edge keeps improving. Ignored outside forced DRY_RUN mode.
    force_entry_after_secs: int = field(default_factory=lambda: _i("QPX_FORCE_ENTRY_AFTER", 0))
    # Allow the `force_entry_after_secs` early-decision break outside DRY_RUN.
    # OFF by default. When on, the bot commits on the model's read that many
    # seconds after open instead of holding for `planned_entry_secs`, skipping
    # the time-decaying edge gate. Risk sizing and the TradeGuard still apply
    # in full — this changes WHEN a decision is taken, never whether the
    # capital-safety gates run.
    # Audit the terminal's market definition against Polymarket's canonical one
    # (strike, resolution timestamp, time remaining, settlement source) once per
    # discovered market. Read-only and advisory: it never gates a trade, it
    # catches the silent failure of being right about BTC and wrong about the
    # market. Runs off the cycle's critical path.
    arb_audit_enabled: bool = field(
        default_factory=lambda: _b("QPX_ARB_AUDIT", True))
    early_entry_all_modes: bool = field(
        default_factory=lambda: _b("QPX_EARLY_ENTRY_ALL_MODES", False))
    # Watch / re-prediction cadence (seconds) inside the live window. The scheduler
    # re-predicts, recomputes confidence, and refreshes the dashboard every tick —
    # 1 = watch every second. Also paces scale-in and the near-expiry snipe.
    trade_poll_interval: int = field(default_factory=lambda: _i("QPX_TRADE_POLL", 1))
    lock_window: int = field(default_factory=lambda: _i("QPX_LOCK", 30))
    resolution_grace: int = field(default_factory=lambda: _i("QPX_GRACE", 5))
    settlement_timeout: int = field(default_factory=lambda: _i("QPX_SETTLE_TIMEOUT", 90))
    settlement_poll_interval: int = field(default_factory=lambda: _i("QPX_SETTLE_POLL", 3))
    settlement_sim_lag: int = field(default_factory=lambda: _i("QPX_SETTLE_LAG", 4))
    discovery_retry_base_delay: float = field(default_factory=lambda: _f("QPX_DISC_RETRY_BASE", 2.0))
    discovery_retry_max_delay: float = field(default_factory=lambda: _f("QPX_DISC_RETRY_MAX", 20.0))
    # Cadence (seconds) for persisting live Polymarket order-book snapshots. Real
    # L2 depth is NOT backfillable from any public API, so it is recorded live to
    # ground the backtest's slippage/fill model. 0 disables the collector.
    book_snapshot_interval: int = field(default_factory=lambda: _i("QPX_BOOK_SNAPSHOT_SEC", 10))
    # Edge concentrates near expiry, and the v3 microstructure features use 5s
    # windows — a flat 10s cadence aliases them away. Inside the final
    # `book_snapshot_fine_window` seconds the sampler switches to the faster
    # `book_snapshot_fine_interval`. 0 disables the fine phase (flat cadence).
    book_snapshot_fine_interval: float = field(
        default_factory=lambda: _f("QPX_BOOK_SNAPSHOT_FINE_SEC", 1.0))
    book_snapshot_fine_window: float = field(
        default_factory=lambda: _f("QPX_BOOK_SNAPSHOT_FINE_WINDOW", 60.0))
    # Disk cap for the only unbounded table. The fine-cadence sampler writes
    # ~2 rows/second near expiry, so without this the DB grows forever. 14 days
    # comfortably covers a walkforward window; 0 disables pruning.
    book_snapshot_retention_days: float = field(
        default_factory=lambda: _f("QPX_BOOK_RETENTION_DAYS", 14.0))
    # Ladder levels persisted per side. Scalar depth sums cannot reconstruct
    # per-level imbalance, book slope, or wall detection; the levels can.
    book_snapshot_levels: int = field(
        default_factory=lambda: _i("QPX_BOOK_SNAPSHOT_LEVELS", 10))


# ----------------------------------------------------------------------------
# Feed endpoints
#
# Binance GLOBAL (stream.binance.com) is geo-blocked from US IPs — the WS just
# hangs/refuses and the reconnect loop spins forever. Set QPX_BINANCE_REGION=us
# to use stream.binance.us instead. Any endpoint can also be overridden wholesale
# with the matching env var (BINANCE_WS, COINBASE_WS, POLYMARKET_WS, ...).
# ----------------------------------------------------------------------------
def _env_str(key: str, default: str) -> str:
    val = os.getenv(key, "").strip()
    return val or default


def _project_path(key: str, default: Path) -> Path:
    path = Path(_env_str(key, str(default))).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _binance_host() -> str:
    region = os.getenv("QPX_BINANCE_REGION", "global").strip().lower()
    if region in ("us", "usa", "binanceus", "binance.us"):
        return "stream.binance.us:9443"
    # Binance Global Spot WS is officially served on BOTH :443 and :9443. Default
    # to :443 — many egress firewalls block the non-standard :9443 (the cause of
    # the WS-upgrade timeouts) but allow standard-HTTPS :443.
    return "stream.binance.com:443"


def _binance_rest_host() -> str:
    """REST host matching the WS region for exchange fallback queries."""
    region = os.getenv("QPX_BINANCE_REGION", "global").strip().lower()
    if region in ("us", "usa", "binanceus", "binance.us"):
        return "api.binance.us"
    return "api.binance.com"


def _binance_host_alt() -> str:
    """The OTHER region's host, used as an automatic WS fallback: global hangs
    on US IPs (geo-block), .us is unreachable elsewhere — so if the preferred
    region's handshake fails, the feed loop retries on this one."""
    region = os.getenv("QPX_BINANCE_REGION", "global").strip().lower()
    if region in ("us", "usa", "binanceus", "binance.us"):
        return "stream.binance.com:443"
    return "stream.binance.us:9443"


def _binance_ws_base() -> str:
    """Base Binance Spot WS URL (no stream path). `QPX_BINANCE_WS_URL` overrides
    it wholesale (e.g. wss://stream.binance.com:443/ws); otherwise it's built from
    the region host. Stream paths (/btcusdt@trade, /btcusdt@depth20@100ms) are
    appended by FeedConfig."""
    override = os.getenv("QPX_BINANCE_WS_URL", "").strip()
    if override:
        return override.rstrip("/")
    return f"wss://{_binance_host()}/ws"


def _binance_ws_base_alt() -> str:
    """Base WS URL for the OTHER region, used as the automatic failover."""
    return f"wss://{_binance_host_alt()}/ws"


@dataclass(frozen=True)
class FeedConfig:
    binance_ws: str = field(default_factory=lambda: _env_str(
        "BINANCE_WS", f"{_binance_ws_base()}/btcusdt@trade"))
    binance_depth_ws: str = field(default_factory=lambda: _env_str(
        "BINANCE_DEPTH_WS", f"{_binance_ws_base()}/btcusdt@depth20@100ms"))
    # Other-region endpoints used as automatic fallback when the preferred
    # region's WS handshake fails (e.g. global geo-blocked from a US IP).
    binance_ws_fallback: str = field(default_factory=lambda:
        f"{_binance_ws_base_alt()}/btcusdt@trade")
    binance_depth_ws_fallback: str = field(default_factory=lambda:
        f"{_binance_ws_base_alt()}/btcusdt@depth20@100ms")
    coinbase_ws: str = field(default_factory=lambda: _env_str(
        "COINBASE_WS", "wss://ws-feed.exchange.coinbase.com"))
    coinbase_product: str = field(default_factory=lambda: _env_str("COINBASE_PRODUCT", "BTC-USD"))
    # Public, read-only BTC trade feeds used by the global taker-flow aggregate.
    # An empty endpoint disables only that venue. All messages are normalized to
    # BTC base quantity and taker side before they can reach a model feature.
    okx_ws: str = field(default_factory=lambda: _env_str(
        "OKX_WS", "wss://ws.okx.com:8443/ws/v5/public"))
    okx_ws_fallback: str = field(default_factory=lambda: _env_str(
        "OKX_WS_FALLBACK", "wss://wsus.okx.com:8443/ws/v5/public"))
    okx_symbol: str = field(default_factory=lambda: _env_str("OKX_SYMBOL", "BTC-USDT"))
    bybit_ws: str = field(default_factory=lambda: _env_str(
        "BYBIT_WS", "wss://stream.bybit.com/v5/public/spot"))
    bybit_symbol: str = field(default_factory=lambda: _env_str("BYBIT_SYMBOL", "BTCUSDT"))
    kraken_ws: str = field(default_factory=lambda: _env_str(
        "KRAKEN_WS", "wss://ws.kraken.com/v2"))
    kraken_symbol: str = field(default_factory=lambda: _env_str("KRAKEN_SYMBOL", "BTC/USD"))
    bitfinex_ws: str = field(default_factory=lambda: _env_str(
        "BITFINEX_WS", "wss://api-pub.bitfinex.com/ws/2"))
    bitfinex_symbol: str = field(default_factory=lambda: _env_str(
        "BITFINEX_SYMBOL", "tBTCUSD"))
    bitstamp_ws: str = field(default_factory=lambda: _env_str(
        "BITSTAMP_WS", "wss://ws.bitstamp.net"))
    bitstamp_channel: str = field(default_factory=lambda: _env_str(
        "BITSTAMP_CHANNEL", "live_trades_btcusd"))
    binance_rest: str = field(default_factory=lambda: _env_str(
        "BINANCE_REST", f"https://{_binance_rest_host()}"))
    polymarket_ws: str = field(default_factory=lambda: _env_str(
        "POLYMARKET_WS", "wss://ws-subscriptions-clob.polymarket.com/ws/market"))
    polymarket_user_ws: str = field(default_factory=lambda: _env_str(
        "POLYMARKET_USER_WS", "wss://ws-subscriptions-clob.polymarket.com/ws/user"))
    polymarket_clob_rest: str = field(default_factory=lambda: _env_str(
        "POLYMARKET_CLOB_REST", "https://clob.polymarket.com"))
    polymarket_gamma_rest: str = field(default_factory=lambda: _env_str(
        "POLYMARKET_GAMMA_REST", "https://gamma-api.polymarket.com"))
    polymarket_site_rest: str = field(default_factory=lambda: _env_str(
        "POLYMARKET_SITE_REST", "https://polymarket.com"))
    polymarket_live_ws: str = field(default_factory=lambda: _env_str(
        "POLYMARKET_LIVE_WS", "wss://ws-live-data.polymarket.com"))
    # Optional derivatives context. These feeds never participate in exchange
    # execution; they are read-only explanatory features for the candidate model.
    binance_futures_ws: str = field(default_factory=lambda: _env_str(
        "BINANCE_FUTURES_WS",
        "wss://fstream.binance.com/stream?streams=btcusdt@markPrice@1s/"
        "btcusdt@aggTrade/btcusdt@forceOrder"))
    binance_futures_rest: str = field(default_factory=lambda: _env_str(
        "BINANCE_FUTURES_REST", "https://fapi.binance.com"))
    deribit_ws: str = field(default_factory=lambda: _env_str(
        "DERIBIT_WS", "wss://www.deribit.com/ws/api/v2"))
    deribit_instrument: str = field(default_factory=lambda: _env_str(
        "DERIBIT_INSTRUMENT", "BTC-PERPETUAL"))

    # Global-flow quality gates. A directional signal is neutral until enough
    # independent venues are fresh; raw volume remains observable for diagnostics.
    global_flow_enabled: bool = field(default_factory=lambda: _b(
        "QPX_GLOBAL_FLOW_ENABLED", True))
    global_flow_spot_weights: str = field(default_factory=lambda: _env_str(
        "QPX_GLOBAL_FLOW_SPOT_WEIGHTS",
        "binance=1.0,coinbase=0.9,okx=0.95,bybit=0.95,kraken=0.8,bitfinex=0.75,bitstamp=0.7"))
    global_flow_perp_weights: str = field(default_factory=lambda: _env_str(
        "QPX_GLOBAL_FLOW_PERP_WEIGHTS", "binance_futures=1.0,deribit=0.9"))
    global_flow_stale_seconds: float = field(default_factory=lambda: _f(
        "QPX_GLOBAL_FLOW_STALE_SECONDS", 3.0))
    global_flow_max_event_lag_seconds: float = field(default_factory=lambda: _f(
        "QPX_GLOBAL_FLOW_MAX_EVENT_LAG", 10.0))
    global_flow_max_future_skew_seconds: float = field(default_factory=lambda: _f(
        "QPX_GLOBAL_FLOW_MAX_FUTURE_SKEW", 2.0))
    global_flow_max_price_deviation: float = field(default_factory=lambda: _f(
        "QPX_GLOBAL_FLOW_MAX_PRICE_DEVIATION", 0.03))
    global_flow_min_spot_venues: int = field(default_factory=lambda: _i(
        "QPX_GLOBAL_FLOW_MIN_SPOT_VENUES", 3))
    global_flow_min_perp_venues: int = field(default_factory=lambda: _i(
        "QPX_GLOBAL_FLOW_MIN_PERP_VENUES", 2))
    global_flow_min_coverage: float = field(default_factory=lambda: _f(
        "QPX_GLOBAL_FLOW_MIN_COVERAGE", 0.35))
    global_flow_latency_half_life_ms: float = field(default_factory=lambda: _f(
        "QPX_GLOBAL_FLOW_LATENCY_HALF_LIFE_MS", 1000.0))
    dns_nameservers: str = field(default_factory=lambda: _env_str(
        "QPX_DNS_SERVERS", "1.1.1.1,8.8.8.8"))
    dns_cache_ttl: int = field(default_factory=lambda: _i("QPX_DNS_CACHE_TTL", 300))
    dns_force_ipv4: bool = field(default_factory=lambda: _b("QPX_DNS_FORCE_IPV4", True))
    http_pool_limit: int = field(default_factory=lambda: _i(
        "QPX_HTTP_POOL_LIMIT", 64))
    http_pool_per_host: int = field(default_factory=lambda: _i(
        "QPX_HTTP_POOL_PER_HOST", 16))
    http_keepalive_timeout: float = field(default_factory=lambda: _f(
        "QPX_HTTP_KEEPALIVE_TIMEOUT", 30.0))
    reconnect_base_delay: float = field(default_factory=lambda: _f(
        "QPX_WS_RECONNECT_BASE", 1.0))
    reconnect_max_delay: float = field(default_factory=lambda: _f(
        "QPX_WS_RECONNECT_MAX", 30.0))
    reconnect_jitter: float = field(default_factory=lambda: _f(
        "QPX_WS_RECONNECT_JITTER", 0.25))
    reconnect_recovery_messages: int = field(default_factory=lambda: _i(
        "QPX_WS_RECOVERY_MESSAGES", 3))
    stale_feed_seconds: float = field(default_factory=lambda: _f(
        "QPX_STALE_FEED_SECONDS", 10.0))
    # --- WebSocket quality / resilience knobs ---
    ws_open_timeout: float = field(default_factory=lambda: _f(
        "QPX_WS_OPEN_TIMEOUT", 10.0))
    ws_ping_interval: float = field(default_factory=lambda: _f(
        "QPX_WS_PING_INTERVAL", 15.0))
    ws_ping_timeout: float = field(default_factory=lambda: _f(
        "QPX_WS_PING_TIMEOUT", 10.0))
    ws_close_timeout: float = field(default_factory=lambda: _f(
        "QPX_WS_CLOSE_TIMEOUT", 5.0))
    ws_read_timeout: float = field(default_factory=lambda: _f(
        "QPX_WS_READ_TIMEOUT", 30.0))
    ws_quiet_read_timeout: float = field(default_factory=lambda: _f(
        "QPX_WS_QUIET_READ_TIMEOUT", 120.0))
    ws_pm_read_timeout: float = field(default_factory=lambda: _f(
        "QPX_WS_PM_READ_TIMEOUT", 60.0))
    ws_heartbeat_interval: float = field(default_factory=lambda: _f(
        "QPX_WS_HEARTBEAT_INTERVAL", 20.0))
    ws_pm_heartbeat_interval: float = field(default_factory=lambda: _f(
        "QPX_WS_PM_HEARTBEAT_INTERVAL", 10.0))
    ws_shutdown_timeout: float = field(default_factory=lambda: _f(
        "QPX_WS_SHUTDOWN_TIMEOUT", 12.0))
    ws_max_queue: int = field(default_factory=lambda: _i("QPX_WS_MAX_QUEUE", 1))
                                       # legacy/default snapshot queue
    ws_snapshot_queue: int = field(default_factory=lambda: _i(
        "QPX_WS_SNAPSHOT_QUEUE", _i("QPX_WS_MAX_QUEUE", 1)))
    ws_trade_queue: int = field(default_factory=lambda: _i(
        "QPX_WS_TRADE_QUEUE", 256))
    ws_critical_queue: int = field(default_factory=lambda: _i(
        "QPX_WS_CRITICAL_QUEUE", 256))
    ws_max_frame_bytes: int = field(default_factory=lambda: _i(
        "QPX_WS_MAX_FRAME_BYTES", 1024 * 1024))
    ws_write_limit: int = field(default_factory=lambda: _i(
        "QPX_WS_WRITE_LIMIT", 32 * 1024))
    ws_live_edge_drain_ms: float = field(default_factory=lambda: _f("QPX_WS_DRAIN_MS", 2.0))
                                       # after a recv, briefly coalesce already-buffered
                                       # quote/book frames to the newest one
    latency_zero_deadband_ms: float = field(default_factory=lambda: _f("QPX_LAT_ZERO_MS", 5.0))
                                       # baseline-adjusted lag below this displays as zero
    latency_ewma_alpha: float = field(default_factory=lambda: _f("QPX_LAT_EWMA_ALPHA", 0.5))
                                       # smooth upward spikes; recover downward instantly
    event_loop_lag_interval: float = field(default_factory=lambda: _f(
        "QPX_EVENT_LOOP_LAG_INTERVAL", 0.05))
    proxy_mode: str = field(default_factory=lambda: _env_str(
        "QPX_PROXY_MODE", "DISABLED").upper())
    proxy_url: str = field(default_factory=lambda: _env_str("QPX_PROXY_URL", ""))
    ws_compression: bool = field(default_factory=lambda: _b(
        "QPX_WS_COMPRESSION", False))
    clock_auto_correction_max_sec: float = field(default_factory=lambda: _f(
        "QPX_CLOCK_AUTO_MAX_SECONDS", 2.0))
    clock_sample_count: int = field(default_factory=lambda: _i(
        "QPX_CLOCK_SAMPLE_COUNT", 3))
    clock_sample_spread_sec: float = field(default_factory=lambda: _f(
        "QPX_CLOCK_SAMPLE_SPREAD_SECONDS", 0.75))


# ----------------------------------------------------------------------------
# Risk parameters
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskConfig:
    starting_bankroll: float = field(default_factory=lambda: _f("STARTING_BANKROLL", 1000.0))
    max_position_fraction: float = field(default_factory=lambda: _f("MAX_POSITION_FRACTION", 0.10))
    min_position_usd: float = 1.0
    # Explicit research opt-in only. Strict abstention is the safe default;
    # PAPER_TRADING and LIVE_TRADING never use this override.
    dry_run_force_trade: bool = field(default_factory=lambda:
                                      _b("QPX_DRY_RUN_FORCE_TRADE", False))
    daily_loss_limit: float = field(default_factory=lambda: _f("DAILY_LOSS_LIMIT", 0.15))  # frac of bankroll
    max_consecutive_losses: int = field(default_factory=lambda: _i("MAX_CONSECUTIVE_LOSSES", 5))
    # reject if expected slippage (round-trip book spread |YES+NO-1|) exceeds this.
    # BTC up/down markets sit at ~0.03, so the old hardcoded 0.03 rejected EVERY
    # market. Env-tunable now; 0.05 lets typical 3c-spread markets through.
    max_slippage: float = field(default_factory=lambda: _f("QPX_MAX_SLIPPAGE", 0.05))
    min_liquidity_usd: float = 50.0     # require this much book depth to trade
    kelly_fraction: float = 0.25        # fractional Kelly for sizing
    max_volatility: float = 0.0025      # per-second realized vol ceiling (volatility protection)
    # halt entries if portfolio drawdown exceeds this. Env-tunable so a PAPER
    # data-gathering run isn't cut short by the breaker (keep it tight in LIVE).
    max_drawdown_limit: float = field(default_factory=lambda: _f("QPX_MAX_DRAWDOWN", 0.30))
    # Dynamic-sizing dampers: size is multiplied by per-condition factors so it
    # shrinks when conditions are poor and is full only when edge + liquidity +
    # confidence all align.
    size_lat_ceiling_ms: float = field(default_factory=lambda: _f("QPX_SIZE_LAT_MS", 250.0))
    size_liq_ref_usd: float = field(default_factory=lambda: _f("QPX_SIZE_LIQ_REF", 500.0))
    # Trade guard pipeline (see trade_guard.py):
    # gap is measured as abs(current_price - price_to_beat) / price_to_beat.
    ptb_gap_min_frac: float = field(default_factory=lambda: _f("QPX_PTB_GAP_MIN_FRAC", 0.00020))
    ptb_gap_late_frac: float = field(default_factory=lambda: _f("QPX_PTB_GAP_LATE_FRAC", 0.00035))
    time_late_guard: float = field(default_factory=lambda: _f("QPX_TIME_LATE_GUARD", 50.0))
    time_normal_close: float = field(default_factory=lambda: _f("QPX_TIME_NORMAL_CLOSE", 30.0))
    time_hard_close: float = field(default_factory=lambda: _f("QPX_TIME_HARD_CLOSE", 15.0))
    kill_latency_ms: float = field(default_factory=lambda: _f("QPX_KILL_LATENCY_MS", 1000.0))
    kill_clob_errors: int = field(default_factory=lambda: _i("QPX_KILL_CLOB_ERRORS", 3))
    kill_cooldown_sec: float = field(default_factory=lambda: _f("QPX_KILL_COOLDOWN_SEC", 60.0))
    # Live-order placement controls (see execution_department._place_live):
    # skip orders inside the final hard-close seconds, retry benign no-fill or
    # transient errors, and never retry invalid-order/account errors.
    live_min_seconds_left: float = field(default_factory=lambda:
                                         _f("QPX_LIVE_MIN_SECS", _f("QPX_TIME_HARD_CLOSE", 15.0)))
    live_order_attempts: int = field(default_factory=lambda: _i("QPX_LIVE_ORDER_ATTEMPTS", 1))
    live_order_retry_delay: float = field(default_factory=lambda: _f("QPX_LIVE_ORDER_RETRY_DELAY", 0.35))
    # FOK is the safe default: either the complete amount fills or nothing does.
    # FAK remains available, but its partial fill must be reconciled from the API
    # response before any position is recorded.
    live_order_type: str = field(default_factory=lambda:
                                 _env_str("QPX_LIVE_ORDER_TYPE", "FOK").upper())
    live_call_timeout: float = field(default_factory=lambda: _f("QPX_LIVE_CALL_TIMEOUT", 10.0))
    # Cost assumptions are fail-safe defaults for crypto markets. Discovery
    # replaces these with market-specific fee metadata when Gamma supplies it.
    taker_fee_rate: float = field(default_factory=lambda: _f("QPX_TAKER_FEE_RATE", 0.07))
    assume_fees_enabled: bool = field(default_factory=lambda: _b("QPX_ASSUME_FEES_ENABLED", True))
    min_execution_edge: float = field(default_factory=lambda:
                                      _f("QPX_MIN_EXECUTION_EDGE", _f("MIN_EDGE", 0.02)))
    # How often (seconds) LIVE mode re-fetches the real wallet USDC balance so the
    # dashboard shows the exact balance + PnL in real time (not just the startup seed).
    live_balance_refresh_sec: float = field(default_factory=lambda: _f("QPX_BALANCE_REFRESH_SEC", 20.0))
    redemption_check_sec: float = field(default_factory=lambda: _f("QPX_REDEMPTION_CHECK_SEC", 300.0))


# ----------------------------------------------------------------------------
# Quant parameters
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class QuantConfig:
    min_confidence: float = field(default_factory=lambda: _f("MIN_CONFIDENCE", 0.55))
    # Hard confidence floor: below this the bot does NOT place a trade — it keeps
    # waiting through the window and skips the market if confidence never recovers
    # Distinct from min_confidence, which is the bar for Kelly sizing. Below this
    # floor the scheduler abstains after watching the full window.
    min_confidence_floor: float = field(default_factory=lambda: _f("QPX_CONF_FLOOR", 0.50))
    min_edge: float = field(default_factory=lambda: _f("MIN_EDGE", 0.02))
    # Time-decaying ENTRY edge. Far from expiry the Brownian bridge is widest, so
    # any gap is thin and unreliable — require a BIGGER edge to commit early. As
    # expiry approaches the gap grows and is surer, so the bar relaxes down to
    # min_edge. The required edge ramps linearly from `edge_open` (at
    # trade_window_open) to `min_edge` (at trade_window_close). Set edge_open ==
    # min_edge to disable the ramp (constant bar = old behaviour).
    edge_open: float = field(default_factory=lambda: _f("QPX_EDGE_OPEN", 0.06))
    # EARLY-ENTRY DISPLACEMENT GATE. Required |current_btc - price_to_beat| as a
    # FRACTION of price for an entry to fire. Early in the window the model's own
    # confidence/EV are underconfident (the bridge is wide), so gating on them
    # vetoes the very trades that win; the raw displacement is the clean signal.
    # 100-trade audit: early (>=3min left) entries won ~73% when BTC had already
    # pulled >=0.085% off the strike, vs ~53% coinflip below that. Set 0 to disable.
    min_displacement_frac: float = field(default_factory=lambda: _f("QPX_MIN_DISP_FRAC", 0.0))
    # Opposite-side trading is intentionally disabled. These legacy knobs are
    # kept only so old .env files do not break config loading; prediction logic
    # ignores them and always trades the predicted side.
    value_bet_min_edge: float = field(default_factory=lambda: _f("QPX_VALUE_BET_EDGE", 0.10))
    allow_value_bets: bool = field(default_factory=lambda: _b("QPX_ALLOW_VALUE_BETS", False))
    # Ensemble weights (must sum to ~1.0). Mirrors the v2 dual-brain blend.
    # pm_flow = the Polymarket book's own directional lean (the crowd on the very
    # market we resolve against); cross_exchange = Binance-vs-Coinbase lead-lag.
    weights: dict = field(default_factory=lambda: {
        "order_flow": 0.20,
        "trade_flow": 0.20,
        "momentum": 0.15,
        "volatility": 0.08,
        "rsi": 0.07,
        "macd": 0.07,
        "pm_flow": 0.15,
        "cross_exchange": 0.08,
    })
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    vol_window: int = 60                # seconds of ticks for realized vol
    momentum_window: int = 30           # seconds for momentum
    # --- Volatility estimator (dt-aware, recency-weighted realized vol) ---
    # The bridge probability is dominated by sigma, so the estimate must stay
    # sane when feeds flap. These bound and time-weight it instead of scaling by
    # raw tick count (which collapses during a feed gap and snaps P to 0/1).
    vol_floor: float = field(default_factory=lambda: _f("QPX_VOL_FLOOR", 8e-5))
    vol_cap: float = field(default_factory=lambda: _f("QPX_VOL_CAP", 5e-3))
    vol_tau: float = field(default_factory=lambda: _f("QPX_VOL_TAU", 30.0))   # recency half-life (s)
    vol_prior: float = field(default_factory=lambda: _f("QPX_VOL_PRIOR", 2.5e-4))  # humble vol when data is thin
    # --- Bridge v2: fat tails ---
    # The terminal-price bridge models P(final > strike). v1 used a Gaussian CDF,
    # which is OVERCONFIDENT in the final seconds — BTC has fat short-horizon tails
    # and can jump across the line. v2 uses a Student-t CDF with this many degrees
    # of freedom (lower = fatter tails = less extreme P near expiry, where the bot
    # actually trades). Set very high (>= 1e6) to restore the v1 normal bridge.
    bridge_t_dof: float = field(default_factory=lambda: _f("QPX_BRIDGE_T_DOF", 6.0))
    # Probability shaping / calibration
    tilt_k: float = field(default_factory=lambda: _f("QPX_TILT_K", 1.0))
    # Weight on the Polymarket-implied probability when forming the PRIOR the
    # signal tilt deviates from (the rest weights our Brownian bridge). Live
    # OFFICIAL outcomes currently show the bridge beating the market mid on
    # Brier, so the default is pure bridge until this reverses.
    market_blend_weight: float = field(default_factory=lambda: _f("QPX_MKT_BLEND", 0.0))
    # How much of the ensemble tilt to apply BEFORE the fitted signal model
    # validates those signals. Calibration only rescales probability; it does
    # not prove noisy engines deserve directional weight.
    unvalidated_tilt_scale: float = field(default_factory=lambda: _f("QPX_UNVAL_TILT", 0.05))
    # Append the extended design-matrix columns (MACD slope, EMA stack, VWAP
    # distance, ATR%, perp basis/premium/taker flow, funding, OI change,
    # liquidation imbalance) to the fitted signal model. OFF by default: the
    # columns widen the design matrix, so they need their own out-of-sample
    # holdout before they influence a live decision. The holdout gate in
    # _SignalModel._passes_validation still applies either way.
    extended_signals: bool = field(
        default_factory=lambda: _b("QPX_EXTENDED_SIGNALS", False))
    # Min settled markets before the learned (Platt) calibration replaces the
    # identity map — below this we have too few outcomes to fit without overfit.
    calib_min_samples: int = field(default_factory=lambda: _i("QPX_CALIB_MIN", 30))
    # Calibration recency: older settled outcomes are down-weighted with this
    # half-life (in samples) so the fit tracks the current vol regime instead of
    # memorizing a stale UP/DOWN base-rate skew.
    calib_half_life: float = field(default_factory=lambda: _f("QPX_CALIB_HALFLIFE", 150.0))
    # Fitted signal model: L2-regularized logistic regression of outcome on the
    # eight engine scores + logit(bridge) + logit(market). Replaces the hand-set
    # ensemble weights once enough fully-logged settled markets exist; dormant
    # (falls back to the bridge-led prior) below min_samples.
    signal_model_min_samples: int = field(default_factory=lambda: _i("QPX_SIGMODEL_MIN", 120))
    signal_model_l2: float = field(default_factory=lambda: _f("QPX_SIGMODEL_L2", 2.0))
    # --- Scale-in / pyramiding ---
    # Enter a SMALLER bite early, then ADD to the position as the gap grows toward
    # expiry (where edge is bigger and surer). The aggregate position always stays
    # capped at risk.max_position_fraction, so total risk per market is unchanged —
    # scale-in only changes HOW the position is built up, not its ceiling.
    scalein_enabled: bool = field(default_factory=lambda: _b("QPX_SCALEIN", True))
    # Max number of ADDS after the first entry (so 2 = up to 3 fills total).
    scalein_max_adds: int = field(default_factory=lambda: _i("QPX_SCALEIN_MAX_ADDS", 2))
    # An add fires only when the edge has grown by at least this much over the
    # LAST fill's edge — so the bot adds into a strengthening gap, not noise.
    scalein_edge_step: float = field(default_factory=lambda: _f("QPX_SCALEIN_STEP", 0.03))
    # The first (early) bite takes this fraction of its risk-sized amount, leaving
    # headroom to add later. 1.0 = full first bite (no reserve).
    scalein_initial_fraction: float = field(default_factory=lambda: _f("QPX_SCALEIN_INIT_FRAC", 0.5))
    # --- Near-expiry "snipe" edge ---
    # In the final seconds the OUTCOME is often near-certain (BTC clearly past the
    # line with little time left to move) yet the Polymarket price can LAG that
    # certainty. Snipe = buy the near-sure winner while it's still cheap. Judged on
    # the BRIDGE probability (the model's own certainty) vs the live share price —
    # NOT the market-anchored P, which would just trust the lagging price and hide
    # the very lag we're exploiting. Sized by Kelly on the bridge edge.
    # Disabled until separately validated. The old bridge-only snipe can bypass
    # the horizon model exactly where latency/queue risk is highest.
    snipe_enabled: bool = field(default_factory=lambda: _b("QPX_SNIPE", False))
    snipe_window: int = field(default_factory=lambda: _i("QPX_SNIPE_WINDOW", 40))   # secs-left to start watching
    snipe_close: int = field(default_factory=lambda: _i("QPX_SNIPE_CLOSE", 8))      # stop sniping with this many secs left
    snipe_min_prob: float = field(default_factory=lambda: _f("QPX_SNIPE_MIN_PROB", 0.90))  # bridge certainty bar
    snipe_min_edge: float = field(default_factory=lambda: _f("QPX_SNIPE_MIN_EDGE", 0.05))  # min price-lag to fire


# ----------------------------------------------------------------------------
# Data collection, trained-model and shadow deployment parameters
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class LearningConfig:
    # Point-in-time collection is enabled by default because missing historical
    # L2/user events cannot be reconstructed later. It is passive and never
    # submits an order.
    event_recording: bool = field(default_factory=lambda: _b("QPX_EVENT_RECORDING", True))
    event_dir: Path = field(default_factory=lambda: _project_path(
        "QPX_EVENT_DIR", PROJECT_ROOT / "data" / "events" / _MODE_TAG))
    event_queue_size: int = field(default_factory=lambda: _i("QPX_EVENT_QUEUE_SIZE", 50_000))
    event_batch_size: int = field(default_factory=lambda: _i("QPX_EVENT_BATCH_SIZE", 2_000))
    event_flush_seconds: float = field(default_factory=lambda: _f("QPX_EVENT_FLUSH_SEC", 2.0))
    event_max_payload_bytes: int = field(default_factory=lambda: _i(
        "QPX_EVENT_MAX_PAYLOAD_BYTES", 64 * 1024))
    event_queue_max_bytes: int = field(default_factory=lambda: _i(
        "QPX_EVENT_QUEUE_MAX_BYTES", 32 * 1024 * 1024))
    user_stream_enabled: bool = field(default_factory=lambda: _b("QPX_USER_STREAM", True))
    derivatives_enabled: bool = field(default_factory=lambda: _b("QPX_DERIVATIVES", True))
    open_interest_poll_seconds: float = field(default_factory=lambda:
                                               _f("QPX_OI_POLL_SEC", 10.0))

    # LEGACY keeps the existing bridge/ensemble only. SHADOW (default) logs the
    # candidate model but never lets it drive orders. VALIDATED may drive decisions only
    # when the JSON artifact is both validation-passed and explicitly promoted.
    model_mode: str = field(default_factory=lambda:
                            _env_str("QPX_MODEL_MODE", "SHADOW").upper())
    model_artifact: Path = field(default_factory=lambda: _project_path(
        "QPX_MODEL_ARTIFACT",
        PROJECT_ROOT / "models" / "market_relative_v4_synchronized.json"))
    execution_artifact: Path = field(default_factory=lambda: _project_path(
        "QPX_EXECUTION_ARTIFACT", PROJECT_ROOT / "models" / "execution_v2.json"))
    require_validated_live_model: bool = field(default_factory=lambda:
        _b("QPX_REQUIRE_VALIDATED_LIVE_MODEL", True))
    require_validated_live_execution: bool = field(default_factory=lambda:
        _b("QPX_REQUIRE_VALIDATED_LIVE_EXECUTION", True))
    min_training_markets: int = field(default_factory=lambda:
                                      _i("QPX_MODEL_MIN_MARKETS", 3_000))
    min_feature_coverage: float = field(default_factory=lambda:
                                        _f("QPX_MODEL_MIN_COVERAGE", 0.80))
    interval_z: float = field(default_factory=lambda: _f("QPX_MODEL_INTERVAL_Z", 1.64))
    conservative_edge: float = field(default_factory=lambda:
                                     _f("QPX_MODEL_MIN_LCB_EDGE", 0.025))
    min_fill_probability: float = field(default_factory=lambda:
                                          _f("QPX_MODEL_MIN_FILL_PROB", 0.75))
    no_trade_final_seconds: float = field(default_factory=lambda:
                                          _f("QPX_MODEL_NO_TRADE_FINAL", 15.0))
    shadow_min_predictions: int = field(default_factory=lambda:
                                        _i("QPX_SHADOW_MIN_PREDICTIONS", 500))
    artifact_max_age_days: float = field(default_factory=lambda:
                                         _f("QPX_MODEL_MAX_AGE_DAYS", 30.0))
    # V15 point-in-time quality contract. Candidate inference and training both
    # fail closed when the oracle or executable books are older than these caps.
    sample_max_chainlink_age_seconds: float = field(default_factory=lambda:
        _f("QPX_SAMPLE_MAX_CHAINLINK_AGE", 5.0))
    sample_max_book_age_seconds: float = field(default_factory=lambda:
        _f("QPX_SAMPLE_MAX_BOOK_AGE", 3.0))
    sample_max_latency_ms: float = field(default_factory=lambda:
        _f("QPX_SAMPLE_MAX_LATENCY_MS", 1000.0))

    # Rolling live-performance circuit breaker. A promoted artifact remains on
    # disk, but it cannot drive decisions while recent official outcomes fail.
    runtime_guard_enabled: bool = field(default_factory=lambda:
        _b("QPX_RUNTIME_ACCURACY_GUARD", True))
    runtime_guard_min_markets: int = field(default_factory=lambda:
        _i("QPX_RUNTIME_GUARD_MIN_MARKETS", 200))
    runtime_guard_window_markets: int = field(default_factory=lambda:
        _i("QPX_RUNTIME_GUARD_WINDOW_MARKETS", 500))
    runtime_guard_max_brier_regression: float = field(default_factory=lambda:
        _f("QPX_RUNTIME_GUARD_MAX_BRIER_REGRESSION", 0.005))
    runtime_guard_max_ece: float = field(default_factory=lambda:
        _f("QPX_RUNTIME_GUARD_MAX_ECE", 0.10))
    runtime_guard_min_quality_rate: float = field(default_factory=lambda:
        _f("QPX_RUNTIME_GUARD_MIN_QUALITY_RATE", 0.80))
    runtime_guard_drift_enabled: bool = field(default_factory=lambda:
        _b("QPX_RUNTIME_GUARD_DRIFT", True))
    runtime_guard_max_psi: float = field(default_factory=lambda:
        _f("QPX_RUNTIME_GUARD_MAX_PSI", 0.25))
    runtime_guard_max_missing: float = field(default_factory=lambda:
        _f("QPX_RUNTIME_GUARD_MAX_MISSING", 0.20))
    runtime_guard_cache_seconds: float = field(default_factory=lambda:
        _f("QPX_RUNTIME_GUARD_CACHE_SECONDS", 60.0))


# ----------------------------------------------------------------------------
# Top-level config object
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    mode: BotMode = field(default_factory=BotMode.from_env)
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    cycle: CycleConfig = field(default_factory=CycleConfig)
    feeds: FeedConfig = field(default_factory=FeedConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)

    # Polymarket credentials (only required for LIVE_TRADING)
    pm_private_key: str = field(default_factory=lambda:
                                os.getenv("POLYMARKET_PRIVATE_KEY", "").strip())
    pm_api_key: str = field(default_factory=lambda:
                            os.getenv("POLYMARKET_API_KEY", "").strip())
    pm_api_secret: str = field(default_factory=lambda:
                               os.getenv("POLYMARKET_API_SECRET", "").strip())
    pm_api_passphrase: str = field(default_factory=lambda:
                                   os.getenv("POLYMARKET_API_PASSPHRASE", "").strip())
    pm_funder: str = field(default_factory=lambda:
                           os.getenv("POLYMARKET_FUNDER_ADDRESS", "").strip())
    # Polymarket wallet signature type: 0=EOA, 1=email/Magic proxy, 2=browser-
    # wallet proxy/Safe, 3=POLY_1271 deposit wallet. A proxy/deposit wallet needs
    # its funder address or balances and signatures will not match the account.
    # Keep the existing-account default (2); new API users normally select 3.
    pm_signature_type: int = field(default_factory=lambda: _i("POLYMARKET_SIGNATURE_TYPE", 2))

    def require_live_credentials(self) -> list[str]:
        """Return list of missing credential names needed for LIVE_TRADING."""
        needed = {"POLYMARKET_PRIVATE_KEY": self.pm_private_key}
        missing = [k for k, v in needed.items() if not v]
        if self.pm_signature_type in (1, 2, 3) and not self.pm_funder:
            missing.append("POLYMARKET_FUNDER_ADDRESS")
        return missing

    def validation_errors(self) -> list[str]:
        """Return unsafe configuration values that must block startup."""
        errors: list[str] = []

        def positive(name: str, value, *, zero_ok: bool = False) -> None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"{name} is not numeric")
                return
            if (not math.isfinite(number)
                    or (number < 0.0 if zero_ok else number <= 0.0)):
                errors.append(f"{name} must be {'>= 0' if zero_ok else '> 0'}")

        def fraction(name: str, value, *, zero_ok: bool = True) -> None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"{name} is not numeric")
                return
            lower = number >= 0.0 if zero_ok else number > 0.0
            if not math.isfinite(number) or not lower or number > 1.0:
                errors.append(f"{name} must be {'[0,1]' if zero_ok else '(0,1]'}")

        def nonnegative(name: str, value) -> None:
            positive(name, value, zero_ok=True)

        def integer_at_least(name: str, value, minimum: int) -> None:
            if isinstance(value, bool):
                errors.append(f"{name} must be an integer >= {minimum}")
                return
            try:
                number = int(value)
            except (TypeError, ValueError):
                errors.append(f"{name} must be an integer >= {minimum}")
                return
            if number != value or number < minimum:
                errors.append(f"{name} must be an integer >= {minimum}")

        def endpoint(name: str, value: str, schemes: set[str]) -> None:
            try:
                parsed = urlparse(str(value))
                scheme = parsed.scheme.lower()
                host = parsed.hostname
                port = parsed.port
            except (TypeError, ValueError) as exc:
                errors.append(f"{name} is not a valid endpoint: {exc}")
                return
            if scheme not in schemes or not host:
                errors.append(
                    f"{name} must use {sorted(schemes)} and include a hostname")
            if port is not None and not 1 <= port <= 65535:
                errors.append(f"{name} port must be between 1 and 65535")
            if parsed.username is not None or parsed.password is not None:
                errors.append(f"{name} must not embed URL credentials")
            if parsed.fragment:
                errors.append(f"{name} must not contain a URL fragment")

        c, f, r, q, learn = (
            self.cycle, self.feeds, self.risk, self.quant, self.learning)

        raw_mode = os.getenv("BOT_MODE", "DRY_RUN").strip().upper()
        if raw_mode not in {mode.value for mode in BotMode}:
            errors.append(
                "BOT_MODE must be DRY_RUN, PAPER_TRADING, or LIVE_TRADING")

        positive("cycle.market_seconds", c.market_seconds)
        nonnegative("cycle.discovery_lead", c.discovery_lead)
        nonnegative("cycle.trade_window_open", c.trade_window_open)
        nonnegative("cycle.trade_window_close", c.trade_window_close)
        nonnegative("cycle.planned_entry_secs", c.planned_entry_secs)
        nonnegative("cycle.next_market_prep_lead_seconds",
                    c.next_market_prep_lead_seconds)
        positive("cycle.next_market_prep_poll_seconds",
                 c.next_market_prep_poll_seconds)
        positive("cycle.next_market_book_max_age_seconds",
                 c.next_market_book_max_age_seconds)
        positive("cycle.next_market_prep_http_timeout_seconds",
                 c.next_market_prep_http_timeout_seconds)
        nonnegative("cycle.startup_warmup_seconds", c.startup_warmup_seconds)
        nonnegative("cycle.force_entry_after_secs", c.force_entry_after_secs)
        if c.force_entry_after_secs >= c.market_seconds:
            errors.append("cycle.force_entry_after_secs must be < market_seconds")
        positive("cycle.trade_poll_interval", c.trade_poll_interval)
        nonnegative("cycle.lock_window", c.lock_window)
        nonnegative("cycle.resolution_grace", c.resolution_grace)
        positive("cycle.settlement_timeout", c.settlement_timeout)
        positive("cycle.settlement_poll_interval", c.settlement_poll_interval)
        nonnegative("cycle.settlement_sim_lag", c.settlement_sim_lag)
        positive("cycle.discovery_retry_base_delay", c.discovery_retry_base_delay)
        positive("cycle.discovery_retry_max_delay", c.discovery_retry_max_delay)
        nonnegative("cycle.book_snapshot_interval", c.book_snapshot_interval)
        if not 0 <= c.trade_window_close < c.trade_window_open <= c.market_seconds:
            errors.append("cycle windows must satisfy 0 <= close < open <= market_seconds")
        if not 0 <= c.lock_window <= c.trade_window_close:
            errors.append("cycle.lock_window must be between 0 and trade_window_close")
        if c.discovery_retry_max_delay < c.discovery_retry_base_delay:
            errors.append("cycle discovery retry max must be >= retry base")
        if c.settlement_timeout < c.resolution_grace:
            errors.append("cycle.settlement_timeout must be >= resolution_grace")
        if c.require_prepared_market and not c.next_market_prep_enabled:
            errors.append(
                "cycle.next_market_prep_enabled must be true when "
                "require_prepared_market is enabled")

        positive("feeds.stale_feed_seconds", f.stale_feed_seconds)
        positive("feeds.ws_open_timeout", f.ws_open_timeout)
        positive("feeds.ws_read_timeout", f.ws_read_timeout)
        positive("feeds.ws_quiet_read_timeout", f.ws_quiet_read_timeout)
        positive("feeds.ws_pm_read_timeout", f.ws_pm_read_timeout)
        positive("feeds.ws_ping_interval", f.ws_ping_interval)
        positive("feeds.ws_ping_timeout", f.ws_ping_timeout)
        positive("feeds.ws_close_timeout", f.ws_close_timeout)
        positive("feeds.ws_heartbeat_interval", f.ws_heartbeat_interval)
        positive("feeds.ws_pm_heartbeat_interval", f.ws_pm_heartbeat_interval)
        positive("feeds.ws_shutdown_timeout", f.ws_shutdown_timeout)
        positive("feeds.reconnect_base_delay", f.reconnect_base_delay)
        positive("feeds.reconnect_max_delay", f.reconnect_max_delay)
        fraction("feeds.reconnect_jitter", f.reconnect_jitter)
        integer_at_least("feeds.reconnect_recovery_messages",
                         f.reconnect_recovery_messages, 2)
        integer_at_least("feeds.ws_max_queue", f.ws_max_queue, 1)
        integer_at_least("feeds.ws_snapshot_queue", f.ws_snapshot_queue, 1)
        integer_at_least("feeds.ws_trade_queue", f.ws_trade_queue, 1)
        integer_at_least("feeds.ws_critical_queue", f.ws_critical_queue, 1)
        integer_at_least("feeds.ws_max_frame_bytes", f.ws_max_frame_bytes, 16 * 1024)
        integer_at_least("feeds.ws_write_limit", f.ws_write_limit, 4 * 1024)
        nonnegative("feeds.ws_live_edge_drain_ms", f.ws_live_edge_drain_ms)
        nonnegative("feeds.latency_zero_deadband_ms", f.latency_zero_deadband_ms)
        fraction("feeds.latency_ewma_alpha", f.latency_ewma_alpha)
        positive("feeds.event_loop_lag_interval", f.event_loop_lag_interval)
        positive("feeds.clock_auto_correction_max_sec",
                 f.clock_auto_correction_max_sec)
        integer_at_least("feeds.clock_sample_count", f.clock_sample_count, 3)
        nonnegative("feeds.clock_sample_spread_sec", f.clock_sample_spread_sec)
        positive("feeds.global_flow_stale_seconds", f.global_flow_stale_seconds)
        positive("feeds.global_flow_max_event_lag_seconds",
                 f.global_flow_max_event_lag_seconds)
        nonnegative("feeds.global_flow_max_future_skew_seconds",
                    f.global_flow_max_future_skew_seconds)
        fraction("feeds.global_flow_max_price_deviation",
                 f.global_flow_max_price_deviation, zero_ok=False)
        integer_at_least("feeds.global_flow_min_spot_venues",
                         f.global_flow_min_spot_venues, 1)
        integer_at_least("feeds.global_flow_min_perp_venues",
                         f.global_flow_min_perp_venues, 1)
        fraction("feeds.global_flow_min_coverage",
                 f.global_flow_min_coverage, zero_ok=False)
        positive("feeds.global_flow_latency_half_life_ms",
                 f.global_flow_latency_half_life_ms)
        nonnegative("feeds.dns_cache_ttl", f.dns_cache_ttl)
        integer_at_least("feeds.http_pool_limit", f.http_pool_limit, 1)
        integer_at_least("feeds.http_pool_per_host", f.http_pool_per_host, 1)
        positive("feeds.http_keepalive_timeout", f.http_keepalive_timeout)
        if f.reconnect_max_delay < f.reconnect_base_delay:
            errors.append("feeds.reconnect_max_delay must be >= reconnect_base_delay")
        for name in ("ws_open_timeout", "ws_ping_interval", "ws_ping_timeout",
                     "ws_close_timeout", "ws_read_timeout",
                     "ws_quiet_read_timeout", "ws_pm_read_timeout",
                     "ws_heartbeat_interval", "ws_pm_heartbeat_interval",
                     "ws_shutdown_timeout"):
            if float(getattr(f, name)) > 600.0:
                errors.append(f"feeds.{name} must be <= 600 seconds")
        if f.ws_shutdown_timeout > 60.0:
            errors.append("feeds.ws_shutdown_timeout must be <= 60 seconds")
        if f.reconnect_max_delay > 300.0:
            errors.append("feeds.reconnect_max_delay must be <= 300 seconds")
        if f.ws_live_edge_drain_ms > 25.0:
            errors.append("feeds.ws_live_edge_drain_ms must be <= 25ms")
        for name in ("ws_max_queue", "ws_snapshot_queue", "ws_trade_queue",
                     "ws_critical_queue"):
            if int(getattr(f, name)) > 4096:
                errors.append(f"feeds.{name} must be <= 4096")
        if f.ws_max_frame_bytes > 1024 * 1024:
            errors.append("feeds.ws_max_frame_bytes must be <= 1048576 (1 MiB)")
        if f.ws_write_limit > 1024 * 1024:
            errors.append("feeds.ws_write_limit must be <= 1048576")
        if f.ws_write_limit > f.ws_max_frame_bytes:
            errors.append("feeds.ws_write_limit must be <= ws_max_frame_bytes")
        if f.event_loop_lag_interval > 1.0:
            errors.append("feeds.event_loop_lag_interval must be <= 1 second")
        if f.dns_cache_ttl > 86_400:
            errors.append("feeds.dns_cache_ttl must be <= 86400 seconds")
        if f.http_pool_limit > 1024:
            errors.append("feeds.http_pool_limit must be <= 1024")
        if f.http_pool_per_host > f.http_pool_limit:
            errors.append("feeds.http_pool_per_host must be <= http_pool_limit")
        if f.http_keepalive_timeout > 300.0:
            errors.append("feeds.http_keepalive_timeout must be <= 300 seconds")
        if f.clock_auto_correction_max_sec > 5.0:
            errors.append("feeds.clock_auto_correction_max_sec must be <= 5 seconds")
        if f.clock_sample_spread_sec > f.clock_auto_correction_max_sec:
            errors.append("feeds.clock_sample_spread_sec must be <= clock auto-correction cap")
        if f.proxy_mode not in {"DISABLED", "EXPLICIT", "AUTO"}:
            errors.append("QPX_PROXY_MODE must be DISABLED, EXPLICIT, or AUTO")
        if f.proxy_mode == "EXPLICIT":
            parsed_proxy = urlparse(f.proxy_url)
            try:
                proxy_port = parsed_proxy.port
            except ValueError:
                proxy_port = -1
            if (parsed_proxy.scheme.lower() not in {
                    "http", "https", "socks", "socks4", "socks4a", "socks5", "socks5h"}
                    or not parsed_proxy.hostname or parsed_proxy.fragment
                    or parsed_proxy.query or parsed_proxy.path not in {"", "/"}
                    or proxy_port == -1):
                errors.append("QPX_PROXY_URL must be a valid explicit HTTP/SOCKS proxy URL")
        elif f.proxy_url:
            errors.append("QPX_PROXY_URL requires QPX_PROXY_MODE=EXPLICIT")
        if self.mode == BotMode.LIVE_TRADING and f.proxy_mode == "AUTO":
            errors.append("LIVE_TRADING forbids QPX_PROXY_MODE=AUTO; choose DISABLED or EXPLICIT")
        for raw_server in str(f.dns_nameservers or "").split(","):
            server = raw_server.strip()
            if not server:
                continue
            try:
                ipaddress.ip_address(server)
            except ValueError:
                errors.append(f"QPX_DNS_SERVERS contains a non-IP value: {server!r}")
        for name in (
            "binance_ws", "binance_depth_ws", "binance_ws_fallback",
            "binance_depth_ws_fallback", "coinbase_ws", "okx_ws",
            "okx_ws_fallback", "bybit_ws", "kraken_ws", "bitfinex_ws",
            "bitstamp_ws", "polymarket_ws", "polymarket_user_ws",
            "polymarket_live_ws", "binance_futures_ws", "deribit_ws",
        ):
            endpoint(f"feeds.{name}", getattr(f, name), {"ws", "wss"})
        for name in (
            "binance_rest", "polymarket_clob_rest", "polymarket_gamma_rest",
            "polymarket_site_rest", "binance_futures_rest",
        ):
            endpoint(f"feeds.{name}", getattr(f, name), {"http", "https"})
        if self.mode == BotMode.LIVE_TRADING:
            for name in (
                "binance_ws", "binance_depth_ws", "binance_ws_fallback",
                "binance_depth_ws_fallback", "coinbase_ws", "okx_ws",
                "okx_ws_fallback", "bybit_ws", "kraken_ws", "bitfinex_ws",
                "bitstamp_ws", "polymarket_ws", "polymarket_user_ws",
                "polymarket_live_ws", "binance_futures_ws", "deribit_ws",
            ):
                endpoint(f"feeds.{name}", getattr(f, name), {"wss"})
            for name in (
                "binance_rest", "polymarket_clob_rest", "polymarket_gamma_rest",
                "polymarket_site_rest", "binance_futures_rest",
            ):
                endpoint(f"feeds.{name}", getattr(f, name), {"https"})

        positive("risk.starting_bankroll", r.starting_bankroll)
        fraction("risk.max_position_fraction", r.max_position_fraction, zero_ok=False)
        positive("risk.min_position_usd", r.min_position_usd)
        fraction("risk.daily_loss_limit", r.daily_loss_limit, zero_ok=False)
        integer_at_least("risk.max_consecutive_losses", r.max_consecutive_losses, 1)
        fraction("risk.max_slippage", r.max_slippage, zero_ok=False)
        positive("risk.min_liquidity_usd", r.min_liquidity_usd)
        fraction("risk.kelly_fraction", r.kelly_fraction, zero_ok=False)
        positive("risk.max_volatility", r.max_volatility)
        fraction("risk.max_drawdown_limit", r.max_drawdown_limit, zero_ok=False)
        positive("risk.size_lat_ceiling_ms", r.size_lat_ceiling_ms)
        positive("risk.size_liq_ref_usd", r.size_liq_ref_usd)
        fraction("risk.ptb_gap_min_frac", r.ptb_gap_min_frac)
        fraction("risk.ptb_gap_late_frac", r.ptb_gap_late_frac)
        nonnegative("risk.time_late_guard", r.time_late_guard)
        nonnegative("risk.time_normal_close", r.time_normal_close)
        nonnegative("risk.time_hard_close", r.time_hard_close)
        positive("risk.kill_latency_ms", r.kill_latency_ms)
        integer_at_least("risk.kill_clob_errors", r.kill_clob_errors, 1)
        nonnegative("risk.kill_cooldown_sec", r.kill_cooldown_sec)
        nonnegative("risk.live_min_seconds_left", r.live_min_seconds_left)
        integer_at_least("risk.live_order_attempts", r.live_order_attempts, 1)
        nonnegative("risk.live_order_retry_delay", r.live_order_retry_delay)
        positive("risk.live_call_timeout", r.live_call_timeout)
        fraction("risk.taker_fee_rate", r.taker_fee_rate)
        fraction("risk.min_execution_edge", r.min_execution_edge)
        positive("risk.live_balance_refresh_sec", r.live_balance_refresh_sec)
        positive("risk.redemption_check_sec", r.redemption_check_sec)
        if not r.time_hard_close <= r.time_normal_close <= r.time_late_guard:
            errors.append("risk time guards must satisfy hard_close <= normal_close <= late_guard")
        if r.ptb_gap_late_frac < r.ptb_gap_min_frac:
            errors.append("risk.ptb_gap_late_frac must be >= ptb_gap_min_frac")

        fraction("quant.min_confidence", q.min_confidence)
        fraction("quant.min_confidence_floor", q.min_confidence_floor)
        fraction("quant.min_edge", q.min_edge)
        fraction("quant.edge_open", q.edge_open)
        fraction("quant.min_displacement_frac", q.min_displacement_frac)
        fraction("quant.market_blend_weight", q.market_blend_weight)
        fraction("quant.unvalidated_tilt_scale", q.unvalidated_tilt_scale)
        positive("quant.vol_floor", q.vol_floor)
        positive("quant.vol_prior", q.vol_prior)
        positive("quant.vol_cap", q.vol_cap)
        positive("quant.vol_tau", q.vol_tau)
        positive("quant.bridge_t_dof", q.bridge_t_dof)
        positive("quant.tilt_k", q.tilt_k)
        integer_at_least("quant.calib_min_samples", q.calib_min_samples, 1)
        positive("quant.calib_half_life", q.calib_half_life)
        integer_at_least("quant.signal_model_min_samples", q.signal_model_min_samples, 1)
        positive("quant.signal_model_l2", q.signal_model_l2)
        integer_at_least("quant.scalein_max_adds", q.scalein_max_adds, 0)
        fraction("quant.scalein_edge_step", q.scalein_edge_step)
        fraction("quant.scalein_initial_fraction", q.scalein_initial_fraction,
                 zero_ok=False)
        nonnegative("quant.snipe_window", q.snipe_window)
        nonnegative("quant.snipe_close", q.snipe_close)
        fraction("quant.snipe_min_prob", q.snipe_min_prob, zero_ok=False)
        fraction("quant.snipe_min_edge", q.snipe_min_edge)
        if not q.vol_floor <= q.vol_prior <= q.vol_cap:
            errors.append("quant volatility bounds must satisfy floor <= prior <= cap")
        if q.edge_open < q.min_edge:
            errors.append("quant.edge_open must be >= quant.min_edge")
        if q.min_confidence_floor > q.min_confidence:
            errors.append("quant.min_confidence_floor must be <= quant.min_confidence")
        if q.snipe_close > q.snipe_window:
            errors.append("quant.snipe_close must be <= quant.snipe_window")
        try:
            weights = [float(value) for value in q.weights.values()]
        except (AttributeError, TypeError, ValueError):
            weights = []
        if (not weights or any(not math.isfinite(value) or value < 0.0
                               for value in weights) or sum(weights) <= 0.0):
            errors.append("quant.weights must contain finite non-negative values with positive sum")

        integer_at_least("learning.event_queue_size", learn.event_queue_size, 1)
        integer_at_least("learning.event_batch_size", learn.event_batch_size, 1)
        positive("learning.event_flush_seconds", learn.event_flush_seconds)
        integer_at_least("learning.event_max_payload_bytes",
                         learn.event_max_payload_bytes, 1024)
        integer_at_least("learning.event_queue_max_bytes",
                         learn.event_queue_max_bytes, 1024 * 1024)
        positive("learning.open_interest_poll_seconds", learn.open_interest_poll_seconds)
        integer_at_least("learning.min_training_markets", learn.min_training_markets, 1)
        fraction("learning.min_feature_coverage", learn.min_feature_coverage)
        positive("learning.interval_z", learn.interval_z)
        fraction("learning.conservative_edge", learn.conservative_edge)
        fraction("learning.min_fill_probability", learn.min_fill_probability)
        nonnegative("learning.no_trade_final_seconds", learn.no_trade_final_seconds)
        integer_at_least("learning.shadow_min_predictions",
                         learn.shadow_min_predictions, 1)
        positive("learning.artifact_max_age_days", learn.artifact_max_age_days)
        positive("learning.sample_max_chainlink_age_seconds",
                 learn.sample_max_chainlink_age_seconds)
        positive("learning.sample_max_book_age_seconds",
                 learn.sample_max_book_age_seconds)
        positive("learning.sample_max_latency_ms", learn.sample_max_latency_ms)
        integer_at_least("learning.runtime_guard_min_markets",
                         learn.runtime_guard_min_markets, 1)
        integer_at_least("learning.runtime_guard_window_markets",
                         learn.runtime_guard_window_markets, 1)
        nonnegative("learning.runtime_guard_max_brier_regression",
                    learn.runtime_guard_max_brier_regression)
        fraction("learning.runtime_guard_max_ece",
                 learn.runtime_guard_max_ece)
        fraction("learning.runtime_guard_min_quality_rate",
                 learn.runtime_guard_min_quality_rate)
        nonnegative("learning.runtime_guard_max_psi",
                    learn.runtime_guard_max_psi)
        fraction("learning.runtime_guard_max_missing",
                 learn.runtime_guard_max_missing)
        positive("learning.runtime_guard_cache_seconds",
                 learn.runtime_guard_cache_seconds)
        if learn.runtime_guard_min_markets > learn.runtime_guard_window_markets:
            errors.append(
                "learning.runtime_guard_min_markets must be <= "
                "runtime_guard_window_markets")
        if learn.runtime_guard_window_markets > 10_000:
            errors.append(
                "learning.runtime_guard_window_markets must be <= 10000")
        if learn.model_mode not in {"LEGACY", "SHADOW", "VALIDATED"}:
            errors.append("learning.model_mode must be LEGACY, SHADOW, or VALIDATED")
        if learn.event_queue_size > 1_000_000:
            errors.append("learning.event_queue_size must be <= 1000000")
        if learn.event_batch_size > learn.event_queue_size:
            errors.append("learning.event_batch_size must be <= event_queue_size")
        if learn.event_max_payload_bytes > 1024 * 1024:
            errors.append("learning.event_max_payload_bytes must be <= 1048576")
        if learn.event_queue_max_bytes > 1024 * 1024 * 1024:
            errors.append("learning.event_queue_max_bytes must be <= 1 GiB")
        if r.live_order_type not in {"FOK", "FAK"}:
            errors.append("risk.live_order_type must be FOK or FAK")
        if self.pm_signature_type not in {0, 1, 2, 3}:
            errors.append("POLYMARKET_SIGNATURE_TYPE must be 0, 1, 2, or 3")
        l2_values = (self.pm_api_key, self.pm_api_secret, self.pm_api_passphrase)
        if any(l2_values) and not all(l2_values):
            errors.append(
                "POLYMARKET_API_KEY, POLYMARKET_API_SECRET, and "
                "POLYMARKET_API_PASSPHRASE must be supplied together")
        if self.pm_private_key:
            key = self.pm_private_key[2:] if self.pm_private_key.startswith("0x") \
                else self.pm_private_key
            if len(key) != 64 or any(char not in "0123456789abcdefABCDEF" for char in key):
                errors.append("POLYMARKET_PRIVATE_KEY must be a 32-byte hexadecimal key")
        if self.pm_funder:
            address = self.pm_funder
            if (len(address) != 42 or not address.startswith("0x")
                    or any(char not in "0123456789abcdefABCDEF" for char in address[2:])):
                errors.append("POLYMARKET_FUNDER_ADDRESS must be a 20-byte 0x address")
        if self.mode == BotMode.LIVE_TRADING:
            if not f.global_flow_enabled:
                errors.append("LIVE_TRADING requires QPX_GLOBAL_FLOW_ENABLED=1")
            if f.global_flow_min_spot_venues < 3:
                errors.append("LIVE_TRADING requires at least 3 global spot-flow venues")
        return errors


# Singleton accessor
_CONFIG: Config | None = None


def get_config() -> Config:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = Config()
    return _CONFIG


if __name__ == "__main__":
    c = get_config()
    print(f"QUANTUM PRIME X config @ {et_stamp()}")
    print(f"  mode          = {c.mode.value}")
    # LIVE: the bot seeds bankroll from the REAL Polymarket USDC balance at startup
    # (main.py), so show THAT here — the static STARTING_BANKROLL is a paper/fallback
    # default and misleads in live. Read-only; never places an order.
    if c.mode == BotMode.LIVE_TRADING:
        try:
            from live_balance import fetch_live_usdc_balance
            _bal = fetch_live_usdc_balance()
        except Exception:
            _bal = None
        if _bal is not None:
            print(f"  bankroll      = ${_bal:,.2f}  (REAL live USDC — what the bot sizes on)")
        else:
            print(f"  bankroll      = ${c.risk.starting_bankroll:,.2f}  "
                  f"(config fallback — LIVE balance read FAILED)")
    else:
        print(f"  bankroll      = ${c.risk.starting_bankroll:,.2f}  (paper default)")
    print(f"  max pos frac  = {c.risk.max_position_fraction:.0%}")
    print(f"  min conf      = {c.quant.min_confidence:.0%}")
    print(f"  min edge      = {c.quant.min_edge:.0%}")
    print(f"  ensemble wts  = {c.quant.weights} (sum={sum(c.quant.weights.values()):.2f})")
    if c.mode == BotMode.LIVE_TRADING:
        missing = c.require_live_credentials()
        print(f"  missing creds = {missing or 'none'}")
