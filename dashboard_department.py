"""
dashboard_department.py — Institutional trading command center for QUANTUM PRIME X.

A Rich Layout-based terminal command center. DISPLAY-ONLY: it consumes the
StateManager snapshot, the MarketData buffers, the latest Prediction/Settlement
objects pushed to it, and the EventBus (for lifecycle phase + infra telemetry).
It never computes trading logic — every number shown is produced upstream.

Design: futuristic HUD — neon double-line panels per section, a command-bar
    header with a live SYS health gauge, glyph accents (◢ ◣ ▰ ▸ ◉). The optional
    ``quant`` view is a dense, cream-paper trading ledger inspired by classic
    exchange terminals: KPI cards, execution stages, an explainable decision
    graph, real-data robustness cells, equity, outcome distribution, and tape.
    Color is strictly by meaning:
    green=bullish/healthy/win  red=bearish/error/loss  yellow=warning/pending
    cyan/blue=neutral market   magenta=model/quant      gray=inactive/unknown

View modes (selected at construction, surfaced via `python main.py --dashboard MODE`):
    quant    retro light-theme quant terminal (default; best at 140x46+)
    full     three-column command center + infrastructure footer
    compact  one-screen essentials
    focus    decision-only view
    debug    raw telemetry: feeds, event counts, state snapshot, latency pctiles
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections import Counter, deque
from datetime import datetime
from typing import Optional

from config import ET, get_config, now_et
from event_bus import Event, EventType, get_bus
from logger import get_logger
from market_outlook import NextMarketOutlook
from model_registry import get_registry
from portfolio_department import PortfolioDepartment
from quant_department import Prediction
from settlement_department import Settlement
from state_manager import get_state

log = get_logger("system")

try:
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.live import Live
    from rich.text import Text
    from rich.align import Align
    from rich.panel import Panel
    from rich.table import Table
    from rich import box
    from rich.markup import escape as rich_escape

    _HAS_RICH = True
except Exception:  # pragma: no cover
    _HAS_RICH = False

    def rich_escape(value) -> str:
        return str(value)


# ============================================================================
# Visual component primitives (pure presentation)
# ============================================================================
SPARK = "▁▂▃▄▅▆▇█"
DOT = "◉"
_GRAD = "▏▎▍▌▋▊▉█"  # 1/8 .. 8/8 horizontal cells for sub-cell gauge precision

# How long the core transports may sit in warm-up before the dashboard stops
# calling it STARTING and calls it what it is. Generous enough to cover a cold
# start plus a slow first Polymarket book, short enough that a reconnect loop
# cannot hide behind it for a whole trading session.
_CORE_STARTING_GRACE_SECS = 45.0

_STATUS_COLOR = {
    "LIVE": "green",
    "ONLINE": "green",
    "CONNECTING": "yellow",
    "WAITING": "yellow",
    "STALE": "yellow",
    "DISCONNECTED": "red",
}

# Retro quant-ledger palette, dark variant.  Hex colors keep the view consistent
# across modern true-color terminals; the existing HUD modes retain named colors.
# Accents are lifted relative to the old light theme so they carry contrast on a
# true-black field. The *_SOFT tones stay light because they are used as CHIP
# BACKGROUNDS, not as text — chips print Q_CHIP_INK on them and read as bright
# badges against the black panel.
Q_BG = "#000000"
Q_BG_ALT = "#0c0c0c"
Q_INK = "#e6e3d5"
Q_MUTED = "#8b8778"
Q_BORDER = "#3c3b33"
Q_GREEN = "#22c98a"
Q_GREEN_SOFT = "#b9dfc7"
Q_RED = "#ff4d6d"
Q_RED_SOFT = "#ecc0c8"
Q_GOLD = "#e0a020"
Q_GOLD_SOFT = "#ead79c"
Q_TEAL = "#2ab7ba"
Q_BLUE = "#6f8fd8"
Q_VIOLET = "#a78bde"
# Text colour printed ON the *_SOFT chip backgrounds. Kept dark on purpose: the
# body ink is now light, and light-on-pastel would be unreadable.
Q_CHIP_INK = "#101009"


def qbar(frac: float, width: int = 10, color: str = Q_GREEN) -> str:
    try:
        value = max(0.0, min(1.0, float(frac)))
    except (TypeError, ValueError, OverflowError):
        value = 0.0
    filled = round(value * width)
    return f"[{color}]{'█' * filled}[/][{Q_BORDER}]{'░' * (width - filled)}[/]"


def motion_track(
    width: int,
    phase: int,
    color: str = Q_TEAL,
    *,
    reverse: bool = False,
    active: bool = True,
) -> str:
    """Fixed-width animated packet rail used only by the dashboard renderer.

    ``phase`` is explicit so the primitive is deterministic in tests.  A
    negative phase disables motion for reduced-motion terminals.  The glyphs
    never encode a trade approval; callers separately label the real state.
    """
    width = max(3, int(width))
    if not active:
        return f"[{Q_BORDER}]{'·' * width}[/]"
    if phase < 0:
        return f"[{Q_BORDER}]{'─' * width}[/]"
    direction = -1 if reverse else 1
    head = (phase * direction) % width
    tail_one = (head - direction) % width
    tail_two = (head - 2 * direction) % width
    cells: list[str] = []
    for index in range(width):
        if index == head:
            cells.append(f"[bold {color}]◆[/]")
        elif index == tail_one:
            cells.append(f"[{color}]●[/]")
        elif index == tail_two:
            cells.append(f"[{Q_MUTED}]·[/]")
        else:
            cells.append(f"[{Q_BORDER}]─[/]")
    return "".join(cells)


def pulse_field(values, width: int = 88, height: int = 5, phase: int = 0) -> list[str]:
    """Render a connected, price-scaled matrix from observed ticks only.

    Resampling, grid shading, and the gold scanner are presentation-only. Every
    plotted turn comes from the supplied tick buffer and never feeds trading
    logic. The fixed-width price axis keeps the chart honest and stable.
    """
    clean = _finite_values(values)
    width = max(16, int(width))
    height = max(3, int(height))
    if len(clean) < 4:
        return [f"[{Q_MUTED}]collecting observed BTC ticks…[/]"] + [
            "" for _ in range(height - 1)
        ]

    axis_width = 10
    plot_width = max(6, width - axis_width)
    last_index = len(clean) - 1
    samples = [
        clean[round(index * last_index / (plot_width - 1))]
        for index in range(plot_width)
    ]
    low, high = min(samples), max(samples)
    span = high - low

    def row_for(value: float) -> int:
        if not math.isfinite(span) or span <= 0:
            return height // 2
        level = round((value - low) / span * (height - 1))
        return height - 1 - max(0, min(height - 1, level))

    def axis_label(value: float) -> str:
        if abs(value) < 10_000_000:
            text = f"${value:,.0f}"
        else:
            text = f"{value:.0e}"
        if len(text) > 8:
            text = f"{value:.0e}"
        return text[:8].rjust(8)

    # glyph, Rich style, draw priority
    canvas: list[list[tuple[str, str, int]]] = [
        [(" ", Q_MUTED, 0) for _ in range(plot_width)] for _ in range(height)
    ]

    def paint(row: int, column: int, glyph: str, style: str, priority: int) -> None:
        if priority >= canvas[row][column][2]:
            canvas[row][column] = (glyph, style, priority)

    rows = [row_for(value) for value in samples]
    guide_rows = {0, height // 2, height - 1, rows[-1]}
    vertical_guides = {
        max(0, min(plot_width - 1, round(plot_width * fraction)))
        for fraction in (0.25, 0.5, 0.75)
    }
    for row in range(height):
        for column in range(plot_width):
            if column in vertical_guides:
                paint(row, column, "┊", Q_BORDER, 1)
            elif row in guide_rows and column % 2 == 0:
                guide_color = Q_VIOLET if row == rows[-1] else Q_BORDER
                paint(row, column, "·", guide_color, 1)

    # A subtle direction-colored area fill makes the price path readable without
    # inventing volume. It is derived only from each adjacent observed move.
    for column, row in enumerate(rows):
        previous = samples[column - 1] if column else samples[column]
        fill_style = Q_GREEN_SOFT if samples[column] >= previous else Q_RED_SOFT
        for fill_row in range(row + 1, height):
            if (column + fill_row) % 2 == 0:
                paint(fill_row, column, "░", fill_style, 2)

    paint(rows[0], 0, "●", f"bold {Q_BLUE}", 5)
    for column in range(1, plot_width):
        previous_row = rows[column - 1]
        row = rows[column]
        delta = samples[column] - samples[column - 1]
        color = Q_GREEN if delta > 0 else Q_RED if delta < 0 else Q_TEAL
        style = f"bold {color}" if abs(row - previous_row) > 1 else color
        for connector_row in range(
            min(previous_row, row) + 1, max(previous_row, row)
        ):
            paint(connector_row, column, "│", style, 4)
        glyph = "╱" if row < previous_row else "╲" if row > previous_row else "─"
        paint(row, column, glyph, style, 5)
    last_color = Q_GREEN if samples[-1] >= samples[0] else Q_RED
    paint(rows[-1], plot_width - 1, "●", f"bold {last_color}", 6)

    scanner = phase % plot_width if phase >= 0 else -1
    lines: list[str] = []
    for row, cells_in_row in enumerate(canvas):
        if math.isfinite(span) and span > 0:
            axis_value = high - (row / (height - 1)) * span
        elif row == 0:
            axis_value = high
        elif row == height - 1:
            axis_value = low
        else:
            axis_value = samples[-1]
        axis_color = (
            Q_VIOLET if row == 0 else Q_BLUE if row == height - 1 else Q_MUTED
        )
        cells = [
            f"[{axis_color}]{axis_label(axis_value)}[/] "
            f"[{Q_BORDER}]┤[/]"
        ]
        for column, (glyph, style, priority) in enumerate(cells_in_row):
            if column == scanner:
                if priority >= 4:
                    cells.append(f"[bold white on {Q_GOLD}]◆[/]")
                else:
                    cells.append(f"[bold {Q_GOLD}]│[/]")
            elif glyph.strip():
                cells.append(f"[{style}]{glyph}[/]")
            else:
                cells.append(" ")
        lines.append("".join(cells))
    return lines

def _finite_values(values) -> list[float]:
    out: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def _format_btc_qty(value: float) -> str:
    """Show small public BTC trades without rounding a non-zero size to zero."""
    try:
        quantity = float(value)
    except (TypeError, ValueError, OverflowError):
        return "—"
    if not math.isfinite(quantity):
        return "—"
    if quantity == 0.0:
        return "0"
    if abs(quantity) >= 0.001:
        return f"{quantity:.3f}"
    return f"{quantity:.8f}".rstrip("0").rstrip(".")


def candle_chart(values: list[float], candles: int = 18, height: int = 5,
                 price_axis: bool = False) -> list[str]:
    """Render honest OHLC candles built only from the visible tick buffer.

    This is presentation-only aggregation; it does not feed the model.  Each
    candle consumes a contiguous slice of ticks and therefore never invents an
    open, high, low, or close.

    `price_axis` labels the top, middle, and bottom rows with the visible
    high/mid/low so a level can actually be read off the chart. Row count is
    unchanged either way, so callers keep their fixed panel height.
    """
    clean = _finite_values(values)
    height = max(3, int(height))
    candles = max(4, int(candles))
    if len(clean) < 4:
        return [f"[{Q_MUTED}]collecting BTC ticks…[/]"] + [
            "" for _ in range(height - 1)
        ]

    count = min(candles, max(2, len(clean) // 2))
    buckets: list[tuple[float, float, float, float]] = []
    for index in range(count):
        start = index * len(clean) // count
        end = max(start + 1, (index + 1) * len(clean) // count)
        chunk = clean[start:end]
        buckets.append((chunk[0], max(chunk), min(chunk), chunk[-1]))

    low = min(row[2] for row in buckets)
    high = max(row[1] for row in buckets)
    span = high - low
    if span <= 0:
        return [f"[{Q_TEAL}]{'─ ' * count}[/]"] + ["" for _ in range(height - 1)]

    def level(value: float) -> int:
        return max(0, min(height - 1, round((value - low) / span * (height - 1))))

    canvas: list[list[str]] = [[" " for _ in buckets] for _ in range(height)]
    colors: list[str] = []
    for column, (opened, peak, trough, closed) in enumerate(buckets):
        top, bottom = level(peak), level(trough)
        open_level, close_level = level(opened), level(closed)
        colors.append(Q_GREEN if closed >= opened else Q_RED)
        for row_level in range(bottom, top + 1):
            canvas[height - 1 - row_level][column] = "│"
        lo_body, hi_body = sorted((open_level, close_level))
        for row_level in range(lo_body, hi_body + 1):
            canvas[height - 1 - row_level][column] = "█"

    lines: list[str] = []
    for row_index, row in enumerate(canvas):
        body = "".join(
            f"[{colors[index]}]{glyph}[/] " for index, glyph in enumerate(row)
        ).rstrip()
        if not price_axis:
            lines.append(body)
            continue
        if row_index == 0:
            label = f"{high:,.0f}"
        elif row_index == height - 1:
            label = f"{low:,.0f}"
        elif row_index == height // 2:
            label = f"{(low + high) / 2.0:,.0f}"
        else:
            label = ""
        lines.append(f"[{Q_MUTED}]{label:>8}┤[/]{body}")
    return lines


def histogram_chart(values: list[float], bins: int = 12, height: int = 4) -> list[str]:
    """Small signed histogram for recorded official PnL observations."""
    clean = _finite_values(values)
    bins = max(5, int(bins))
    height = max(2, int(height))
    if len(clean) < 2:
        return [f"[{Q_MUTED}]awaiting official settlements…[/]"] + [
            "" for _ in range(height - 1)
        ]
    low, high = min(clean), max(clean)
    if high == low:
        low, high = low - 0.5, high + 0.5
    counts = [0] * bins
    for value in clean:
        index = min(bins - 1, int((value - low) / (high - low) * bins))
        counts[index] += 1
    peak = max(counts) or 1
    scaled = [round(value / peak * height) for value in counts]
    lines = []
    for row in range(height, 0, -1):
        cells = []
        for index, value in enumerate(scaled):
            centre = low + (index + 0.5) / bins * (high - low)
            color = Q_GREEN if centre >= 0 else Q_RED
            cells.append(f"[{color}]{'█' if value >= row else ' '}[/]")
        lines.append(" ".join(cells))
    return lines


def pulse_dot(color: str, glyphs: str = "◉◎") -> str:
    """A status dot that visibly 'breathes' at 2 Hz so a healthy/live element
    reads as alive on a refreshing screen (display-only cosmetic pulse)."""
    on = int(time.monotonic() * 2) % 2 == 0
    return f"[{color}]{glyphs[0] if on else glyphs[1]}[/]"


def scan_bar(width: int = 4, reverse: bool = False) -> str:
    """A bright cell bouncing across `width` dim cells — a radar-style scanning
    shimmer. Time-driven, so it animates on the live frame (display-only)."""
    period = 2 * (width - 1) if width > 1 else 1
    phase = int(time.monotonic() * 6) % period
    pos = phase if phase < width else period - phase  # ping-pong 0..w-1..0
    if reverse:
        pos = width - 1 - pos
    return "".join(
        "[bold white]▰[/]" if i == pos else "[bright_black]▱[/]" for i in range(width)
    )


def neon_rule(width: int, label: str = "", color: str = "cyan") -> str:
    """Full-width HUD divider with capped ends and an optional centered tag."""
    width = max(20, int(width))
    if label:
        lab = f" {label} "
        left = (width - len(lab) - 2) // 2
        right = width - len(lab) - left - 2
        line = "╾" + "─" * left + lab + "─" * right + "╼"
    else:
        line = "╾" + "─" * (width - 2) + "╼"
    return f"[{color}]{line}[/]"


def spark(values: list[float], width: int = 60) -> str:
    if not values:
        return "[bright_black]—[/]"
    vals = values[-width:]
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return f"[cyan]{SPARK[3] * len(vals)}[/]"
    span = hi - lo
    chars = "".join(SPARK[int((v - lo) / span * (len(SPARK) - 1))] for v in vals)
    color = "green" if vals[-1] >= vals[0] else "red"
    return f"[{color}]{chars}[/]"


def hbar(
    frac: float, width: int = 14, color: str = "cyan", fill: str = "█", empty: str = "░"
) -> str:
    frac = max(0.0, min(1.0, frac))
    if fill != "█":  # custom glyph: keep the simple whole-cell bar
        n = round(frac * width)
        return f"[{color}]{fill * n}[/][bright_black]{empty * (width - n)}[/]"
    # default gauge: 1/8-cell precision with a bright partial leading cap
    units = frac * width
    full = int(units)
    used = full
    cap = ""
    if full < width:
        idx = round((units - full) * 8)
        if idx > 0:
            cap = _GRAD[idx - 1]
            used = full + 1
    return f"[{color}]{'█' * full}{cap}[/][bright_black]{empty * (width - used)}[/]"


def signed_bar(value: float, width: int = 12) -> str:
    """Center-origin bar for a [-1,1] score."""
    value = max(-1.0, min(1.0, value))
    half = width // 2
    n = round(abs(value) * half)
    if value >= 0:
        left = " " * half
        right = f"[green]{'█' * n}[/][bright_black]{'░' * (half - n)}[/]"
    else:
        left = f"[bright_black]{'░' * (half - n)}[/][red]{'█' * n}[/]"
        right = " " * half
    return f"{left}│{right}"


def conf_gauge(c: float, width: int = 15) -> tuple[str, str]:
    label = "STRONG" if c >= 0.66 else "MODERATE" if c >= 0.40 else "WEAK"
    color = "green" if c >= 0.66 else "yellow" if c >= 0.40 else "bright_black"
    return f"CONFIDENCE {c:.1%}  [{color}]{label}[/]", hbar(c, width, color)


def ev_meter(ev: float) -> str:
    if ev > 0.02:
        color, label = "green", "POSITIVE EDGE"
    elif ev < -0.02:
        color, label = "red", "NEGATIVE EDGE"
    else:
        color, label = "yellow", "FLAT"
    return f"EV {ev:+.3f}  [{color}]{label}[/]"


def lat_color(ms: float) -> str:
    return (
        "green" if ms < 30 else "cyan" if ms < 100 else "yellow" if ms < 300 else "red"
    )


def lat_label(ms: float) -> str:
    return "FAST" if ms < 30 else "OK" if ms < 100 else "SLOW" if ms < 300 else "LAGGED"


def feed_line(name: str, status: str, ms: float, compact: bool = False) -> str:
    col = _STATUS_COLOR.get(status, "bright_black")
    dot = pulse_dot(col) if status == "LIVE" else f"[{col}]{DOT}[/]"
    show = "ONLINE" if status == "LIVE" else status
    if compact:  # narrow column: drop the FAST/OK word (the ms colour conveys it)
        return f"{name:<11}{dot} {show:<12}[{lat_color(ms)}]{ms:>4.0f}ms[/]"
    return f"{name:<11}{dot} {show:<12}[{lat_color(ms)}]{ms:>4.0f}ms {lat_label(ms)}[/]"


def trade_strip(results: list[str]) -> str:
    if not results:
        return "[bright_black]no settled trades yet[/]"
    cells = []
    for r in results:
        if r == "WIN":
            cells.append("[bold green]W[/]")
        elif r == "LOSS":
            cells.append("[bold red]L[/]")
        else:
            cells.append("[bright_black]·[/]")
    return "  ".join(cells)


def ptb_indicator(btc: Optional[float], ptb: Optional[float]) -> str:
    if btc is None or ptb is None:
        return "[bright_black]DIST —[/]"
    dist = btc - ptb
    col, word = (
        ("green", "ABOVE PTB")
        if dist > 0
        else ("red", "BELOW PTB")
        if dist < 0
        else ("bright_black", "AT PTB")
    )
    pct = (dist / ptb * 100) if ptb else 0.0
    return f"DIST {dist:+,.2f} ({pct:+.3f}%)  [{col}]{word}[/]"


def countdown_bar(remaining: Optional[float], total: int, width: int = 14) -> str:
    if remaining is None or remaining < 0 or not total:
        return "[bright_black]--:-- remaining[/]"
    frac = max(0.0, min(1.0, remaining / total))
    mm, ss = divmod(int(remaining), 60)
    col = "green" if frac > 0.5 else "yellow" if frac > 0.2 else "red"
    return f"{mm:02d}:{ss:02d} left  {hbar(frac, width, col)} {frac * 100:.0f}%"


def regime_markup(regime: str) -> str:
    col = {"TRENDING": "green", "VOLATILE": "yellow", "CHOPPY": "cyan"}.get(
        regime, "bright_black"
    )
    return f"[{col}]{regime or '—'}[/]"


PHASES = ["DISCOVERY", "ANALYSIS", "EXECUTED", "AWAITING", "SETTLED"]


def phase_timeline(active_idx: int) -> str:
    """Connected progress rail: filled diamonds for done phases, a highlighted
    pulsing node for the active phase, hollow diamonds ahead, joined by rails
    that light up green up to the current position."""
    nodes = []
    for i, p in enumerate(PHASES):
        if i < active_idx:
            nodes.append(f"[green]◆ {p}[/]")
        elif i == active_idx:
            # active node: a pulsing diamond inside a reverse chip, bracketed by
            # a scanning shimmer sweeping inward from both sides.
            glyph = "◈" if int(time.monotonic() * 4) % 2 == 0 else "◆"
            nodes.append(
                f"{scan_bar(4)}[bold reverse cyan] {glyph} {p} [/]"
                f"{scan_bar(4, reverse=True)}"
            )
        else:
            nodes.append(f"[bright_black]◇ {p}[/]")
    out = []
    for i, node in enumerate(nodes):
        out.append(node)
        if i < len(nodes) - 1:
            conn = "green" if i < active_idx else "bright_black"
            out.append(f"[{conn}] ━━ [/]")
    return "".join(out)


def pctile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    s = sorted(samples)
    k = max(0, min(len(s) - 1, int(round((p / 100) * (len(s) - 1)))))
    return s[k]


def book_ladder(book, levels: int = 5) -> list[str]:
    """Compact depth ladder: asks (red, high->low) then bids (green, high->low),
    each with a size bar scaled to the largest level shown."""
    asks = book.asks[:levels]
    bids = book.bids[:levels]
    sizes = [s for _, s in asks + bids] or [1.0]
    mx = max(sizes) or 1.0
    out: list[str] = []
    for p, s in reversed(asks):  # show highest ask on top
        bar = "█" * max(1, round(s / mx * 8))
        out.append(f"[red]{p:>10,.1f}[/] [bright_black]{s:>5.2f}[/] [red]{bar}[/]")
    mid = book.mid
    spr = book.spread
    if mid is not None:
        out.append(
            f"[bold white]{mid:>10,.1f}[/] [bright_black]mid  spr {spr:.1f}[/]"
            if spr is not None
            else f"[bold white]{mid:>10,.1f}[/] [bright_black]mid[/]"
        )
    for p, s in bids:  # bids high->low under the mid
        bar = "█" * max(1, round(s / mx * 8))
        out.append(f"[green]{p:>10,.1f}[/] [bright_black]{s:>5.2f}[/] [green]{bar}[/]")
    return out or ["[bright_black]book empty[/]"]


def flow_split(buy: float, sell: float, width: int = 16) -> str:
    """Two-sided buy/sell aggressor volume bar."""
    tot = buy + sell
    if tot <= 0:
        return "[bright_black]no flow[/]"
    bn = round(buy / tot * width)
    return (
        f"[green]{'█' * bn}[/][red]{'█' * (width - bn)}[/]  "
        f"[green]B {buy:.2f}[/]/[red]S {sell:.2f}[/]"
    )


# ============================================================================
# Dashboard department
# ============================================================================
class DashboardDepartment:
    @staticmethod
    def _configured_refresh_hz() -> float:
        """Bound terminal redraws to a smooth rate that remains CPU-friendly."""
        try:
            requested = float(os.getenv("QPX_DASH_REFRESH_HZ", "8"))
        except (TypeError, ValueError):
            requested = 8.0
        if not math.isfinite(requested):
            requested = 8.0
        return min(12.0, max(2.0, requested))

    def __init__(
        self, data, portfolio: PortfolioDepartment, mode: str = "quant", monitor=None
    ) -> None:
        self.cfg = get_config()
        self.state = get_state()
        self.bus = get_bus()
        self.data = data
        self.portfolio = portfolio
        self.monitor = monitor
        self.registry = get_registry()
        self.mode = (
            mode if mode in ("quant", "full", "compact", "focus", "debug") else "quant"
        )
        self.animations = os.getenv("QPX_DASH_ANIMATIONS", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self.refresh_hz = self._configured_refresh_hz()

        self.latest_prediction: Optional[Prediction] = None
        self.latest_next_outlook: Optional[NextMarketOutlook] = None
        self.latest_settlement: Optional[Settlement] = None

        # event-driven lifecycle + telemetry (display state only)
        self._phase_idx = 0
        # Monotonic stamp of when the core transports last entered warm-up, so
        # STARTING can be escalated once it stops being a plausible cold start.
        self._core_starting_since: float | None = None
        self._executed = False
        self._events: Counter = Counter()
        self._db_writes = 0
        self._last_error = "—"
        self._recovery = "nominal"
        self._lat_samples: deque = deque(maxlen=300)
        self._sched_phase = "idle"
        self._last_pf_refresh = 0.0  # throttle live portfolio recompute
        self._pnl_monitor_last_seen = 0.0
        self._pnl_monitor_pending = 0
        self._pnl_monitor_settled_count = 0
        self._last_stats_refresh = 0.0  # throttle model-health / net-edge DB reads
        self._stats_cache: dict = {}
        self._last_ptb_refresh = 0.0  # throttle PTB-engine analytics DB reads
        self._ptb_cache: dict = {}
        self._display_cache: dict[str, tuple[float, object]] = {}
        self._last_renderable = None
        self._last_render_error_at = 0.0

        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._detached: list = []  # console log handlers parked while Live owns the screen
        self._console = (
            None  # set when the Live loop starts; used for height-aware layout
        )
        self._subscribe()

    def _motion_frame(self) -> int:
        """Shared visual clock; negative means reduced-motion mode."""
        return int(time.monotonic() * self.refresh_hz) if self.animations else -1

    def _cached_display(self, key: str, ttl: float, loader, default):
        """Cache display-only I/O so rendering never hammers SQLite each frame."""
        cache = getattr(self, "_display_cache", None)
        if cache is None:
            cache = self._display_cache = {}
        now = time.monotonic()
        prior = cache.get(key)
        if prior is not None and now - prior[0] < ttl:
            return prior[1]
        try:
            value = loader()
        except Exception:  # noqa: BLE001 - stale data is safer than a torn frame
            return prior[1] if prior is not None else default
        cache[key] = (now, value)
        return value

    def _invalidate_display_cache(self) -> None:
        self._display_cache.clear()

    def _configured_spot_venues(self) -> int:
        return sum(
            value > 0
            for value in self.data.global_flow.weights.get("spot", {}).values()
        )

    @staticmethod
    def _core_feed_count(snap: dict) -> tuple[int, int]:
        """Count core feeds that are actually LIVE.

        The dashboard separately labels the all-disconnected startup state as
        STARTING rather than presenting it as a meaningful zero-health result.
        Trading gates continue to require all three feeds to be LIVE.
        """
        names = ("chainlink", "coinbase", "polymarket")
        return sum(snap["feeds"].get(name) == "LIVE" for name in names), len(names)

    @staticmethod
    def _core_feed_state(snap: dict,
                         starting_secs: float | None = None) -> tuple[str, str]:
        """Worst meaningful condition across the three core transports.

        Precedence is deliberate:

        * STALE outranks CONNECTING. A feed that went stale is immediately
          reconnected, so it sits in CONNECTING moments later — checking
          CONNECTING first reported the *common* degraded path as warm-up.
        * Partial coverage is DEGRADED, not OFFLINE. OFFLINE means every core
          transport is down; 2-of-3 live is a warning, not an outage.
        * STARTING is time-bounded. Warm-up is only credible for so long; a
          permanent reconnect loop past the grace window is an outage that
          happens to be retrying, and must not sit gold forever.

        `starting_secs` is how long the state has continuously been STARTING;
        None disables the escalation (keeps the function pure for tests).
        Trading gates are unaffected — they still require all three LIVE.
        """
        names = ("chainlink", "coinbase", "polymarket")
        statuses = [str(snap["feeds"].get(name, "DISCONNECTED")).upper()
                    for name in names]
        live = sum(status == "LIVE" for status in statuses)

        if live == len(names):
            return "PASS", Q_GREEN_SOFT
        if any(status == "STALE" for status in statuses):
            return "STALE", Q_RED_SOFT
        if live:
            return "DEGRADED", Q_GOLD_SOFT
        if any(status in {"CONNECTING", "WAITING"} for status in statuses):
            if (starting_secs is not None
                    and starting_secs > _CORE_STARTING_GRACE_SECS):
                return "OFFLINE", Q_RED_SOFT
            return "STARTING", Q_GOLD_SOFT
        return "OFFLINE", Q_RED_SOFT

    def _core_starting_elapsed(self, snap: dict) -> float | None:
        """Seconds the core transports have continuously been warming up.

        Latched on the first render that reports STARTING and cleared the
        moment it reports anything else, so a feed that flaps in and out of
        warm-up restarts the clock rather than accumulating toward it.
        """
        state, _bg = self._core_feed_state(snap)
        now = time.monotonic()
        if state != "STARTING":
            self._core_starting_since = None
            return None
        if self._core_starting_since is None:
            self._core_starting_since = now
        return now - self._core_starting_since

    def _total_rejections(self) -> int:
        counter = getattr(self.data, "total_reject_count", None)
        return int(counter()) if callable(counter) else int(self.data.reject_count)


    # -- inbound from scheduler ---------------------------------------------
    def set_prediction(self, pred: Prediction) -> None:
        self.latest_prediction = pred
        # A live prediction means the engine is actively ANALYZING. Advance the
        # rail off DISCOVERY now — the preview/poll loop produces a prediction
        # every tick — instead of waiting for the trade decision's late
        # SIGNAL_GENERATED. Only ever moves forward (won't regress from EXECUTED).
        self._phase_idx = max(self._phase_idx, 1)
        if self._sched_phase == "discovery":
            self._sched_phase = "analysis"

    def set_next_market_outlook(self, outlook: NextMarketOutlook) -> None:
        self.latest_next_outlook = outlook

    def set_settlement(self, s: Settlement) -> None:
        self.latest_settlement = s

    def set_pnl_monitor_status(self, *, pending: int, settled_count: int) -> None:
        """Receive the independent settlement checker's display heartbeat."""
        self._pnl_monitor_last_seen = time.monotonic()
        self._pnl_monitor_pending = max(0, int(pending))
        self._pnl_monitor_settled_count = max(0, int(settled_count))
        self._invalidate_display_cache()

    def _pnl_monitor_markup(self) -> str:
        seen = getattr(self, "_pnl_monitor_last_seen", 0.0)
        pending = getattr(self, "_pnl_monitor_pending", None)
        if pending is None:
            pending = self._pending_settlement_count()
        stale_after = max(
            10.0, float(self.cfg.cycle.settlement_poll_interval) * 3.0
        )
        if seen <= 0.0:
            return f"[{Q_GOLD}]STARTING[/] · PEND {pending}"
        if time.monotonic() - seen > stale_after:
            return f"[{Q_RED}]STALE[/] · PEND {pending}"
        return f"[{Q_GREEN}]ACTIVE[/] · PEND {pending}"

    # -- event subscriptions (consume event_bus) ----------------------------
    def _subscribe(self) -> None:
        b = self.bus
        b.subscribe(EventType.MARKET_DISCOVERED, self._on_discovered)
        b.subscribe(EventType.SIGNAL_GENERATED, self._on_signal)
        b.subscribe(EventType.TRADE_EXECUTED, self._on_executed)
        b.subscribe(EventType.SETTLEMENT_RECEIVED, self._on_settled)
        b.subscribe(EventType.ERROR_DETECTED, self._on_error)
        b.subscribe(EventType.RECOVERY_COMPLETED, self._on_recovery)
        for et in EventType:
            b.subscribe(et, self._count_event)

    async def _count_event(self, evt: Event) -> None:
        self._events[evt.type.value] += 1
        if evt.type in (
            EventType.TRADE_EXECUTED,
            EventType.SETTLEMENT_RECEIVED,
            EventType.SIGNAL_GENERATED,
        ):
            self._db_writes += 1

    async def _on_discovered(self, evt: Event) -> None:
        self._phase_idx = 0
        self._executed = False
        self._sched_phase = "discovery"
        self.latest_next_outlook = None

    async def _on_signal(self, evt: Event) -> None:
        self._phase_idx = max(self._phase_idx, 1)
        self._sched_phase = "analysis"

    async def _on_executed(self, evt: Event) -> None:
        self._phase_idx = 2
        self._executed = True
        self._sched_phase = "executed"

    async def _on_settled(self, evt: Event) -> None:
        # A settlement changes portfolio stats — refresh immediately so the
        # EXECUTION · PORTFOLIO panel updates the instant it lands, not on the
        # next throttle tick.
        try:
            self.portfolio.refresh()
        except Exception:  # noqa: BLE001
            pass
        self._last_pf_refresh = time.monotonic()
        self._invalidate_display_cache()
        # continuous mode: only advance the timeline if the *current* market
        # settled; background settlements of older markets must not yank it.
        cur = self.state.snapshot()["market_id"]
        if evt.payload.get("market_id") == cur:
            self._phase_idx = 4
            self._sched_phase = "settled"

    async def _on_error(self, evt: Event) -> None:
        self._last_error = str(evt.payload)[:60]
        self._recovery = "recovering"

    async def _on_recovery(self, evt: Event) -> None:
        self._recovery = "recovered"

    def _active_phase(self) -> int:
        snap = self.state.snapshot()
        if snap["settlement_status"] == "SETTLED":
            return 4
        if snap["settlement_status"] == "AWAITING":
            return 3
        return self._phase_idx

    # -- derived presentation values ----------------------------------------
    def _health_pct(self, snap: dict) -> int:
        score = 100
        for f in ("chainlink", "binance", "coinbase", "polymarket"):
            if snap["feeds"][f] != "LIVE":
                score -= 15
        if not snap["health_ok"]:
            score -= 25
        if snap["feeds"]["latency_ms"] > 300:
            score -= 10
        return max(0, min(100, score))

    def _last_results(self, n: int = 10) -> list[str]:
        def load() -> list[str]:
            from database import get_db

            rows = get_db().settled_trades(official_only=True)
            results = [
                r["result"] for r in rows if r["result"] in ("WIN", "LOSS", "PUSH")
            ]
            return results[-n:]
        return self._cached_display(f"last-results:{n}", 1.0, load, [])

    def _model_coverage(self) -> dict:
        """Throttled (5s) DB read of real-data coverage + execution stats, shared
        by the MODEL HEALTH and NET EDGE panels. Cheap COUNT/AVG queries."""
        now = time.monotonic()
        if self._stats_cache and now - self._last_stats_refresh < 5.0:
            return self._stats_cache
        self._last_stats_refresh = now
        s = {
            "official": 0,
            "logged": 0,
            "books": 0,
            "book_markets": 0,
            "avg_spread": None,
            "fills": 0,
            "rejects": 0,
        }
        try:
            from database import get_db

            db = get_db()
            q = lambda sql: db.query(sql)[0]["c"]
            s["official"] = q(
                "SELECT COUNT(*) c FROM markets WHERE phase='SETTLED' "
                "AND settle_source='OFFICIAL' AND official_outcome IN ('UP','DOWN')"
            )
            s["logged"] = q(
                "SELECT COUNT(*) c FROM markets WHERE phase='SETTLED' "
                "AND settle_source='OFFICIAL' AND p_raw IS NOT NULL"
            )
            s["books"] = q("SELECT COUNT(*) c FROM book_snapshots")
            s["book_markets"] = db.query(
                "SELECT COUNT(DISTINCT market_id) c FROM book_snapshots"
            )[0]["c"]
            s["avg_spread"] = db.query("SELECT AVG(spread) a FROM book_snapshots")[0][
                "a"
            ]
            s["fills"] = q(
                "SELECT COUNT(*) c FROM trades WHERE status IN ('OPEN','SETTLED')"
            )
            s["rejects"] = q("SELECT COUNT(*) c FROM trades WHERE status='REJECTED'")
        except Exception:  # noqa: BLE001 — display must never crash on a DB hiccup
            pass
        self._stats_cache = s
        return s

    def _ptb_analytics(self) -> dict:
        """Throttled (5s) PTB-engine stats: cross-market PTB trend + stability,
        and historical PTB-relative accuracy — how often the BTC-vs-PTB position
        at decision time (sign of distance) matched the realized resolution."""
        now = time.monotonic()
        if self._ptb_cache and now - self._last_ptb_refresh < 5.0:
            return self._ptb_cache
        self._last_ptb_refresh = now
        out = {"trend": None, "stability": None, "accuracy": None, "n_acc": 0}
        try:
            from database import get_db

            db = get_db()
            ptbs = [
                r["price_to_beat"]
                for r in db.query(
                    "SELECT price_to_beat FROM markets WHERE price_to_beat IS NOT NULL "
                    "ORDER BY rowid DESC LIMIT 20"
                )
                if r["price_to_beat"]
            ]
            ptbs.reverse()  # chronological
            if len(ptbs) >= 3 and ptbs[0]:
                out["trend"] = (ptbs[-1] - ptbs[0]) / ptbs[0]  # fractional drift
                chg = [
                    abs(ptbs[i] / ptbs[i - 1] - 1)
                    for i in range(1, len(ptbs))
                    if ptbs[i - 1]
                ]
                out["stability"] = (sum(chg) / len(chg)) if chg else None
            rows = db.query(
                "SELECT p.distance AS d, m.official_outcome AS o "
                "FROM predictions p JOIN markets m ON m.market_id = p.market_id "
                "WHERE m.phase='SETTLED' AND m.settle_source='OFFICIAL' "
                "AND m.official_outcome IN ('UP','DOWN') "
                "ORDER BY m.settled_et DESC LIMIT 50"
            )
            hits = tot = 0
            for r in rows:
                if r["d"] is None:
                    continue
                tot += 1
                if ("UP" if r["d"] >= 0 else "DOWN") == r["o"]:
                    hits += 1
            if tot:
                out["accuracy"] = hits / tot
                out["n_acc"] = tot
        except Exception:  # noqa: BLE001 — display must never crash on a DB hiccup
            pass
        self._ptb_cache = out
        return out

    def _ptb_engine_lines(self, cur, ptb) -> list[str]:
        """Display block for the PTB engine: distance, cross-market trend,
        stability, and historical PTB-relative accuracy."""
        pa = self._ptb_analytics()
        dist = (cur - ptb) if (cur and ptb) else None
        tr, st, acc = pa["trend"], pa["stability"], pa["accuracy"]
        dist_txt = (
            "[bright_black]—[/]"
            if dist is None
            else f"[{'green' if dist >= 0 else 'red'}]{dist:+,.2f}[/]"
        )
        trend_txt = (
            "[bright_black]—[/]"
            if tr is None
            else f"[green]▲ rising[/] {tr:+.3%}"
            if tr > 2e-4
            else f"[red]▼ falling[/] {tr:+.3%}"
            if tr < -2e-4
            else f"[cyan]→ flat[/] {tr:+.3%}"
        )
        stab_txt = (
            "[bright_black]—[/]"
            if st is None
            else f"[green]stable[/] {st:.3%}"
            if st < 1e-3
            else f"[yellow]choppy[/] {st:.3%}"
            if st < 3e-3
            else f"[red]volatile[/] {st:.3%}"
        )
        acc_txt = (
            "[bright_black]—[/]"
            if acc is None
            else f"[{'green' if acc >= 0.5 else 'red'}]{acc:.0%}[/] (n{pa['n_acc']})"
        )
        return [
            f"Distance      {dist_txt}",
            f"PTB Trend     {trend_txt}",
            f"PTB Stability {stab_txt}",
            f"PTB Accuracy  {acc_txt}",
        ]

    def _equity_curve(self, n: int = 40) -> list[float]:
        """Cumulative bankroll over the last n actual official settlements."""
        def load() -> list[float]:
            from database import get_db

            rows = get_db().settled_trades(official_only=True)
            pnls = _finite_values(
                r["pnl"] for r in rows if r["result"] in ("WIN", "LOSS", "PUSH")
            )[-n:]
            eq, cum = [], self.cfg.risk.starting_bankroll
            for x in pnls:
                cum += x
                eq.append(cum)
            return eq
        return self._cached_display(f"equity:{n}", 1.0, load, [])

    def _risk_pressure(self) -> str:
        ps = self.portfolio.snapshot()
        start = self.cfg.risk.starting_bankroll
        if ps.max_drawdown >= 0.20 or ps.daily_pnl <= -0.10 * start:
            return "[red]HIGH[/]"
        if ps.max_drawdown >= 0.08:
            return "[yellow]ELEVATED[/]"
        return "[green]LOW[/]"

    def _db_health(self) -> bool:
        def probe() -> bool:
            from database import get_db

            get_db().query("SELECT 1")
            return True
        return bool(self._cached_display("db-health", 1.0, probe, False))

    def _pending_settlement_count(self) -> int:
        def load() -> int:
            from database import get_db

            return int(get_db().pending_settlement_count())
        return int(self._cached_display("pending-settlements", 1.0, load, 0))

    # ===== lifecycle ========================================================
    def _detach_console_logs(self) -> None:
        """Park console (stdout/stderr) log handlers while Rich Live owns the
        screen. Background departments log to qpx.system / qpx.error at INFO,
        and those writes land directly on the live frame and shred it. File
        handlers keep logging — only the console ones are pulled."""
        import logging

        self._detached = []
        for lg in (logging.getLogger("qpx.system"), logging.getLogger("qpx.error")):
            for h in list(lg.handlers):
                # FileHandler subclasses StreamHandler, so exclude it explicitly
                if isinstance(h, logging.StreamHandler) and not isinstance(
                    h, logging.FileHandler
                ):
                    lg.removeHandler(h)
                    self._detached.append((lg, h))

    def _reattach_console_logs(self) -> None:
        for lg, h in self._detached:
            lg.addHandler(h)
        self._detached = []

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="qpx-dashboard")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        # Plain fallback when Rich isn't installed OR we're not attached to a
        # real terminal (IDE run window, piped output, legacy cmd.exe). In those
        # cases alt-screen + box-drawing chars render as garbage, so print a
        # simple refreshing view instead.
        console = Console() if _HAS_RICH else None
        self._console = console
        if console is None or not console.is_terminal:
            while self._running:
                print(self._plain(), flush=True)
                await asyncio.sleep(1.0)  # 1s redraw to match the 1s Chainlink feed
            return

        # Rich Live takes over the screen — silence console logging for the
        # duration so concurrent log writes don't tear the frame apart.
        self._detach_console_logs()
        alt = self.mode in ("quant", "full", "debug")
        try:
            with Live(
                self._safe_render(),
                console=console,
                refresh_per_second=self.refresh_hz,
                auto_refresh=False,
                screen=alt,
                transient=False,
            ) as live:
                interval = 1.0 / self.refresh_hz
                next_frame = time.monotonic() + interval
                while self._running:
                    delay = next_frame - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    if not self._running:
                        break
                    live.update(self._safe_render(), refresh=True)
                    next_frame += interval
                    now = time.monotonic()
                    if next_frame <= now:
                        next_frame = now + interval
        finally:
            self._reattach_console_logs()

    def _safe_render(self):
        """Keep the last good frame if a display-only builder fails."""
        try:
            frame = self.render()
            self._last_renderable = frame
            return frame
        except Exception as exc:  # noqa: BLE001 - display failure must not stop the bot
            now = time.monotonic()
            if now - self._last_render_error_at >= 5.0:
                self._last_render_error_at = now
                log.error("[dashboard] render recovered after error: %r", exc)
            self._last_error = f"dashboard render: {exc!r}"[:60]
            if self._last_renderable is not None:
                return self._last_renderable
            if _HAS_RICH:
                return Panel(
                    "Dashboard warming; next refresh will retry.",
                    title="QPX DISPLAY",
                    border_style="yellow",
                )
            return self._plain()

    # ===== render dispatch ==================================================
    def render(self):
        if not _HAS_RICH:
            return self._plain()
        # Recompute portfolio stats live (throttled) so trades/PnL/ROI reflect
        # settlements the background checker writes — without restarting. Cheap
        # local DB reads; ~1s cadence keeps the panel live without churn.
        now = time.monotonic()
        if now - self._last_pf_refresh >= 1.0:
            try:
                self.portfolio.refresh()
            except Exception:  # noqa: BLE001 — display must never crash on a DB hiccup
                pass
            self._last_pf_refresh = now
        self._lat_samples.append(self.state.snapshot()["feeds"]["latency_ms"])
        return {
            "quant": self._render_quant,
            "full": self._render_full,
            "compact": self._render_compact,
            "focus": self._render_focus,
            "debug": self._render_debug,
        }.get(self.mode, self._render_quant)()

    # -- shared block builder -----------------------------------------------
    @staticmethod
    def _block(title: str, color: str, lines: list[str]):
        # Futuristic HUD panel: neon double-line frame, bracketed glyph title.
        body = Text.from_markup("\n".join(lines))
        return Panel(
            body,
            title=f"[{color}]▌▌[/][bold {color}] {title} [/][{color}]▏[/]",
            title_align="left",
            subtitle="[bright_black]▰▱▰[/]",
            subtitle_align="right",
            border_style=color,
            box=box.DOUBLE,
            padding=(0, 1),
        )

    def _header(self, snap: dict):
        width = self._console.size.width if self._console else 118
        clock = now_et().strftime("%H:%M:%S ET")
        mode = snap["mode"]
        mode_col = {"LIVE_TRADING": "red", "PAPER_TRADING": "yellow"}.get(mode, "green")
        hp = self._health_pct(snap)
        hcol = "green" if hp >= 80 else "yellow" if hp >= 50 else "red"
        core = pulse_dot(hcol)  # reactor core, colored by system health
        mid = snap["market_id"]
        mid = (mid[:17] + "…") if len(mid) > 18 else mid
        cyc = f"cyc {snap['cycle']} · {mid}"
        sep = "[bright_black]┃[/]"
        bar = (
            f"{core} [bold black on cyan] ▰ QUANTUM PRIME X ▰ HEDGE ▰ [/] "
            f"{sep} MODE [bold {mode_col}]{mode}[/] "
            f"{sep} ◷ [bold cyan]{clock}[/] "
            f"{sep} [bright_black]{cyc}[/] "
            f"{sep} SYS {hbar(hp / 100, 8, hcol)} [bold {hcol}]{hp}%[/]"
        )
        return Group(
            Text.from_markup(neon_rule(width, "◢◣ COMMAND DECK ◣◢", "cyan")),
            Align.center(Text.from_markup(bar)),
            Text.from_markup(neon_rule(width, color="cyan")),
        )

    def _market_lines(self, snap: dict, levels: int = 4) -> list[str]:
        cur = self.data.current_price()
        ptb = snap["price_to_beat"]
        p = self.latest_prediction
        series = [v for _, v in self.data.price_series()][-60:]
        book = self.data.book
        buy, sell = self.data.trade_flow(30.0)
        xspr = self.data.exchange_spread()
        tv = self.data.tick_velocity(1.0)
        pm_up, pm_down = self.data.pm_up_price, self.data.pm_down_price
        lines = [
            f"Current BTC   [bold cyan]{cur:,.2f}[/]"
            if cur
            else "Current BTC   [bright_black]—[/]",
            f"{spark(series, 60)}",
            "",
            f"Price To Beat [cyan]{ptb:,.2f}[/]"
            if ptb
            else "Price To Beat [bright_black]—[/]",
            ptb_indicator(cur, ptb),
            *self._ptb_engine_lines(cur, ptb),
            "",
            countdown_bar(snap["seconds_remaining"], self.cfg.cycle.market_seconds),
            f"Exp. Resolution [cyan]{p.expected_resolution:,.2f}[/]"
            if p
            else "Exp. Resolution [bright_black]—[/]",
            *self._next_market_outlook_lines(),
            "[bold]ORDER BOOK[/]",
            *book_ladder(book, levels),
            f"Imbalance {signed_bar(book.imbalance())} {book.imbalance():+.2f}",
            "[bold]TAPE[/] (30s)",
            flow_split(buy, sell),
            f"Ticks/s [cyan]{tv:>4.1f}[/]   Xspread [cyan]{xspr:,.2f}[/]"
            if xspr is not None
            else f"Ticks/s [cyan]{tv:>4.1f}[/]",
            "[bold]POLYMARKET[/]",
            (
                f"UP [green]{pm_up:.3f}[/]   DOWN [red]{pm_down:.3f}[/]"
                if pm_up is not None and pm_down is not None
                else "[bright_black]no quote[/]"
            ),
        ]
        return lines

    def _next_market_outlook_lines(self) -> list[str]:
        outlook = self.latest_next_outlook
        if outlook is None:
            return []
        side_color = "green" if outlook.next_prediction == "UP" else "red"
        status = "TRUSTED" if outlook.trusted else "PRELIMINARY"
        status_color = "green" if outlook.trusted else "yellow"
        standby = (
            outlook.standby_market_id[:12] + "…"
            if outlook.standby_market_id else "identity pending")
        return [
            "",
            f"[bold]NEXT MARKET OUTLOOK[/] [{status_color}]{status}[/]",
            f"Current close est [cyan]{outlook.estimated_current_close:,.2f}[/] "
            f"at {outlook.current_market_ends_et.strftime('%H:%M:%S ET')}",
            f"Next PTB est [cyan]{outlook.estimated_next_ptb:,.2f}[/] · "
            f"[bold {side_color}]{outlook.next_prediction}[/] "
            f"{max(outlook.next_p_up, outlook.next_p_down):.1%}",
            f"Next close est [cyan]{outlook.estimated_next_close:,.2f}[/] · "
            f"ends {outlook.next_market_ends_et.strftime('%H:%M:%S ET')}",
            f"Standby {standby}",
        ]

    def _quant_lines(self) -> list[str]:
        p = self.latest_prediction
        if not p:
            return ["[bright_black]awaiting first signal…[/]"]
        pred_col = "green" if p.prediction == "UP" else "red"
        bet_col = "green" if p.trade_side == "UP" else "red"
        g_text, g_bar = conf_gauge(p.confidence)
        # Honest LIVE stage (platt/fitted/raw + bridge version), not the static
        # registry label — falls back to the registry tag if unset.
        cal = p.model_stage or self.registry.active.calibration_version
        f = p.features
        rsi_col = "red" if f.rsi >= 70 else "green" if f.rsi <= 30 else "cyan"
        edge = p.expected_value  # predicted-side edge vs the crowd
        ecol = "green" if edge >= 0 else "red"
        eecol = "green" if p.expected_value >= 0 else "red"
        return [
            # YES/NO readout (operator framing): YES = P(UP), NO = P(DOWN).
            f"YES (UP) [bold green]{p.p_up:5.1%}[/]   NO (DOWN) [bold red]{p.p_down:5.1%}[/]",
            f"BET [bold {bet_col}]{p.trade_side}[/]   CONF [bold]{p.confidence:.0%}[/]   "
            f"EDGE [{eecol}]{p.expected_value:+.1%}[/]",
            "",
            f"PREDICTION  [bold {pred_col}]{p.prediction}[/]",
            f"UP   {p.p_up:5.1%}  {hbar(p.p_up, 12, 'green')}",
            f"DOWN {p.p_down:5.1%}  {hbar(p.p_down, 12, 'red')}",
            "",
            g_text,
            g_bar,
            ev_meter(p.expected_value),
            f"  EV up [green]{p.ev_up:+.3f}[/]  EV dn [red]{p.ev_down:+.3f}[/]",
            "",
            "[bold]SIGNALS[/]",
            f"Momentum   {signed_bar(f.momentum)} {f.momentum:+.2f}",
            f"Order Flow {signed_bar(f.ob_imbalance)} {f.ob_imbalance:+.2f}",
            f"Trade Flow {signed_bar(f.trade_flow)} {f.trade_flow:+.2f}",
            f"PM Flow    {signed_bar(f.pm_flow)} {f.pm_flow:+.2f}",
            f"Cross-Exch {signed_bar(f.cross_exchange)} {f.cross_exchange:+.2f}",
            f"RSI        [{rsi_col}]{f.rsi:5.1f}[/] {signed_bar(f.rsi_score)}",
            f"MACD       {signed_bar(f.macd_score)} {f.macd_score:+.2f} sl {f.macd_slope:+.2f}",
            f"EMA Align  {signed_bar(f.ema_alignment)} {f.ema_alignment:+.2f}",
            f"VWAP Dist  {signed_bar(f.vwap_score)} {f.vwap_distance:+.3%}",
            f"Volatility {hbar(min(f.volatility / 0.0025, 1), 8, 'yellow')} {f.volatility:.5f}",
            f"ATR        [yellow]{f.atr:>7.1f}[/] ({f.atr_pct:.3%})",
            f"Liquidity  {hbar(f.liquidity_score, 8, 'cyan')} {f.liquidity_score:.2f}",
            "",
            "[bold]ORDER FLOW[/]",
            f"Pressure   [green]{f.buyer_pressure:>4.0%}↑[/] / [red]{f.seller_pressure:>4.0%}↓[/]",
            f"Delta Vol  {signed_bar(f.trade_flow)} {f.delta_volume:+.3f} BTC",
            f"Volume     [cyan]{f.volume_recent:.3f}[/] BTC",
            f"Whales     {signed_bar(f.whale_flow)} {f.whale_flow:+.2f} (n{f.whale_count})",
            "",
            "[bold]TIME ANALYSIS[/]",
            f"60s {signed_bar(f.trend_60)} {f.trend_60:+.2f}    30s {signed_bar(f.trend_30)} {f.trend_30:+.2f}",
            f"10s {signed_bar(f.trend_10)} {f.trend_10:+.2f}  acc {f.accel_10:+.2f}",
            f" 5s {signed_bar(f.mom_5)} {f.mom_5:+.2f}",
            "",
            f"Ensemble   {signed_bar(p.ensemble_score)} {p.ensemble_score:+.2f}",
            "",
            "[bold]P(UP) CHAIN[/]",
            f"Bridge [magenta]{p.bridge_p:.0%}[/] → Mkt [cyan]{p.market_p_up:.0%}[/] → "
            f"Prior [white]{p.prior_p:.0%}[/] → [bold]{p.p_up:.0%}[/]",
            f"Edge vs mkt [{ecol}]{edge:+.2f}[/]   Coh [cyan]{p.coherence:.2f}[/]",
            f"Regime     {regime_markup(f.regime)}   [magenta]{cal}[/]",
        ]

    def _exec_lines(self, snap: dict) -> list[str]:
        pos = snap["position"]
        ps = self.portfolio.snapshot()
        s = self.latest_settlement
        lines = []
        if pos:
            dcol = "green" if pos["side"] == "UP" else "red"
            awaiting = snap["settlement_status"] == "AWAITING"
            # Prominent chip so an executing/in-flight trade is impossible to miss.
            chip = (
                "[reverse yellow] ◉ AWAITING SETTLEMENT [/]"
                if awaiting
                else f"[reverse {dcol}] ▶ TRADE IN PLAY [/]"
            )
            lines += [
                chip,
                f"Position   [bold {dcol}]{pos['side']}[/]",
            ]
            # A side mismatch should be treated as an alert, not as a strategy.
            p = self.latest_prediction
            if p and p.prediction != pos["side"]:
                pcol = "green" if p.prediction == "UP" else "red"
                lines.append(
                    f"[bold red]SIDE MISMATCH[/] pred [{pcol}]{p.prediction}[/]"
                    f" -> pos [{dcol}]{pos['side']}[/]"
                )
            lines += [
                f"Entry      [cyan]{pos['entry']:.3f}[/]",
                f"Size       [cyan]${pos['size_usd']:.2f}[/]",
                f"Status     [yellow]{snap['settlement_status']}[/]",
            ]
        else:
            lines += [
                "Position   [bright_black]▷ FLAT[/]",
                f"Status     [bright_black]{snap['settlement_status']}[/]",
            ]
        lines.append("")
        if s:
            rcol = "green" if s.result == "WIN" else "red"
            ocol = "green" if s.official_outcome == "UP" else "red"
            lines += [
                f"Settlement [bold]{s.result if s.result != 'N/A' else '—'}[/]"
                if s.result == "N/A"
                else f"Settlement [bold {rcol}]{s.result}[/]",
                f"Official   [{ocol}]{s.official_outcome}[/]   PnL [{rcol}]{s.pnl:+.2f}[/]",
            ]
        else:
            lines.append("Settlement [bright_black]none yet[/]")
        pending = self._pending_settlement_count()
        eq = self._equity_curve(40)
        d_col = "green" if ps.daily_pnl >= 0 else "red"
        w_col = "green" if ps.weekly_pnl >= 0 else "red"
        t_col = "green" if ps.total_pnl >= 0 else "red"
        # Only strategy-qualified entries are a model-performance sample. Forced
        # DRY_RUN fallbacks retain PnL but are excluded from headline accuracy.
        ot, ow = ps.normal_trades, ps.normal_wins
        ol = ot - ow
        opnl_col = "green" if ps.official_pnl >= 0 else "red"
        oroi_col = "green" if ps.official_roi >= 0 else "red"
        if not ot:
            resolved = "[bright_black]no qualified settlements yet[/]"
        elif ot < 30:
            resolved = (
                f"[bright_black]strategy-qualified · {ot}/30 — too few to judge edge[/]"
            )
        else:
            resolved = "[bright_black]strategy-qualified[/]"
        lines += [
            "",
            f"[bold]MODEL[/] [green]W {ow}[/]/[red]L {ol}[/]  Win [bold]{ps.normal_win_rate:.0%}[/]"
            f" ({ot})  [yellow]Pend {pending}[/]",
            "  " + resolved,
            f"[bright_black]forced dry-run excluded: {ps.forced_wins}/{ps.forced_trades}"
            f" · PnL ${ps.forced_pnl:+.2f}[/]",
            f"PnL monitor {self._pnl_monitor_markup()} · OFFICIAL "
            f"[{opnl_col}]${ps.official_pnl:+.2f}[/]  ROI [{oroi_col}]{ps.official_roi:+.1%}[/]"
            f"  DD [yellow]{ps.max_drawdown:.1%}[/]",
            f"Bankroll [cyan]${ps.bankroll:,.2f}[/]   Risk {self._risk_pressure()}",
            "",
            "[bold]EQUITY[/]",
            spark(eq, 28) if eq else "[bright_black]— no settled trades —[/]",
            "",
            f"PnL  D [{d_col}]{ps.daily_pnl:+.2f}[/]  "
            f"W [{w_col}]{ps.weekly_pnl:+.2f}[/]  "
            f"Tot [{t_col}]{ps.total_pnl:+.2f}[/]",
            f"Avg conf [cyan]{ps.normal_avg_confidence:.0%}[/]   "
            f"Avg edge [cyan]{ps.normal_avg_edge:+.3f}[/]",
            f"[bright_black]quarantined TEST/SIM: {ps.sim_trades} tr · {ps.sim_win_rate:.0%} win · PnL ${ps.sim_pnl:+.2f}[/]",
            "",
            "LAST EXEC  " + trade_strip(self._last_results(10)),
        ]
        return lines

    def _feeds_lines(self, snap: dict) -> list[str]:
        """Data-plumbing half of the old INFRASTRUCTURE panel — sits under MARKET
        since it's about the price/quote feeds that drive everything above it."""
        f = snap["feeds"]
        ms = f["latency_ms"]
        lat = list(self._lat_samples)
        return [
            feed_line("Chainlink", f["chainlink"], ms, compact=True),
            feed_line("Binance", f["binance"], ms, compact=True),
            feed_line("Coinbase", f["coinbase"], ms, compact=True),
            feed_line("Polymarket", f["polymarket"], ms, compact=True),
            self._global_flow_line(),
            "",
            f"Lat {spark(lat, 12)} "
            f"[cyan]{pctile(lat, 50):.0f}[/]/[cyan]{pctile(lat, 90):.0f}[/]/"
            f"[yellow]{pctile(lat, 99):.0f}[/]ms",
            f"Ticks [cyan]{len(self.data.price_series())}[/]  "
            f"Gaps [yellow]{self.data.gap_count}[/]  Rej [yellow]{self._total_rejections()}[/]",
        ]

    def _global_flow_line(self) -> str:
        flow = self.data.global_flow_snapshot(5.0, "spot")
        configured = sum(
            1
            for value in self.data.global_flow.weights.get("spot", {}).values()
            if value > 0
        )
        if not flow.active_venues:
            return f"Global flow [yellow]WARMING[/]  0/{configured} venues"
        minimum = self.data.global_flow.min_coverage
        total = flow.buy_btc + flow.sell_btc
        observed_buy = flow.buy_btc / total if total > 0 else 0.5
        color = "green" if flow.trusted else "yellow"
        state = "TRUSTED" if flow.trusted else "UNTRUSTED"
        return (
            f"Global flow [{color}]{state}[/]  {len(flow.active_venues)}/{configured} "
            f"· cov {flow.coverage:.0%}/{minimum:.0%} · OBS BUY {observed_buy:.0%} / "
            f"SELL {1.0 - observed_buy:.0%}"
        )

    def _system_lines(self, snap: dict) -> list[str]:
        """System-health half of the old INFRASTRUCTURE panel — sits under NET
        EDGE: API/DB status, reconnects, event throughput, recovery, last error."""
        f = snap["feeds"]
        api = (
            "[green]OK[/]"
            if (
                self.monitor.api_healthy
                if self.monitor
                else (
                    f["chainlink"] == "LIVE"
                    or f["binance"] == "LIVE"
                    or f["coinbase"] == "LIVE"
                )
            )
            else "[red]DOWN[/]"
        )
        dbh = "[green]OK[/]" if self._db_health() else "[red]DOWN[/]"
        err = self._last_error if self._last_error != "—" else "[bright_black]none[/]"
        rec_col = {"recovered": "green", "recovering": "yellow"}.get(
            self._recovery, "bright_black"
        )
        events = sum(self._events.values())
        return [
            f"API {api}   DB {dbh}",
            f"Recon [yellow]{f['reconnects']}[/]   Ev [cyan]{events}[/]",
            f"Recovery [{rec_col}]{self._recovery}[/]",
            f"Last error  [red]{err}[/]",
        ]

    def _modelhealth_lines(self, snap: dict) -> list[str]:
        """Is the model trustworthy yet? Calibration + fitted-model state (read
        straight from the live prediction), what's actually firing, and how much
        REAL data has accumulated toward the model turning on."""
        p = self.latest_prediction
        cov = self._model_coverage()
        if p:
            f = p.features
            calib = p.reasoning.get("Calibration", "—")
            sigm = p.reasoning.get("Signal Model", "—")
            vol = f"{f.volatility:.5f}/s"
            sv = {
                "ob": f.ob_imbalance,
                "tflow": f.trade_flow,
                "mom": f.momentum,
                "vol": f.vol_score * (1 if f.distance >= 0 else -1),
                "rsi": f.rsi_score,
                "macd": f.macd_score,
                "pm": f.pm_flow,
                "xex": f.cross_exchange,
            }
            top = sorted(sv.items(), key=lambda kv: -abs(kv[1]))[:2]
            top_s = "  ".join(f"{k} [cyan]{v:+.2f}[/]" for k, v in top)
        else:
            calib = sigm = vol = top_s = "[bright_black]—[/]"
        return [
            f"Calibration [yellow]{calib}[/]",
            f"Signal mdl  [yellow]{sigm}[/]",
            f"Live vol    [cyan]{vol}[/]",
            f"Firing      {top_s}",
            "",
            f"Data  off [cyan]{cov['official']}[/]·log [cyan]{cov['logged']}[/]·bk [cyan]{cov['books']}[/]",
        ]

    def _netedge_lines(self, snap: dict) -> list[str]:
        """The only metric that matters: realized NET edge after costs. Computed
        by the walk-forward batch job (too heavy to run live); here we show data
        coverage toward a verdict plus the live execution stats that feed it."""
        cov = self._model_coverage()
        need = 100
        have = cov["logged"]
        frac = min(1.0, have / need) if need else 0.0
        fills, rej = cov["fills"], cov["rejects"]
        denom = fills + rej
        fillrate = (fills / denom) if denom else 0.0
        spread = cov["avg_spread"]
        spread_s = f"{spread:.3f}" if spread is not None else "—"
        status = (
            f"[green]ready[/] ({have})"
            if have >= need
            else f"[yellow]INSUFFICIENT[/] ({have}/{need})"
        )
        return [
            f"Status   {status}",
            f"Coverage {hbar(frac, 12, 'cyan')} {have}/{need}",
            "",
            f"Fills [green]{fills}[/]  Reject [red]{rej}[/]  rate [cyan]{fillrate:.0%}[/]",
            f"Avg PM spread [cyan]{spread_s}[/]",
            f"Book snaps [cyan]{cov['books']}[/] / {cov['book_markets']} mkts",
            "",
            "[bold]NET edge after costs[/]",
            "[bright_black]$ python walkforward.py[/]",
        ]

    # -- QUANT LEDGER -------------------------------------------------------
    @staticmethod
    def _q_chip(label: str, value: str, background: str = Q_BG_ALT) -> str:
        return (
            f"[bold {Q_CHIP_INK} on {background}] {rich_escape(label)} "
            f"{rich_escape(value)} [/]"
        )

    @staticmethod
    def _q_panel(title: str, content, accent: str = Q_BORDER, subtitle: str = ""):
        if isinstance(content, list):
            content = Text.from_markup("\n".join(content), style=f"{Q_INK} on {Q_BG}")
        return Panel(
            content,
            title=f"[bold {Q_INK} on {Q_BG}] {rich_escape(title)} [/]",
            title_align="left",
            subtitle=(
                f"[{Q_MUTED} on {Q_BG}]{rich_escape(subtitle)}[/]" if subtitle else None
            ),
            subtitle_align="right",
            border_style=accent,
            style=f"{Q_INK} on {Q_BG}",
            box=box.SQUARE,
            padding=(0, 1),
        )

    def _quant_header(self, snap: dict):
        console_width = self._console.size.width if self._console else 144
        flow = self.data.global_flow_snapshot(5.0, "spot")
        configured_flow = self._configured_spot_venues()
        ps = self.portfolio.snapshot()
        p = self.latest_prediction
        current = self.data.current_price()
        ptb = snap["price_to_beat"]
        distance = (current - ptb) if current is not None and ptb is not None else None
        mode = snap["mode"]
        mode_short = {
            "LIVE_TRADING": "LIVE",
            "PAPER_TRADING": "PAPER",
            "DRY_RUN": "DRY",
        }.get(mode, mode[:5])
        mode_bg = (
            Q_RED
            if mode == "LIVE_TRADING"
            else Q_GOLD
            if mode == "PAPER_TRADING"
            else Q_GREEN
        )
        flow_bg = Q_GREEN_SOFT if flow.trusted else Q_GOLD_SOFT
        flow_state = "TRUSTED" if flow.trusted else "WARMING"
        prediction = p.prediction if p else "WAIT"
        p_up = f"{p.p_up:.1%}" if p else "—"
        edge = f"{p.expected_value:+.1%}" if p else "—"
        narrow = console_width < 150
        tagline = (
            "MARKET-RELATIVE · GLOBAL FLOW · QA"
            if narrow
            else "MARKET-RELATIVE · GLOBAL FLOW · SELF-CHECK"
        )
        frame = self._motion_frame()
        core_frames = ("◇", "◈", "◆", "◈")
        core = core_frames[frame % len(core_frames)] if frame >= 0 else "◆"

        grid = Table.grid(expand=True, padding=(0, 1))
        grid.style = f"{Q_INK} on {Q_BG}"
        grid.add_column(ratio=4, justify="left")
        grid.add_column(ratio=5, justify="center")
        grid.add_column(ratio=3, justify="right")
        grid.add_row(
            Text.from_markup(
                f"[bold {Q_VIOLET}]{core}[/] [bold {Q_INK}]QUANTUM × PRIME[/]"
            ),
            Text.from_markup(f"[bold {Q_MUTED}]{tagline}[/]"),
            Text.from_markup(
                f"[bold {Q_INK}]{now_et().strftime('%H:%M:%S')}[/]  "
                f"[{Q_MUTED}]ET · {snap['feeds']['latency_ms']:.0f}ms[/]"
            ),
        )
        grid.add_row(
            Text.from_markup(
                (
                    f"{self._q_chip(mode_short, 'ON', mode_bg)} "
                    f"{self._q_chip('FLOW', f'{len(flow.active_venues)}/{configured_flow}', flow_bg)} "
                    f"[{Q_MUTED}]{flow.coverage:.0%}[/]"
                    if narrow
                    else f"{self._q_chip(mode_short, 'ACTIVE', mode_bg)} "
                    f"{self._q_chip('FLOW', flow_state, flow_bg)} "
                    f"[{Q_MUTED}]{len(flow.active_venues)}/{configured_flow} · {flow.coverage:.0%}[/]"
                )
            ),
            Text.from_markup(
                (
                    f"[{Q_MUTED}]PnL[/] "
                    f"[bold {Q_GREEN if ps.official_pnl >= 0 else Q_RED}]${ps.official_pnl:+,.2f}[/]"
                    f" · T{ps.normal_trades} · W{ps.normal_win_rate:.0%}"
                    if narrow
                    else f"[{Q_MUTED}]OFFICIAL[/]  PnL "
                    f"[bold {Q_GREEN if ps.official_pnl >= 0 else Q_RED}]${ps.official_pnl:+,.2f}[/]"
                    f" · MODEL {ps.normal_trades} trades · {ps.normal_win_rate:.1%} win"
                )
            ),
            Text.from_markup(
                f"[{Q_MUTED}]MODEL[/] [bold {Q_TEAL}]{rich_escape(self.cfg.learning.model_mode)}[/]"
            ),
        )
        sr = snap["seconds_remaining"]
        expires = snap.get("expires_et")
        if expires and sr is not None and sr >= 0:
            mm, ss = divmod(int(sr), 60)
            left_col = Q_RED if sr < 60 else Q_GOLD if sr < 120 else Q_TEAL
            expiry_text = (f"[bold {left_col}]{mm:02d}:{ss:02d}[/] "
                           f"[{Q_MUTED}]→ EXP {expires}[/] · ")
        elif expires:
            expiry_text = f"[{Q_MUTED}]EXP {expires}[/] · "
        else:
            expiry_text = ""
        if current is not None and ptb is not None:
            market_text = (
                f"BTC [bold {Q_INK}]${current:,.0f}[/] · Δ "
                f"[{Q_GREEN if distance >= 0 else Q_RED}]{distance:+,.0f}[/]"
                if narrow
                else f"BTC [bold {Q_INK}]${current:,.2f}[/] · PTB ${ptb:,.2f} · "
                f"DIST [{Q_GREEN if distance >= 0 else Q_RED}]{distance:+,.2f}[/]"
            )
        else:
            market_text = "BTC / PTB warming"
        grid.add_row(
            Text.from_markup(market_text),
            Text.from_markup(
                (
                    f"SIG [bold {Q_GREEN if prediction == 'UP' else Q_RED if prediction == 'DOWN' else Q_MUTED}]"
                    f"{prediction}[/] · P {p_up} · E {edge}"
                    if narrow
                    else f"SIGNAL [bold {Q_GREEN if prediction == 'UP' else Q_RED if prediction == 'DOWN' else Q_MUTED}]"
                    f"{prediction}[/] · YES {p_up} · EDGE {edge}"
                )
            ),
            Text.from_markup(
                (
                    f"{expiry_text}[{Q_MUTED}]C{snap['cycle']} · {rich_escape(str(snap['market_id'])[:12])}[/]"
                    if narrow
                    else f"{expiry_text}[{Q_MUTED}]CYCLE {snap['cycle']} · {rich_escape(str(snap['market_id'])[:16])}[/]"
                )
            ),
        )
        return Panel(
            grid,
            box=box.SQUARE,
            padding=(0, 1),
            border_style=Q_BORDER,
            style=f"{Q_INK} on {Q_BG}",
        )

    def _quant_account_lines(self) -> list[str]:
        ps = self.portfolio.snapshot()
        pnl_color = Q_GREEN if ps.total_pnl >= 0 else Q_RED
        risk_index = min(10.0, max(0.0, ps.max_drawdown / 0.20 * 10.0))
        risk_color = Q_GREEN if risk_index < 4 else Q_GOLD if risk_index < 7 else Q_RED
        risk_state = "SAFE" if risk_index < 4 else "WATCH" if risk_index < 7 else "HIGH"
        return [
            f"[{Q_MUTED}]SESSION CAPITAL[/]",
            f"[bold {Q_GREEN}]${ps.bankroll:,.2f}[/]",
            f"PnL [bold {pnl_color}]${ps.total_pnl:+,.2f}[/]  ROI [{pnl_color}]{ps.roi:+.1%}[/]",
            f"MODEL TRADES [bold]{ps.normal_trades:,}[/]   "
            f"WIN [bold {Q_TEAL}]{ps.normal_win_rate:.1%}[/]",
            f"AVG CONF {ps.normal_avg_confidence:.1%}   "
            f"AVG EDGE {ps.normal_avg_edge:+.2%}",
            f"DD RISK {risk_index:.1f}/10  {qbar(risk_index / 10, 12, risk_color)}  "
            f"[bold {risk_color}]{risk_state}[/]",
        ]

    def _share_price_line(self) -> str:
        """Both outcome shares, live.

        UP and DOWN are the two instruments actually bought, so both print
        regardless of which side the model currently favours. A trailing `*`
        marks a quote whose book has gone stale (>5s), so a frozen number is
        never mistaken for a live one. The sum is shown because on a binary
        pair it should sit near 1.000 — a wide miss means one leg's quote is
        bad, not that there is free money.
        """
        up, down = self.data.pm_up_price, self.data.pm_down_price
        try:
            up_fresh = bool(self.data.pm_book_is_fresh("UP", 5.0))
            down_fresh = bool(self.data.pm_book_is_fresh("DOWN", 5.0))
        except Exception:  # noqa: BLE001 — display must never break the render
            up_fresh = down_fresh = False

        def cell(label: str, value, fresh: bool, tone: str) -> str:
            if value is None:
                return f"[{Q_MUTED}]{label} —[/]"
            colour = tone if fresh else Q_MUTED
            return (f"[{Q_MUTED}]{label}[/] "
                    f"[bold {colour}]{value:.3f}{'' if fresh else '*'}[/]")

        line = (f"{cell('UP', up, up_fresh, Q_GREEN)}   "
                f"{cell('DOWN', down, down_fresh, Q_RED)}")
        if up is not None and down is not None:
            total = up + down
            tone = Q_MUTED if abs(total - 1.0) <= 0.02 else Q_GOLD
            line += f"   [{tone}]Σ {total:.3f}[/]"
        return line

    def _quant_edge_lines(self) -> list[str]:
        p = self.latest_prediction
        if not p:
            return [
                f"[{Q_MUTED}]CURRENT SIGNAL[/]",
                f"[bold {Q_GOLD}]SCANNING[/]",
                "",
                self._share_price_line(),
                "Waiting for market discovery and first model pass.",
            ]
        side_color = Q_GREEN if p.trade_side == "UP" else Q_RED
        ask_book = (
            self.data.pm_up_book if p.trade_side == "UP" else self.data.pm_down_book
        )
        ask = ask_book.best_ask
        conservative = (
            p.conservative_edge if p.conservative_edge is not None else p.expected_value
        )
        approved = p.using_validated_model and p.model_live_approved
        model_bg = Q_GREEN_SOFT if approved else Q_GOLD_SOFT
        model_label = "LIVE-APPROVED" if approved else self.cfg.learning.model_mode
        narrow = bool(self._console and self._console.size.width < 150)
        if narrow:
            ask_text = f"{ask:.3f}" if ask is not None else "—"
            return [
                self._q_chip("MODEL", model_label, model_bg),
                f"[bold {side_color}]{p.trade_side}[/] P={p.p_up if p.trade_side == 'UP' else p.p_down:.1%}"
                f" · CONF [{Q_TEAL}]{p.confidence:.1%}[/]",
                f"EDGE [{Q_GREEN if p.expected_value >= 0 else Q_RED}]{p.expected_value:+.2%}[/]"
                f" · LCB [{Q_GREEN if conservative >= 0 else Q_RED}]{conservative:+.2%}[/]",
                self._share_price_line(),
                f"ASK {ask_text} · MKT {p.market_p_up:.1%}",
                f"BRIDGE {p.bridge_p:.1%} · COH {p.coherence:.2f}",
                f"REGIME [bold {Q_BLUE}]{rich_escape(p.features.regime)}[/]",
            ]
        return [
            f"[{Q_MUTED}]CURRENT SIGNAL[/]  {self._q_chip('MODEL', model_label, model_bg)}",
            f"[bold {side_color}]{p.trade_side}[/]  P={p.p_up if p.trade_side == 'UP' else p.p_down:.1%}",
            f"CONF [bold {Q_TEAL}]{p.confidence:.1%}[/]   EDGE [bold {Q_GREEN if p.expected_value >= 0 else Q_RED}]{p.expected_value:+.2%}[/]",
            self._share_price_line(),
            f"LCB EDGE [{Q_GREEN if conservative >= 0 else Q_RED}]{conservative:+.2%}[/]"
            f"   ASK {ask:.3f}"
            if ask is not None
            else f"LCB EDGE [{Q_GREEN if conservative >= 0 else Q_RED}]{conservative:+.2%}[/]   ASK —",
            f"MARKET P(UP) {p.market_p_up:.1%}   BRIDGE {p.bridge_p:.1%}",
            f"REGIME [bold {Q_BLUE}]{rich_escape(p.features.regime)}[/]   COHERENCE {p.coherence:.2f}",
        ]

    def _quant_chart_lines(self) -> list[str]:
        values = [value for _, value in self.data.price_series()][-160:]
        current = values[-1] if values else self.data.current_price()
        change = (
            (values[-1] / values[0] - 1.0) if len(values) >= 2 and values[0] else 0.0
        )
        change_color = Q_GREEN if change >= 0 else Q_RED
        live_track = motion_track(6, self._motion_frame(), Q_TEAL, active=bool(values))
        head = (
            f"[bold {Q_INK}]${current:,.2f}[/]  "
            f"[bold {change_color}]{change:+.2%}[/]  "
            f"[{Q_MUTED}]{len(values)} OBS[/]  "
            f"[{Q_MUTED}]LIVE[/] {live_track}"
            if current
            else f"[{Q_MUTED}]waiting for BTC ticks[/]"
        )
        # The price axis costs 9 columns, so trade candle count for it on a
        # narrower console rather than letting the row wrap.
        narrow = bool(self._console and self._console.size.width < 150)
        return [head, *candle_chart(
            values, candles=14 if narrow else 18, height=5, price_axis=True)]

    def _quant_cycle(self, snap: dict):
        stages = ("SCAN", "DETECT", "VALIDATE", "SIZE", "FILL", "SETTLE")
        phase = self._active_phase()
        if phase <= 0:
            active = int(time.monotonic() * 2) % 2 if self.animations else 0
        elif phase == 1:
            active = 2
        elif phase == 2:
            active = 4
        else:
            active = 5

        table = Table.grid(expand=True, padding=(0, 1))
        table.style = f"{Q_INK} on {Q_BG}"
        for _ in stages:
            table.add_column(ratio=1)
        cells = []
        for index, name in enumerate(stages):
            if index < active:
                style = f"bold {Q_CHIP_INK} on {Q_GREEN_SOFT}"
                marker = "✓"
            elif index == active:
                active_bg = (
                    Q_RED
                    if name == "SETTLE" and snap["settlement_status"] == "AWAITING"
                    else Q_GOLD
                )
                style = f"bold white on {active_bg}"
                marker = (
                    "◆"
                    if not self.animations or int(time.monotonic() * 4) % 2
                    else "◇"
                )
            else:
                style = f"{Q_MUTED} on {Q_BG_ALT}"
                marker = "·"
            cells.append(Text(f"{index + 1:02d} {marker}\n{name}", style=style))
        table.add_row(*cells)
        return self._q_panel(
            f"EXECUTION CYCLE · #{snap['cycle']}",
            table,
            Q_BORDER,
            f"LAT {snap['feeds']['latency_ms']:.0f}ms",
        )

    def _quant_orbit_lines(self, flow, frame: int) -> list[str]:
        """Animated freshness orbit over the seven configured spot venues."""
        venue_specs = (
            ("binance", "BN"),
            ("coinbase", "CB"),
            ("okx", "OK"),
            ("bybit", "BY"),
            ("kraken", "KR"),
            ("bitfinex", "BF"),
            ("bitstamp", "BS"),
        )
        scan = frame % len(venue_specs) if frame >= 0 else -1
        cells: list[str] = []
        for index, (venue, label) in enumerate(venue_specs):
            observed = flow.venues.get(venue)
            if observed is None:
                if index == scan:
                    cells.append(f"[bold {Q_CHIP_INK} on {Q_GOLD_SOFT}] {label}○ [/]")
                else:
                    cells.append(f"[{Q_MUTED}]{label}○[/]")
                continue
            color = (
                Q_GREEN
                if observed.imbalance > 0.03
                else Q_RED
                if observed.imbalance < -0.03
                else Q_TEAL
            )
            if index == scan:
                background = (
                    Q_GREEN_SOFT
                    if observed.imbalance > 0.03
                    else Q_RED_SOFT
                    if observed.imbalance < -0.03
                    else Q_BG_ALT
                )
                cells.append(f"[bold {Q_INK} on {background}] {label}● [/]")
            else:
                cells.append(f"[bold {color}]{label}●[/]")
        orbit = f"[{Q_BORDER}]─[/]".join(cells)
        core_frames = ("◇", "◈", "◆", "◈")
        core = core_frames[frame % len(core_frames)] if frame >= 0 else "◆"
        core_color = Q_GREEN if flow.trusted else Q_GOLD
        motion_label = "UI SCAN" if frame >= 0 else "UI STATIC"
        first = (
            f"[{Q_MUTED}]SPOT ORBIT · {motion_label}[/]  {orbit}   "
            f"[bold {core_color}]{core}[/] [bold {Q_INK}]BTC CORE[/]"
        )

        total = flow.buy_btc + flow.sell_btc
        if total > 0:
            buy_share = flow.buy_btc / total
            state = "TRUST" if flow.trusted else "WAIT"
            state_bg = Q_GREEN_SOFT if flow.trusted else Q_GOLD_SOFT
            second = (
                f"[{Q_MUTED}]OBS 5s[/]  B [{Q_GREEN}]{buy_share:.0%}[/] / "
                f"S [{Q_RED}]{1.0 - buy_share:.0%}[/] · IMB "
                f"[{Q_GREEN if flow.imbalance >= 0 else Q_RED}]{flow.imbalance:+.1%}[/] · "
                f"BREADTH {flow.breadth:+.1%} · DISP {flow.dispersion_bps:.1f}bp · "
                f"COVER {flow.coverage:.0%}  "
                f"[bold {Q_INK} on {state_bg}] {state} [/]"
            )
        else:
            second = (
                f"[{Q_MUTED}]OBS 5s · awaiting fresh normalized venue "
                f"trades · no flow value fabricated[/]"
            )
        return [first, second]

    def _quant_decision_lines(self, snap: dict) -> list[str]:
        p = self.latest_prediction
        flow = self.data.global_flow_snapshot(5.0, "spot")
        live_feeds, core_feeds = self._core_feed_count(snap)
        signal = p.prediction if p else "WAIT"
        signal_bg = (
            Q_GREEN_SOFT
            if signal == "UP"
            else Q_RED_SOFT
            if signal == "DOWN"
            else Q_GOLD_SOFT
        )
        flow_bg = Q_GREEN_SOFT if flow.trusted else Q_GOLD_SOFT
        model_bg = Q_GREEN_SOFT if p and p.using_validated_model else Q_GOLD_SOFT
        edge_value = (
            p.conservative_edge
            if p and p.conservative_edge is not None
            else p.expected_value
            if p
            else None
        )
        edge_bg = (
            Q_GREEN_SOFT if edge_value is not None and edge_value >= 0 else Q_RED_SOFT
        )
        ps = self.portfolio.snapshot()
        risk_bg = (
            Q_GREEN_SOFT
            if ps.max_drawdown < 0.08
            else Q_GOLD_SOFT
            if ps.max_drawdown < 0.20
            else Q_RED_SOFT
        )
        pos = snap["position"]
        order_value = (
            f"{pos['side']} {pos['shares']:.1f}sh @ {pos['entry']:.3f} = ${pos['size_usd']:.2f}"
            if pos
            else "AWAIT"
            if snap["settlement_status"] == "AWAITING"
            else "FLAT"
        )
        order_bg = Q_GREEN_SOFT if pos else Q_GOLD_SOFT
        settle_bg = Q_GREEN_SOFT if snap["settlement_status"] == "SETTLED" else Q_BG_ALT

        if p:
            drivers = {
                "FLOW": p.features.trade_flow,
                "GLOBAL": p.features.ob_imbalance,
                "MOM": p.features.momentum,
                "PM": p.features.pm_flow,
                "MACD": p.features.macd_score,
            }
            top = sorted(drivers.items(), key=lambda row: -abs(row[1]))[:3]
            driver_text = " · ".join(
                f"{name} [{Q_GREEN if value >= 0 else Q_RED}]{value:+.2f}[/]"
                for name, value in top
            )
            chain = (
                f"MARKET {p.market_p_up:.1%} → BRIDGE {p.bridge_p:.1%} → "
                f"MODEL {p.p_up:.1%}"
            )
        else:
            driver_text = f"[{Q_MUTED}]awaiting observed signal drivers[/]"
            chain = "MARKET — → BRIDGE — → MODEL —"
        flow_value = f"{flow.coverage:.0%} {'OK' if flow.trusted else 'WAIT'}"
        frame = self._motion_frame()

        def shifted(offset: int) -> int:
            return frame + offset if frame >= 0 else -1

        feed_track = motion_track(5, shifted(0), Q_TEAL, active=live_feeds > 0)
        market_track = motion_track(5, shifted(2), Q_VIOLET, active=p is not None)
        signal_color = (
            Q_GREEN if signal == "UP" else Q_RED if signal == "DOWN" else Q_GOLD
        )
        signal_track = motion_track(15, shifted(4), signal_color, active=p is not None)
        global_track = motion_track(
            6, shifted(1), Q_TEAL, active=bool(flow.active_venues)
        )
        model_track = motion_track(6, shifted(3), Q_VIOLET, active=p is not None)
        edge_track = motion_track(
            6,
            shifted(5),
            Q_GREEN if edge_value is not None and edge_value >= 0 else Q_RED,
            active=edge_value is not None,
        )
        order_track = motion_track(4, shifted(1), Q_GOLD, active=pos is not None)
        risk_track = motion_track(6, shifted(6), Q_TEAL, reverse=True)

        lines = [
            f"{self._q_chip('CORE', f'{live_feeds}/{core_feeds}', Q_GREEN_SOFT if live_feeds == core_feeds else Q_GOLD_SOFT)} "
            f"{feed_track} {self._q_chip('MARKET', 'BTC 5M')} {market_track} "
            f"{self._q_chip('SIGNAL', signal, signal_bg)} {signal_track}┐",
            f"                                      ├{global_track} "
            f"{self._q_chip('GLOBAL', flow_value, flow_bg)} {motion_track(7, shifted(2), Q_TEAL, active=bool(flow.active_venues))}┤",
            f"                                      ├{model_track} "
            f"{self._q_chip('MODEL', self.cfg.learning.model_mode, model_bg)} {motion_track(7, shifted(4), Q_VIOLET, active=p is not None)}┤",
            f"                                      ├{edge_track} "
            f"{self._q_chip('COST EDGE', f'{edge_value:+.2%}' if edge_value is not None else '—', edge_bg)} "
            f"{motion_track(7, shifted(6), Q_GREEN if edge_value is not None and edge_value >= 0 else Q_RED, active=edge_value is not None)}┼"
            f"{order_track}{self._q_chip('ORDER', order_value, order_bg)} "
            f"{motion_track(4, shifted(3), Q_GOLD, active=pos is not None)}"
            f"{self._q_chip('SETTLE', snap['settlement_status'], settle_bg)}",
            f"                                      └{risk_track} "
            f"{self._q_chip('RISK', f'DD {ps.max_drawdown:.1%}', risk_bg)} "
            f"{motion_track(10, shifted(5), Q_TEAL, reverse=True)}┘",
            f"[{Q_MUTED}]PROBABILITY CHAIN[/]  {chain}",
            f"[{Q_MUTED}]LIVE DRIVERS[/]       {driver_text}",
            *self._quant_orbit_lines(flow, frame),
        ]

        values = _finite_values(value for _, value in self.data.price_series())[-240:]
        console_width = self._console.size.width if self._console else 144
        console_height = self._console.size.height if self._console else 48
        field_width = min(104, max(64, console_width - 48))
        field_height = max(3, min(8, console_height - 39))
        if len(values) >= 2 and values[0]:
            low, high, latest = min(values), max(values), values[-1]
            delta = latest / values[0] - 1.0
            swing = (high - low) / values[0]
            position = (latest - low) / (high - low) if high > low else 0.5
            returns = [
                values[index] / values[index - 1] - 1.0
                for index in range(1, len(values))
                if values[index - 1]
            ]
            tick_rms = (
                math.sqrt(sum(value * value for value in returns) / len(returns))
                if returns
                else 0.0
            )
            direction_color = Q_GREEN if delta >= 0 else Q_RED
            scan_label = "◆ VISUAL SCAN" if frame >= 0 else "VISUAL STATIC"
            pulse_head = (
                f"[bold {Q_INK}]BTC LIVE PRICE MATRIX[/]  "
                f"[{Q_MUTED}]{len(values)} OBS[/] · LAST "
                f"[bold {Q_BLUE}]${latest:,.2f}[/] · NET "
                f"[bold {direction_color}]{delta:+.3%}[/] · SPAN "
                f"[{Q_VIOLET}]{swing:.3%}[/]"
            )
            micro_head = (
                f"[{Q_MUTED}]TICK RMS[/] [{Q_GOLD}]{tick_rms:.4%}[/] · "
                f"[{Q_MUTED}]RANGE POSITION[/] "
                f"{qbar(position, 12, direction_color)} "
                f"[bold {direction_color}]{position:.0%}[/] · "
                f"[{Q_GOLD}]{scan_label} · DISPLAY ONLY[/]"
            )
        else:
            scan_label = "◆ VISUAL SCAN" if frame >= 0 else "VISUAL STATIC"
            pulse_head = (
                f"[{Q_MUTED}]BTC LIVE PRICE MATRIX · waiting for observed "
                f"ticks · {scan_label}[/]"
            )
            micro_head = f"[{Q_MUTED}]No price geometry is fabricated.[/]"
        lines.append(pulse_head)
        lines.append(micro_head)
        lines.extend(
            pulse_field(values, width=field_width, height=field_height, phase=frame)
        )
        return lines

    def _quant_quality_lines(self, snap: dict) -> list[str]:
        p = self.latest_prediction
        flow = self.data.global_flow_snapshot(5.0, "spot")
        core_live, core_total = self._core_feed_count(snap)
        core_state, core_bg = self._core_feed_state(
            snap, self._core_starting_elapsed(snap))
        # Before a prediction exists there is no selected trade side. Treat the
        # PM book as ready when either outcome book is fresh, rather than always
        # probing UP and falsely showing BLOCK while DOWN is already streaming.
        side = p.trade_side if p else None
        pm_up_fresh = self.data.pm_book_is_fresh("UP", 5.0)
        pm_down_fresh = self.data.pm_book_is_fresh("DOWN", 5.0)
        pm_fresh = (self.data.pm_book_is_fresh(side, 5.0)
                    if side in {"UP", "DOWN"}
                    else (pm_up_fresh or pm_down_fresh))
        pm_status = snap["feeds"].get("polymarket", "WAITING")
        if pm_fresh:
            pm_value, pm_state, pm_bg = "fresh", "PASS", Q_GREEN_SOFT
        elif pm_status in {"CONNECTING", "WAITING"}:
            pm_value, pm_state, pm_bg = "waiting", "STARTING", Q_GOLD_SOFT
        elif pm_status == "LIVE":
            pm_value, pm_state, pm_bg = "syncing", "WAIT", Q_GOLD_SOFT
        else:
            pm_value, pm_state, pm_bg = "stale", "BLOCK", Q_RED_SOFT
        model_state = (
            "VALID" if p and p.using_validated_model else self.cfg.learning.model_mode
        )
        edge = (
            p.conservative_edge
            if p and p.conservative_edge is not None
            else p.expected_value
            if p
            else None
        )
        ps = self.portfolio.snapshot()
        db_ok = self._db_health()

        def row(name: str, value: str, state: str, bg: str) -> str:
            return (
                f"{name:<7} [{Q_TEAL}]{value:<8}[/] "
                f"[bold {Q_CHIP_INK} on {bg}] {state:<8} [/]"
            )

        return [
            row(
                "CORE",
                f"{core_live}/{core_total}",
                core_state,
                core_bg,
            ),
            row(
                "FLOW",
                f"{flow.coverage:.0%}/{self.data.global_flow.min_coverage:.0%}",
                "TRUST" if flow.trusted else "WAIT",
                Q_GREEN_SOFT if flow.trusted else Q_GOLD_SOFT,
            ),
            row(
                "PM BOOK",
                pm_value,
                pm_state,
                pm_bg,
            ),
            row(
                "MODEL",
                f"{p.confidence:.0%}" if p else "—",
                model_state[:8],
                Q_GREEN_SOFT if p and p.using_validated_model else Q_GOLD_SOFT,
            ),
            row(
                "EDGE",
                f"{edge:+.2%}" if edge is not None else "—",
                "POSITIVE" if edge is not None and edge > 0 else "WAIT",
                Q_GREEN_SOFT if edge is not None and edge > 0 else Q_GOLD_SOFT,
            ),
            row(
                "RISK",
                f"DD {ps.max_drawdown:.1%}",
                "SAFE" if ps.max_drawdown < 0.08 else "WATCH",
                Q_GREEN_SOFT if ps.max_drawdown < 0.08 else Q_GOLD_SOFT,
            ),
            row(
                "DB",
                "online" if db_ok else "down",
                "PASS" if db_ok else "BLOCK",
                Q_GREEN_SOFT if db_ok else Q_RED_SOFT,
            ),
        ]

    def _settled_pnls(self, n: int = 200) -> list[float]:
        def load() -> list[float]:
            from database import get_db

            rows = get_db().settled_trades(official_only=True)
            return _finite_values(
                row["pnl"] for row in rows if row["result"] in ("WIN", "LOSS", "PUSH")
            )[-n:]
        return self._cached_display(f"settled-pnls:{n}", 1.0, load, [])

    def _quant_pnl_lines(self) -> list[str]:
        ps = self.portfolio.snapshot()
        equity = self._equity_curve(70)
        color = Q_GREEN if ps.official_pnl >= 0 else Q_RED
        return [
            f"[bold {color}]${ps.bankroll:,.2f}[/]  [{color}]{ps.official_roi:+.2%}[/]",
            spark(equity, 32)
            if equity
            else f"[{Q_MUTED}]no official equity curve yet[/]",
            f"MONITOR {self._pnl_monitor_markup()} · OFFICIAL "
            f"[{color}]${ps.official_pnl:+,.2f}[/]",
            f"MODEL WIN {ps.normal_win_rate:.1%} · {ps.normal_wins}/{ps.normal_trades}",
            f"FORCED {ps.forced_wins}/{ps.forced_trades} EXCL · ${ps.forced_pnl:+.2f}",
            f"DAY {ps.daily_pnl:+.2f} · WEEK {ps.weekly_pnl:+.2f} · DD {ps.max_drawdown:.2%}",
            "LAST EXEC  " + trade_strip(self._last_results(8)),
        ]

    def _quant_position_lines(self, snap: dict) -> list[str]:
        """The open position, its live mark, and the settlement it feeds into."""
        pos = snap["position"]
        status = snap["settlement_status"]
        lines: list[str] = []

        if pos:
            side = pos["side"]
            side_color = Q_GREEN if side == "UP" else Q_RED
            awaiting = status == "AWAITING"
            chip_bg = (Q_GOLD_SOFT if awaiting
                       else Q_GREEN_SOFT if side == "UP" else Q_RED_SOFT)
            lines.append(
                f"[bold {Q_CHIP_INK} on {chip_bg}] "
                f"{'◉ AWAITING' if awaiting else '▶ IN PLAY'} [/] "
                f"[bold {side_color}]{side}[/]")
            lines.append(
                f"[{Q_MUTED}]SIZE[/]  {pos['shares']:.1f}sh @ {pos['entry']:.3f}"
                f"  [{Q_INK}]${pos['size_usd']:,.2f}[/]")
            # Mark at the bid — the price the position could actually be exited
            # at — so unrealized PnL never flatters a wide book.
            book = (self.data.pm_up_book if side == "UP"
                    else self.data.pm_down_book)
            mark = book.best_bid if book else None
            entry = float(pos["entry"] or 0.0)
            if mark and entry and self.data.pm_book_is_fresh(side, 5.0):
                unreal = float(pos["shares"]) * (float(mark) - entry)
                ucol = Q_GREEN if unreal >= 0 else Q_RED
                lines.append(
                    f"[{Q_MUTED}]MARK[/]  {mark:.3f}  "
                    f"[bold {ucol}]${unreal:+,.2f}[/]  "
                    f"[{ucol}]{float(mark) / entry - 1.0:+.1%}[/]")
            else:
                lines.append(f"[{Q_MUTED}]MARK[/]  [{Q_MUTED}]no fresh book[/]")
            p = self.latest_prediction
            if p and p.prediction != side:
                lines.append(
                    f"[bold {Q_RED}]SIDE MISMATCH[/] "
                    f"[{Q_MUTED}]model[/] {p.prediction}")
        else:
            lines.append(f"[bold {Q_CHIP_INK} on {Q_BG_ALT}] ▷ FLAT [/]")
            lines.append(f"[{Q_MUTED}]no open position[/]")

        while len(lines) < 4:
            lines.append("")
        status_color = (Q_GOLD if status == "AWAITING"
                        else Q_GREEN if status == "SETTLED" else Q_MUTED)
        lines.append(
            f"[{Q_MUTED}]SETTLE[/]  [{status_color}]{status}[/]"
            f"  [{Q_MUTED}]pending[/] {self._pending_settlement_count()}")
        settled = self.latest_settlement
        if settled:
            rcol = Q_GREEN if settled.result == "WIN" else Q_RED
            lines.append(
                f"[{Q_MUTED}]LAST[/]  [bold {rcol}]{settled.result}[/]  "
                f"[{Q_MUTED}]official[/] {settled.official_outcome}  "
                f"[{rcol}]${settled.pnl:+,.2f}[/]")
        else:
            lines.append(f"[{Q_MUTED}]LAST[/]  [{Q_MUTED}]no settlement yet[/]")
        return (lines + [""] * 7)[:7]

    def _quant_tape_lines(self, limit: int = 6) -> list[str]:
        rows = [(*row, "BN") for row in list(self.data.trades)[-limit:]]
        rows += [(*row, "CB") for row in list(self.data.cb_trades)[-limit:]]
        rows.sort(key=lambda row: row[0])
        rows = rows[-limit:]
        if not rows:
            return [f"[{Q_MUTED}]waiting for public trades…[/]", "", "", "", "", "", ""]
        lines = []
        for ts, price, qty, side, venue in rows:
            stamp = datetime.fromtimestamp(ts, tz=ET).strftime("%H:%M:%S")
            color = Q_GREEN if side == "buy" else Q_RED
            qty_text = _format_btc_qty(qty)
            if self._console and self._console.size.width < 150:
                lines.append(
                    f"[{Q_MUTED}]{stamp}[/] [{color}]{side.upper()[0]}[/] "
                    f"{venue} {qty_text:>8}@{price:>8,.0f}"
                )
            else:
                lines.append(
                    f"[{Q_MUTED}]{stamp}[/] [{color}]{side.upper():<4}[/] "
                    f"{venue} {qty_text:>10} @ {price:>9,.1f}"
                )
        return (lines + [""] * 7)[:7]

    def _quant_footer(self, snap: dict):
        configured_flow = self._configured_spot_venues()
        flow = self.data.global_flow_snapshot(5.0, "spot")
        width = self._console.size.width if self._console else 144
        frame = self._motion_frame()
        core_frames = ("◇", "◈", "◆", "◈")
        core = core_frames[frame % len(core_frames)] if frame >= 0 else "◆"
        motion = "MOTION" if self.animations else "STATIC"
        if width < 150:
            text = (
                f" {core} QPX · {self.cfg.learning.model_mode} · G {len(flow.active_venues)}/{configured_flow} "
                f"{flow.coverage:.0%} · {snap['feeds']['latency_ms']:.0f}ms · "
                f"{snap['mode']} · UI {motion} "
            )
        else:
            text = (
                f" {core} QPX · {self.cfg.learning.model_mode}  ·  GLOBAL {len(flow.active_venues)}/{configured_flow} "
                f"({flow.coverage:.0%})  ·  LAT {snap['feeds']['latency_ms']:.0f}ms  ·  "
                f"MODE {snap['mode']}  ·  UI {motion} / DISPLAY ONLY — NO TRADING LOGIC "
            )
        return Text(text, justify="center", style=f"bold {Q_MUTED} on {Q_BG_ALT}")

    def _render_quant(self):
        snap = self.state.snapshot()
        width = self._console.size.width if self._console else 144
        height = self._console.size.height if self._console else 48
        if width < 132 or height < 42:
            return self._render_quant_compact(snap, width, height)

        root = Layout(name="quant-root")
        root.split_column(
            Layout(name="header", size=5),
            Layout(name="cards", size=8),
            Layout(name="cycle", size=4),
            Layout(name="decision", ratio=1, minimum_size=10),
            Layout(name="bottom", size=9),
            Layout(name="footer", size=1),
        )

        cards = Table.grid(expand=True, padding=0)
        cards.style = f"{Q_INK} on {Q_BG}"
        cards.add_column(ratio=4, style=f"{Q_INK} on {Q_BG}")
        cards.add_column(width=1, style=f"on {Q_BG_ALT}")
        cards.add_column(ratio=3, style=f"{Q_INK} on {Q_BG}")
        cards.add_column(width=1, style=f"on {Q_BG_ALT}")
        cards.add_column(ratio=5, style=f"{Q_INK} on {Q_BG}")
        cards.add_row(
            self._q_panel(
                "ACCOUNT · VERIFIED DATA", self._quant_account_lines(), Q_GREEN
            ),
            Text(" ", style=f"on {Q_BG_ALT}"),
            self._q_panel("CURRENT EDGE", self._quant_edge_lines(), Q_GOLD),
            Text(" ", style=f"on {Q_BG_ALT}"),
            self._q_panel(
                "BTC / USD · LIVE TICKS", self._quant_chart_lines(), Q_BORDER
            ),
        )

        bottom = Table.grid(expand=True, padding=0)
        bottom.style = f"{Q_INK} on {Q_BG}"
        for index in range(7):
            if index % 2:
                bottom.add_column(width=1, style=f"on {Q_BG_ALT}")
            else:
                bottom.add_column(ratio=1, style=f"{Q_INK} on {Q_BG}")
        bottom.add_row(
            self._q_panel(
                "LIVE QA" if width < 150 else "ROBUSTNESS · LIVE QA",
                self._quant_quality_lines(snap),
                Q_BORDER,
            ),
            Text(" ", style=f"on {Q_BG_ALT}"),
            self._q_panel(
                "PNL · OFFICIAL" if width < 150 else "PNL GROWTH · OFFICIAL",
                self._quant_pnl_lines(),
                Q_GREEN,
            ),
            Text(" ", style=f"on {Q_BG_ALT}"),
            self._q_panel(
                "POSITION · SETTLE" if width < 150
                else "LIVE POSITION · SETTLEMENT",
                self._quant_position_lines(snap),
                Q_GOLD,
            ),
            Text(" ", style=f"on {Q_BG_ALT}"),
            self._q_panel(
                "PUBLIC TAPE" if width < 150 else "PUBLIC TAPE · LIVE",
                self._quant_tape_lines(),
                Q_TEAL,
            ),
        )

        root["header"].update(self._quant_header(snap))
        root["cards"].update(cards)
        root["cycle"].update(self._quant_cycle(snap))
        root["decision"].update(
            self._q_panel(
                "LIVE SIGNAL FIELD · EVERY VALUE TRACEABLE",
                self._quant_decision_lines(snap),
                Q_BORDER,
                f"MOTION = UI ONLY · PHASE {self._sched_phase.upper()}",
            )
        )
        root["bottom"].update(bottom)
        root["footer"].update(self._quant_footer(snap))
        return root

    def _render_quant_compact(self, snap: dict, width: int, height: int):
        if width < 86 or height < 30:
            return self._render_compact()
        root = Layout(name="quant-compact")
        root.split_column(
            Layout(name="header", size=5),
            Layout(name="cycle", size=5),
            Layout(name="body", ratio=1),
            Layout(name="footer", size=1),
        )
        root["body"].split_row(Layout(name="left"), Layout(name="right"))
        root["left"].split_column(Layout(name="account"), Layout(name="quality"))
        root["right"].split_column(Layout(name="edge"), Layout(name="chart"))
        root["header"].update(self._quant_header(snap))
        root["cycle"].update(self._quant_cycle(snap))
        root["account"].update(
            self._q_panel("ACCOUNT", self._quant_account_lines(), Q_GREEN)
        )
        root["quality"].update(
            self._q_panel("LIVE QA", self._quant_quality_lines(snap), Q_BORDER)
        )
        root["edge"].update(
            self._q_panel("CURRENT EDGE", self._quant_edge_lines(), Q_GOLD)
        )
        root["chart"].update(
            self._q_panel("BTC / USD", self._quant_chart_lines(), Q_BORDER)
        )
        root["footer"].update(self._quant_footer(snap))
        return root

    # -- FULL ----------------------------------------------------------------
    def _render_full(self):
        from rich.table import Table

        snap = self.state.snapshot()

        # Scale order-book depth to the window so the columns fill a tall screen
        # instead of leaving a gap. Trimmed vs before because FEEDS now stacks
        # under MARKET in the left column.
        h = self._console.size.height if self._console else 40
        levels = max(4, min(8, (h - 36) // 2))

        body = Table.grid(expand=True, padding=(0, 2))
        for _ in range(3):
            body.add_column(ratio=1)
        # INFRASTRUCTURE was split in two to balance the columns: FEEDS (data
        # plumbing) under MARKET, SYSTEM (health/errors) under NET EDGE. The
        # middle column now holds just QUANT + MODEL HEALTH.
        market_col = Group(
            self._block("MARKET", "cyan", self._market_lines(snap, levels)),
            Text(""),
            self._block("FEEDS", "blue", self._feeds_lines(snap)),
        )
        quant_col = Group(
            self._block("QUANT", "magenta", self._quant_lines()),
            Text(""),
            self._block("MODEL HEALTH", "green", self._modelhealth_lines(snap)),
        )
        exec_col = Group(
            self._block("EXECUTION · PORTFOLIO", "white", self._exec_lines(snap)),
            Text(""),
            self._block("NET EDGE", "yellow", self._netedge_lines(snap)),
            Text(""),
            self._block("SYSTEM", "blue", self._system_lines(snap)),
        )
        body.add_row(market_col, quant_col, exec_col)
        return Group(
            self._header(snap),
            Text(""),
            Align.center(Text.from_markup(phase_timeline(self._active_phase()))),
            Text(""),
            body,
        )

    # -- COMPACT -------------------------------------------------------------
    def _render_compact(self):
        snap = self.state.snapshot()
        cur = self.data.current_price()
        ptb = snap["price_to_beat"]
        p = self.latest_prediction
        f = snap["feeds"]
        lines = [
            f"BTC [bold cyan]{cur:,.2f}[/]   PTB [cyan]{ptb:,.2f}[/]"
            if cur and ptb
            else "[bright_black]market warming up…[/]",
            ptb_indicator(cur, ptb),
            countdown_bar(snap["seconds_remaining"], self.cfg.cycle.market_seconds),
            "",
        ]
        if p:
            pc = "green" if p.prediction == "UP" else "red"
            g_text, g_bar = conf_gauge(p.confidence)
            eec = "green" if p.expected_value >= 0 else "red"
            lines += [
                f"PREDICTION [bold {pc}]{p.prediction}[/]   {ev_meter(p.expected_value)}",
                f"YES [green]{p.p_up:.0%}[/] / NO [red]{p.p_down:.0%}[/]   "
                f"CONF [bold]{p.confidence:.0%}[/]   EDGE [{eec}]{p.expected_value:+.1%}[/]",
                g_text,
            ]
        outlook = self.latest_next_outlook
        if outlook:
            oc = "green" if outlook.next_prediction == "UP" else "red"
            lines.append(
                f"NEXT PTB~ [cyan]{outlook.estimated_next_ptb:,.2f}[/] · "
                f"[bold {oc}]{outlook.next_prediction}[/] "
                f"{max(outlook.next_p_up, outlook.next_p_down):.0%} · "
                f"close~ {outlook.estimated_next_close:,.2f}")
        pos = snap["position"]
        lines.append(
            f"Trade  {'[green]' + pos['side'] + '[/] $' + format(pos['size_usd'], '.2f') if pos else '[bright_black]FLAT[/]'}"
            f"   Settlement [yellow]{snap['settlement_status']}[/]"
        )
        lines += [
            "",
            feed_line("Chainlink", f["chainlink"], f["latency_ms"]),
            feed_line("Binance", f["binance"], f["latency_ms"]),
            feed_line("Coinbase", f["coinbase"], f["latency_ms"]),
            feed_line("Polymarket", f["polymarket"], f["latency_ms"]),
            self._global_flow_line(),
        ]
        return Group(
            self._header(snap),
            Text(""),
            Text.from_markup("\n".join(x for x in lines if x is not None)),
        )

    # -- FOCUS ---------------------------------------------------------------
    def _render_focus(self):
        snap = self.state.snapshot()
        p = self.latest_prediction
        cur = self.data.current_price()
        lines = [
            f"[bold cyan]{snap['market_id']}[/]   BTC [cyan]{cur:,.2f}[/]"
            f"   PTB [cyan]{snap['price_to_beat']:,.2f}[/]"
            if cur and snap["price_to_beat"]
            else "[bright_black]awaiting market…[/]",
            "",
        ]
        if p:
            pc = "green" if p.prediction == "UP" else "red"
            g_text, g_bar = conf_gauge(p.confidence, 20)
            bc = "green" if p.trade_side == "UP" else "red"
            eec = "green" if p.expected_value >= 0 else "red"
            lines += [
                f"FINAL PREDICTION   [bold {pc}]{p.prediction}[/]",
                "",
                f"YES (UP) [bold green]{p.p_up:5.1%}[/]   NO (DOWN) [bold red]{p.p_down:5.1%}[/]",
                f"BET [bold {bc}]{p.trade_side}[/]   CONF [bold]{p.confidence:.0%}[/]   "
                f"EXPECTED EDGE [{eec}]{p.expected_value:+.1%}[/]",
                "",
                f"UP   {p.p_up:5.1%}  {hbar(p.p_up, 18, 'green')}",
                f"DOWN {p.p_down:5.1%}  {hbar(p.p_down, 18, 'red')}",
                "",
                g_text,
                g_bar,
                "",
                ev_meter(p.expected_value),
            ]
        else:
            lines.append("[bright_black]no signal yet[/]")
        pos = snap["position"]
        lines += [
            "",
            f"Trade decision  {'[bold green]' + pos['side'] + '[/] @ ' + format(pos['entry'], '.3f') + '  $' + format(pos['size_usd'], '.2f') if pos else '[bright_black]NO POSITION[/]'}",
            f"Settlement      [yellow]{snap['settlement_status']}[/]",
        ]
        return Group(
            Text.from_markup(
                f"[bold magenta]FOCUS[/]  {now_et().strftime('%H:%M:%S ET')}"
            ),
            Text(""),
            Text.from_markup("\n".join(lines)),
        )

    # -- DEBUG ---------------------------------------------------------------
    def _render_debug(self):
        snap = self.state.snapshot()
        f = snap["feeds"]
        ev_lines = [f"  {k:<22} {v}" for k, v in sorted(self._events.items())]
        lat = list(self._lat_samples)
        state_lines = [
            f"  mode={snap['mode']}  cycle={snap['cycle']}  market={snap['market_id']}",
            f"  price_to_beat={snap['price_to_beat']}  secs_left={snap['seconds_remaining']}",
            f"  settlement={snap['settlement_status']}  position={snap['position']}",
            f"  health_ok={snap['health_ok']}",
        ]
        lines = [
            "[bold]RAW FEED STATUS[/]",
            f"  chainlink={f['chainlink']}  binance={f['binance']}  "
            f"coinbase={f['coinbase']}  polymarket={f['polymarket']}",
            f"  okx={f['okx']}  bybit={f['bybit']}  kraken={f['kraken']}  "
            f"bitfinex={f['bitfinex']}  bitstamp={f['bitstamp']}",
            f"  derivatives={f['derivatives']}  deribit={f['deribit']}",
            f"  {self._global_flow_line()}",
            f"  ticks={len(self.data.price_series())}  gaps={self.data.gap_count}  "
            f"rejects={self._total_rejections()}",
            "",
            f"[bold]EVENT BUS[/]  processed={sum(self._events.values())}  "
            f"distinct={len(self._events)}  (no standing queue — direct dispatch)",
            *ev_lines,
            "",
            "[bold]STATE SNAPSHOT[/]",
            *state_lines,
            "",
            f"[bold]SCHEDULER PHASE[/]  {self._sched_phase}  "
            f"(timeline idx {self._active_phase()})",
            "",
            "[bold]INFRA[/]",
            f"  api_errors={self.monitor.error_count if self.monitor else 'n/a'}  "
            f"reconnects={f['reconnects']}  db_writes={self._db_writes}  "
            f"db_health={'OK' if self._db_health() else 'DOWN'}",
            f"  last_error={self._last_error}  recovery={self._recovery}",
            "",
            "[bold]LATENCY PERCENTILES (ms)[/]",
            f"  p50={pctile(lat, 50):.0f}  p90={pctile(lat, 90):.0f}  "
            f"p99={pctile(lat, 99):.0f}  now={f['latency_ms']:.0f}  n={len(lat)}",
        ]
        return Group(
            Text.from_markup(
                f"[bold yellow]DEBUG TELEMETRY[/]  {now_et().strftime('%H:%M:%S ET')}"
            ),
            Text(""),
            Text.from_markup("\n".join(lines)),
        )

    # ===== plain fallback ===================================================
    def _plain(self) -> str:
        snap = self.state.snapshot()
        p = self.latest_prediction
        ps = self.portfolio.snapshot()
        series = [v for _, v in self.data.price_series()][-40:]
        cur = self.data.current_price()
        sr = snap["seconds_remaining"]
        cd = f"{int(sr) // 60:02d}:{int(sr) % 60:02d}" if sr and sr > 0 else "--:--"
        out = [
            "=" * 64,
            f"QUANTUM PRIME X | {snap['mode']} | {now_et().strftime('%H:%M:%S ET')} "
            f"| health {self._health_pct(snap)}%",
            f"BTC {cur:,.2f}  PTB {snap['price_to_beat']:,.2f}  {cd} left"
            if cur and snap["price_to_beat"]
            else "market warming up…",
        ]
        # plain unicode sparkline (no color)
        if series:
            lo, hi = min(series), max(series)
            if hi > lo:
                out.append(
                    "".join(SPARK[int((v - lo) / (hi - lo) * 7)] for v in series)
                )
        if p:
            out.append(
                f"{p.prediction}  UP {p.p_up:.0%} DOWN {p.p_down:.0%} "
                f"conf {p.confidence:.0%} EV {p.expected_value:+.3f}"
            )
        outlook = self.latest_next_outlook
        if outlook:
            out.append(
                f"NEXT PTB~ {outlook.estimated_next_ptb:,.2f} "
                f"{outlook.next_prediction} "
                f"{max(outlook.next_p_up, outlook.next_p_down):.0%} "
                f"close~ {outlook.estimated_next_close:,.2f} "
                f"ends {outlook.next_market_ends_et.strftime('%H:%M:%S ET')}")
        out.append(
            f"MODEL {ps.normal_wins}/{ps.normal_trades} "
            f"win {ps.normal_win_rate:.0%} | forced {ps.forced_wins}/{ps.forced_trades} "
            f"excluded | official PnL {ps.official_pnl:+.2f} "
            f"(quarantined {ps.sim_trades} tr {ps.sim_win_rate:.0%})"
        )
        out.append(
            "phase: "
            + " > ".join(
                (f"[{p}]" if i == self._active_phase() else p)
                for i, p in enumerate(PHASES)
            )
        )
        out.append("=" * 64)
        return "\n".join(out)


if __name__ == "__main__":
    import sys

    os.environ["QPX_SIMULATE"] = "1"
    from data_department import DataDepartment
    from market_discovery_department import MarketDiscoveryDepartment
    from portfolio_department import get_portfolio
    from quant_department import QuantDepartment
    from state_manager import get_state as gs

    mode = sys.argv[1] if len(sys.argv) > 1 else "full"

    async def _demo() -> None:
        dd = DataDepartment()
        await dd.start()
        await asyncio.sleep(2.5)
        market = await MarketDiscoveryDepartment(dd.data).discover()
        gs().set_market(market)
        pred = QuantDepartment(dd.data).predict(market)
        dash = DashboardDepartment(dd.data, get_portfolio(), mode=mode)
        dash.set_prediction(pred)
        dash._phase_idx = 1
        if _HAS_RICH:
            Console(width=120).print(dash.render())
        else:
            print(dash._plain())
        await dd.stop()

    asyncio.run(_demo())
