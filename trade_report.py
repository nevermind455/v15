"""
trade_report.py — Full breakdown of the bot's settled trades.

Segments OFFICIAL-settled trades by side, entry-price band, and time-of-day so a
profitable (or least-bad) slice is visible. Auto-picks the DB with the most
settled trades (paper or live) unless a path is given.

Run:  python trade_report.py [db_path]
"""
from __future__ import annotations

import datetime
import math
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def _readonly_connection(path: str) -> sqlite3.Connection:
    """Open an existing SQLite database without creating or modifying it."""
    resolved = Path(path).expanduser().resolve()
    uri = f"file:{quote(resolved.as_posix(), safe='/:')}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _pick_db() -> str | None:
    if len(sys.argv) > 1:
        return sys.argv[1]
    best, bestn = None, -1
    for f in ("quantum_prime_x_paper.db", "quantum_prime_x_live.db"):
        if not os.path.exists(f):
            continue
        try:
            with closing(_readonly_connection(f)) as conn:
                row = conn.execute(
                    "SELECT COUNT(*) FROM markets "
                    "WHERE result IN ('WIN','LOSS')").fetchone()
                n = int(row[0]) if row else 0
        except sqlite3.Error:
            n = -1
        if n > bestn:
            best, bestn = f, n
    return best


def _roi(p: float, st: float) -> float:
    return (p / st * 100) if st else 0.0


def _finite_number(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _render_report(c: sqlite3.Connection, db: str) -> None:
    """Render one report from a validated, read-only connection."""
    paper = "paper" in Path(db).name.lower()
    print("=" * 62)
    print(f"TRADE REPORT — {db}")
    print("=" * 62)

    print("settle_source (real=OFFICIAL, others=simulated/quarantined):")
    for src, n, w, p in c.execute(
            "SELECT COALESCE(settle_source,'NULL'), COUNT(*), SUM(result='WIN'), "
            "COALESCE(SUM(pnl),0) FROM markets WHERE result IN ('WIN','LOSS') "
            "GROUP BY settle_source"):
        print(f"  {src:9} n={n:4}  win={(w or 0)/n:.0%}  pnl=${p:+.2f}")

    rows = c.execute(
        "SELECT side, entry_price, size_usd, pnl, result, confidence, event_id "
        "FROM markets WHERE result IN ('WIN','LOSS') AND settle_source='OFFICIAL' "
        "ORDER BY settled_et").fetchall()
    n = len(rows)
    if not n:
        print("\nno OFFICIAL-settled trades yet.")
        return

    # Old/manual databases can contain NULL or non-finite numerics. Ignore
    # malformed rows rather than crashing halfway through an operational report.
    rows = [
        (r[0], min(max(_finite_number(r[1], 0.5), 0.0), 1.0),
         max(_finite_number(r[2]), 0.0),
         _finite_number(r[3]), r[4], _finite_number(r[5]), r[6])
        for r in rows
        if r[0] in {"UP", "DOWN"} and r[4] in {"WIN", "LOSS"}
    ]
    n = len(rows)
    if not n:
        print("\nno valid OFFICIAL-settled trade rows yet.")
        return

    wins = [r for r in rows if r[4] == "WIN"]
    staked = sum(r[2] for r in rows)
    pnl = sum((r[3] or 0) for r in rows)
    print(f"\nOFFICIAL trades = {n}")
    print(f"  win rate  = {len(wins)/n:.0%}")
    print(f"  net pnl   = ${pnl:+.2f}   staked ${staked:.2f}   ROI {_roi(pnl, staked):+.1f}%")
    print(f"  avg entry = {sum(r[1] for r in rows)/n:.3f}   (break-even win rate = this)")
    if paper:
        print("  NOTE: PAPER fills at the MID — ROI is optimistic; real taker pays the spread.")

    print("\nBY SIDE:")
    for sd in ("UP", "DOWN"):
        s = [r for r in rows if r[0] == sd]
        if s:
            w = sum(1 for r in s if r[4] == "WIN")
            st = sum(r[2] for r in s)
            p = sum((r[3] or 0) for r in s)
            print(f"  {sd:4} n={len(s):3} win={w/len(s):.0%} ROI={_roi(p, st):+6.1f}% "
                  f"entry={sum(r[1] for r in s)/len(s):.3f}")

    print("\nBY ENTRY PRICE:")
    for lo, hi in [(0, .55), (.55, .65), (.65, .75), (.75, .85), (.85, 1.01)]:
        b = [r for r in rows if lo <= r[1] < hi]
        if b:
            w = sum(1 for r in b if r[4] == "WIN")
            st = sum(r[2] for r in b)
            p = sum((r[3] or 0) for r in b)
            be = sum(r[1] for r in b) / len(b)
            print(f"  {lo:.2f}-{hi:.2f} n={len(b):3} win={w/len(b):.0%} "
                  f"ROI={_roi(p, st):+6.1f}% (break-even needs win>{be:.0%})")

    print("\nBY TIME-OF-DAY (ET):")
    tod: dict = {}
    for r in rows:
        try:
            hr = datetime.datetime.fromtimestamp(int(r[6].rsplit('-', 1)[-1]), ET).hour
        except (ValueError, AttributeError, IndexError):
            continue
        k = ("00-08 Asia" if hr < 8 else "08-16 EU/US-am" if hr < 16 else "16-24 US-pm")
        d = tod.setdefault(k, [0, 0, 0.0, 0.0])
        d[0] += 1
        d[1] += 1 if r[4] == "WIN" else 0
        d[2] += r[2]
        d[3] += (r[3] or 0)
    for k, (nn, w, st, p) in sorted(tod.items()):
        print(f"  {k:15} n={nn:3} win={w/nn:.0%} ROI={_roi(p, st):+6.1f}% pnl=${p:+.2f}")

    print("\nREAD: compare each slice's win% to its break-even. A slice with"
          "\nwin% clearly above break-even (and ROI>0) is the tunable target.")


def main() -> int:
    db = _pick_db()
    if not db:
        print("trade report unavailable: no existing paper/live database found",
              file=sys.stderr)
        return 2
    if not Path(db).expanduser().is_file():
        print(f"trade report unavailable: database does not exist: {db}",
              file=sys.stderr)
        return 2
    try:
        with closing(_readonly_connection(db)) as conn:
            _render_report(conn, db)
    except (OSError, sqlite3.Error) as exc:
        print(f"trade report unavailable: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
