"""status.py — one-shot progress report for the QPX data-collection run.

Prints capture progress toward the walk-forward minimum (3000 official
markets), recent capture rate with an ETA, paper-trade totals, and the last
error — everything needed to answer "is it working?" in one glance.

Run locally or over SSH:  python status.py
Reads the active-mode DB (BOT_MODE), same convention as the bot itself.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from config import DB_PATH, LOG_DIR, get_config

TARGET_MARKETS = 3000


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def main() -> int:
    cfg = get_config()
    try:
        con = _connect()
    except sqlite3.Error as exc:
        print(f"QPX STATUS unavailable: database does not exist or cannot be opened: {DB_PATH}")
        print(f"Reason: {exc}")
        return 2
    try:
        q = con.execute
        official = q(
            "SELECT COUNT(*) FROM (SELECT market_id FROM settlements "
            "WHERE source='OFFICIAL' AND market_id IS NOT NULL GROUP BY market_id)"
        ).fetchone()[0]
        last24 = q(
            "SELECT COUNT(*) FROM (SELECT market_id FROM settlements "
            "WHERE source='OFFICIAL' AND market_id IS NOT NULL "
            "AND julianday(ts_et) >= julianday('now','-1 day') GROUP BY market_id)"
        ).fetchone()[0]
        trades = q(
            "SELECT COUNT(*) n, COALESCE(SUM(CASE WHEN status='SETTLED' "
            "THEN 1 ELSE 0 END),0) settled FROM trades").fetchone()
        pnl_row = q(
            "WITH latest AS (SELECT s.* FROM settlements s WHERE s.source='OFFICIAL' "
            "AND (s.market_id IS NULL OR s.id=(SELECT MAX(s2.id) FROM settlements s2 "
            "WHERE s2.market_id=s.market_id AND s2.source='OFFICIAL'))) "
            "SELECT COALESCE(SUM(pnl),0) pnl, "
            "COALESCE(SUM(CASE WHEN result='WIN' THEN 1 ELSE 0 END),0) wins, "
            "COALESCE(SUM(CASE WHEN result IN ('WIN','LOSS') THEN 1 ELSE 0 END),0) "
            "scored FROM latest").fetchone()
        shadows = q("SELECT COUNT(*) FROM shadow_predictions").fetchone()[0]
        last_settle = q(
            "SELECT ts_et FROM settlements ORDER BY id DESC LIMIT 1").fetchone()
    except sqlite3.Error as exc:
        print(f"QPX STATUS unavailable: database schema is missing or incompatible: {DB_PATH}")
        print(f"Reason: {exc}")
        return 2
    finally:
        con.close()

    rate_per_day = last24 if last24 > 0 else 0
    remaining = max(0, TARGET_MARKETS - official)
    eta = (f"~{remaining / rate_per_day:.1f} days at current rate"
           if rate_per_day else "unknown (no settlements in last 24h — is the bot running?)")
    last_seen = (str(last_settle["ts_et"])[:19]
                 if last_settle and last_settle["ts_et"] else "never")

    last_error = "-"
    for candidate in (Path(LOG_DIR) / "error.log",):
        if candidate.exists():
            try:
                lines = candidate.read_text(
                    encoding="utf-8", errors="replace").strip().splitlines()
            except OSError:
                lines = []
            if lines:
                last_error = lines[-1][:150]
            break

    pct = official / TARGET_MARKETS * 100
    filled = max(0, min(25, int(pct // 4)))
    bar = "#" * filled + "-" * (25 - filled)
    print("=" * 64)
    print(f"QPX STATUS  |  mode={cfg.mode.value}  |  db={Path(str(DB_PATH)).name}")
    print("=" * 64)
    print(f"Markets   [{bar}] {official}/{TARGET_MARKETS} ({pct:.1f}%)")
    print(f"Rate      {last24} official settlements in last 24h  |  ETA {eta}")
    print(f"Last one  {last_seen}")
    print(f"Trades    {trades['n']} recorded ({trades['settled']} settled)  |  "
          f"paper PnL ${pnl_row['pnl']:+.2f}  |  "
          f"{pnl_row['wins']}/{pnl_row['scored']} scored wins")
    print(f"Shadows   {shadows} model observations")
    print(f"LastError {last_error}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
