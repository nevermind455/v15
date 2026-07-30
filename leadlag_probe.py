"""Measure whether BTC spot moves before Polymarket reprices.

This is an offline diagnostic.  Importing the module is intentionally inert;
run it as ``python leadlag_probe.py`` when a report is wanted.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parent


def _readonly_connection(path: Path) -> sqlite3.Connection:
    """Open an existing SQLite database without creating or modifying it."""
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _sample_count(path: Path) -> int | None:
    try:
        with closing(_readonly_connection(path)) as con:
            row = con.execute("SELECT COUNT(*) FROM prediction_samples").fetchone()
        return int(row[0]) if row else 0
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return None


def _candidate_databases() -> list[Path]:
    candidates = [
        *PROJECT_ROOT.glob("backups/*.db"),
        *PROJECT_ROOT.glob("quantum_prime_x*.db"),
    ]
    return sorted({path.resolve() for path in candidates if path.is_file()})


def _select_database(explicit: Path | None = None) -> tuple[Path, int] | None:
    candidates: Iterable[Path] = [explicit] if explicit else _candidate_databases()
    valid: list[tuple[int, Path]] = []
    for path in candidates:
        if path is None or not path.is_file():
            continue
        count = _sample_count(path)
        if count is not None:
            valid.append((count, path.resolve()))
    if not valid:
        return None
    count, path = max(valid, key=lambda item: item[0])
    return path, count


def _finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _load_series(path: Path) -> dict[tuple[str, int], list[tuple[float, float]]]:
    with closing(_readonly_connection(path)) as con:
        rows = con.execute(
            "SELECT market_id, cycle, ts_et, features_json "
            "FROM prediction_samples ORDER BY market_id, cycle, ts_et"
        ).fetchall()

    series: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for row in rows:
        try:
            features = json.loads(row["features_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(features, dict):
            continue
        distance = _finite_number(features.get("distance"))
        market_p_up = _finite_number(features.get("market_p_up"))
        if distance is None or market_p_up is None:
            continue
        try:
            key = (str(row["market_id"]), int(row["cycle"]))
        except (TypeError, ValueError, OverflowError):
            continue
        series.setdefault(key, []).append((distance, market_p_up))
    return series


def _build_differences(
    series: dict[tuple[str, int], list[tuple[float, float]]],
) -> tuple[dict[tuple[str, int], list[tuple[float, float]]], int, int, int]:
    differences: dict[tuple[str, int], list[tuple[float, float]]] = {}
    markets = stale_hits = stale_total = 0
    for key, values in series.items():
        if len(values) < 8:
            continue
        markets += 1
        sequence: list[tuple[float, float]] = []
        for previous, current in zip(values, values[1:]):
            distance_0, pm_0 = previous
            distance_1, pm_1 = current
            if not (0.06 < pm_0 < 0.94 and 0.06 < pm_1 < 0.94):
                continue
            btc_delta = distance_1 - distance_0
            pm_delta = pm_1 - pm_0
            sequence.append((btc_delta, pm_delta))
            if abs(btc_delta) > 2.0:
                stale_total += 1
                stale_hits += abs(pm_delta) < 1e-9
        if len(sequence) >= 6:
            differences[key] = sequence
    return differences, markets, stale_hits, stale_total


def _correlation_at_lag(
    differences: dict[tuple[str, int], list[tuple[float, float]]],
    lag: int,
) -> tuple[float | None, int]:
    btc_moves: list[float] = []
    pm_moves: list[float] = []
    for sequence in differences.values():
        for index, (btc_delta, _) in enumerate(sequence):
            shifted = index + lag
            if 0 <= shifted < len(sequence):
                btc_moves.append(btc_delta)
                pm_moves.append(sequence[shifted][1])
    if len(btc_moves) < 30:
        return None, len(btc_moves)

    btc_mean = sum(btc_moves) / len(btc_moves)
    pm_mean = sum(pm_moves) / len(pm_moves)
    btc_scale = math.sqrt(sum((value - btc_mean) ** 2 for value in btc_moves))
    pm_scale = math.sqrt(sum((value - pm_mean) ** 2 for value in pm_moves))
    if btc_scale == 0 or pm_scale == 0:
        return 0.0, len(btc_moves)
    covariance = sum(
        (btc_moves[index] - btc_mean) * (pm_moves[index] - pm_mean)
        for index in range(len(btc_moves))
    )
    return covariance / (btc_scale * pm_scale), len(btc_moves)


def run_probe(database: Path | None = None) -> int:
    selected = _select_database(database)
    if selected is None:
        target = str(database) if database else "quantum_prime_x*.db or backups/*.db"
        print(f"No readable database with prediction_samples found: {target}")
        return 1

    path, sample_count = selected
    try:
        series = _load_series(path)
    except sqlite3.Error as exc:
        print(f"Could not read prediction samples from {path}: {exc}")
        return 1
    differences, markets, stale_hits, stale_total = _build_differences(series)

    print(f"source: {path} ({sample_count} samples)")
    print(
        f"markets used: {markets}   "
        f"live-quote diff pairs: {sum(len(values) for values in differences.values())}"
    )
    print("\nCROSS-CORRELATION  corr( dBTC[t] , dPM[t+k] )")
    print("  k<0 = PM leads BTC | k=0 = move together | k>0 = BTC LEADS PM (edge)")
    print("  lag k (sec)   corr     n")

    scored: list[tuple[float, int]] = []
    for lag in range(-4, 5):
        correlation, count = _correlation_at_lag(differences, lag)
        if correlation is None:
            print(f"   {lag:+d}          (too few)")
            continue
        scored.append((correlation, lag))
        bar = "#" * int(abs(correlation) * 50)
        print(f"   {lag:+d}        {correlation:+.3f}  {count:6}  {bar}")

    if scored:
        correlation, lag = max(scored)
        print(f"\nPEAK correlation at lag k = {lag:+d} sec  (corr {correlation:+.3f})")
    else:
        print("\nPEAK correlation unavailable (too few live-quote differences)")

    print("\nSTALENESS CHECK (PM did NOT move on ticks where BTC moved > $2):")
    if stale_total:
        percent = stale_hits / stale_total * 100
        print(
            f"  {stale_hits}/{stale_total} = {percent:.0f}% of BTC moves "
            "saw NO PM reprice that second"
        )
    else:
        print("  unavailable (no qualifying BTC moves)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="specific database to inspect")
    args = parser.parse_args()
    return run_probe(args.db)


if __name__ == "__main__":
    raise SystemExit(main())
