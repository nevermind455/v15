"""
horizon_brier.py — Is the model actually better than the crowd, and WHEN?

The early-entry question cannot be settled by PnL: a simulated venue can hand
you any answer you like.  It can be settled by calibration against a benchmark
that is always available and never fitted — the Polymarket price itself.

For every recorded decision this joins `prediction_samples` to the OFFICIAL
settlement of its market, buckets it by the same `horizon_bucket()` production
uses, and scores two forecasters over identical rows:

    model   p_up   (what the bot believed)
    market  market_p_up   (what the crowd believed, at the same instant)

Brier score is mean squared error of a probability forecast: lower is better,
0.25 is a coin flip.  The number that decides early entry is the SKILL SCORE:

    skill = 1 - brier_model / brier_market

    skill > 0  -> the model beat the crowd in that bucket. Entering there is
                  justified: you are being paid for information the price does
                  not yet contain.
    skill <= 0 -> the model was no better than the price it was paying. Any
                  profit in that bucket is spread capture or luck, and early
                  entry there is a donation.

The bucket to look at is 300_180: the production planned entry (280s) lives in
it.  If skill is negative at 300_180 but positive later, the countdown is the
problem, not the model.

Reads the active-mode DB (BOT_MODE) unless --db is given.

    python horizon_brier.py
    python horizon_brier.py --min-samples 50 --synchronized-only
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from typing import Any

from probability_model import horizon_bucket

# Bucket display order, earliest decision first.
ORDER = ["300_180", "180_120", "120_60", "60_30", "30_15", "abstain"]
OFFICIAL_HINTS = ("OFFICIAL", "POLYMARKET", "RESOLVED", "GAMMA", "CLOB")


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _is_official(source: Any) -> bool:
    text = str(source or "").upper()
    return any(hint in text for hint in OFFICIAL_HINTS)


def _brier(pairs: list[tuple[float, int]]) -> float:
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def _ece(pairs: list[tuple[float, int]], bins: int = 10) -> float:
    """Expected calibration error: mean |confidence - accuracy| across bins."""
    buckets: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for p, y in pairs:
        buckets[min(bins - 1, int(p * bins))].append((p, y))
    total = 0.0
    for part in buckets.values():
        mean_p = sum(p for p, _ in part) / len(part)
        rate = sum(y for _, y in part) / len(part)
        total += len(part) * abs(mean_p - rate)
    return total / len(pairs)


def collect(db_path: str, *, synchronized_only: bool,
            include_unofficial: bool) -> tuple[dict, dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    outcomes: dict[str, int] = {}
    sources: dict[str, int] = defaultdict(int)
    for row in conn.execute(
            "SELECT market_id, official_outcome, source FROM settlements"):
        sources[str(row["source"])] += 1
        if not include_unofficial and not _is_official(row["source"]):
            continue
        label = str(row["official_outcome"] or "").upper()
        if label in ("UP", "DOWN"):
            outcomes[row["market_id"]] = 1 if label == "UP" else 0

    buckets: dict[str, dict[str, list]] = defaultdict(
        lambda: {"model": [], "market": []})
    for row in conn.execute(
            "SELECT market_id, seconds_remaining, p_up, features_json "
            "FROM prediction_samples"):
        label = outcomes.get(row["market_id"])
        if label is None:
            continue
        seconds = _finite(row["seconds_remaining"])
        model_p = _finite(row["p_up"])
        if seconds is None or model_p is None:
            continue
        try:
            payload = json.loads(row["features_json"] or "{}")
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        if synchronized_only:
            quality = payload.get("sample_quality")
            if not (isinstance(quality, dict) and quality.get("valid") is True):
                continue
        market_p = _finite(payload.get("market_p_up"))
        if market_p is None:
            continue
        # horizon_bucket() returns None below the abstention floor; production
        # never trades there, but the rows are still worth scoring.
        name = horizon_bucket(seconds) or "abstain"
        buckets[name]["model"].append((model_p, label))
        buckets[name]["market"].append((market_p, label))
    conn.close()
    return buckets, dict(sources)


def report(buckets: dict, min_samples: int) -> None:
    header = (f"{'horizon':<10}{'n':>6}{'model':>9}{'market':>9}"
              f"{'skill':>9}{'ECE':>8}{'pred':>7}{'real':>7}  verdict")
    print(header)
    print("-" * len(header))

    names = [n for n in ORDER if n in buckets]
    names += sorted(n for n in buckets if n not in ORDER)
    verdicts: dict[str, float] = {}

    for name in names:
        model = buckets[name]["model"]
        market = buckets[name]["market"]
        n = len(model)
        if n == 0:
            continue
        bm, bk = _brier(model), _brier(market)
        skill = 1.0 - bm / bk if bk > 0 else float("nan")
        pred = sum(p for p, _ in model) / n
        real = sum(y for _, y in model) / n
        if n < min_samples:
            verdict = f"thin (<{min_samples})"
        elif not math.isfinite(skill):
            verdict = "no benchmark"
        elif skill > 0.02:
            verdict = "BEATS the crowd"
            verdicts[name] = skill
        elif skill > -0.02:
            verdict = "no better than price"
        else:
            verdict = "WORSE than price"
        if n >= min_samples and math.isfinite(skill):
            verdicts.setdefault(name, skill)
        print(f"{name:<10}{n:>6}{bm:>9.4f}{bk:>9.4f}{skill:>+9.3f}"
              f"{_ece(model):>8.4f}{pred:>7.3f}{real:>7.3f}  {verdict}")

    print()
    early = verdicts.get("300_180")
    if early is None:
        print("VERDICT: not enough settled 300_180 samples to judge early entry.")
        print("         Capture more PAPER data before changing the countdown.")
        return
    if early > 0.02:
        print(f"VERDICT: at 300_180 the model beats the market prior "
              f"(skill {early:+.3f}).")
        print("         Early entry is carrying real information. Keep 280s.")
    elif early > -0.02:
        print(f"VERDICT: at 300_180 the model matches the prior "
              f"(skill {early:+.3f}) — it is paying fair value.")
        print("         Expect roughly -fees from this horizon. Entering early")
        print("         is not adding edge; it is not destroying it either.")
    else:
        print(f"VERDICT: at 300_180 the model is WORSE than the prior "
              f"(skill {early:+.3f}).")
        print("         Early entry is losing money to the price it pays.")
        later = {k: v for k, v in verdicts.items() if k != "300_180" and v > 0.02}
        if later:
            best = max(later, key=later.get)
            print(f"         {best} shows skill {later[best]:+.3f} — the")
            print("         countdown is the problem, not the model.")


def main() -> None:
    from config import DB_PATH

    parser = argparse.ArgumentParser(
        description="Score model vs Polymarket prior by decision horizon")
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--min-samples", type=int, default=30,
                        help="rows needed before a bucket gets a verdict")
    parser.add_argument("--synchronized-only", action="store_true",
                        help="only V15-synchronized samples (what production trades)")
    parser.add_argument("--include-unofficial", action="store_true",
                        help="audit only: accept non-official settlements")
    args = parser.parse_args()

    buckets, sources = collect(
        args.db, synchronized_only=args.synchronized_only,
        include_unofficial=args.include_unofficial)

    print(f"database: {args.db}")
    print(f"settlement sources: {sources or 'none'}")
    if not buckets:
        print()
        print("No scorable rows. Every sample needs an OFFICIAL settlement for")
        print("its market and a recorded market_p_up. If this DB is synthetic,")
        print("re-run with --include-unofficial to smoke-test the tool itself.")
        return
    print()
    report(buckets, args.min_samples)


if __name__ == "__main__":
    main()
