"""
historical_dataset.py — Point-in-time dataset for the QUANTUM PRIME X backtester.

The walk-forward engine must train/calibrate/test on REAL, point-in-time-correct
data only — never fabricated outcomes. This module assembles per-market records
from the local DB and (optionally) enriches them with data that is backfillable
from public Polymarket APIs.

Data provenance (what is real vs. modelled):
  * outcome, price_to_beat, decision features, implied prob AT DECISION TIME
        -> recorded live in the `markets` / `predictions` tables. Point-in-time
           correct: every field was known before the outcome existed.
  * implied-probability PATH over a market's life
        -> backfillable from CLOB `prices-history` (best-effort, network).
  * order-book DEPTH / spread over time
        -> NOT backfillable from any public API; only the live snapshots in
           `book_snapshots` (see scheduler._book_sampler) exist. Absent that,
           the execution model falls back to parametric assumptions.

Only OFFICIAL settlements are loaded — legacy SIM / TEST rows are quarantined
(markets.settle_source) so nothing here is a coin-flip on a real market.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Optional

from database import get_db
from logger import get_logger

log = get_logger("system")

# the eight engine signals the fitted model uses (mirrors quant_department._SIGNAL_KEYS)
SIGNAL_KEYS = ("order_flow", "trade_flow", "momentum", "volatility",
               "rsi", "macd", "pm_flow", "cross_exchange")


def _finite_float(value) -> float | None:
    """Return a real finite number, rejecting booleans and malformed JSON data."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _probability(value) -> float | None:
    number = _finite_float(value)
    return number if number is not None and 0.0 <= number <= 1.0 else None


@dataclass
class MarketRecord:
    """One resolved market, as known at decision time + its realized outcome."""
    market_id: str
    event_id: str
    expiry_et: str
    price_to_beat: float
    outcome_up: int                 # 1 if official outcome was UP else 0
    decision_ts_et: Optional[str] = None
    # decision-time inputs (point-in-time; logged before the outcome existed)
    signals: dict = field(default_factory=dict)     # the 8 engine scores
    bridge_p: Optional[float] = None
    market_p_up: Optional[float] = None             # implied P(UP) at decision time
    p_raw: Optional[float] = None
    p_up: Optional[float] = None                    # model's calibrated P(UP)
    confidence: Optional[float] = None
    sigma: Optional[float] = None                   # realized per-second vol
    distance: Optional[float] = None
    seconds_remaining: Optional[float] = None
    regime: Optional[str] = None
    # enrichment (filled lazily / when available)
    implied_path: list = field(default_factory=list)     # [(epoch, price)] UP-token mid
    up_token_id: Optional[str] = None
    down_token_id: Optional[str] = None

    @property
    def has_full_features(self) -> bool:
        """True only if every model input was logged — required to fit the
        signal model or simulate a trade with a real entry price."""
        signal_values = [_finite_float(self.signals.get(key)) for key in SIGNAL_KEYS]
        return (all(value is not None and -1.0 <= value <= 1.0
                    for value in signal_values)
                and _probability(self.bridge_p) is not None
                and _probability(self.market_p_up) is not None)


def load_records(official_only: bool = True,
                 require_features: bool = False) -> list[MarketRecord]:
    """Chronological (by expiry) list of resolved markets joined to their logged
    decision. `require_features` keeps only fully-logged rows (the trainable set).
    """
    db = get_db()
    sql = (
        "SELECT m.market_id, m.event_id, m.expiry_et, m.price_to_beat, "
        "       m.official_outcome, m.up_token_id, m.down_token_id, "
        "       p.ts_et AS decision_ts_et, p.features_json AS fj "
        "FROM markets m LEFT JOIN predictions p ON p.id = ("
        "  SELECT MAX(p2.id) FROM predictions p2 "
        "  WHERE p2.market_id = m.market_id) "
        "WHERE m.phase = 'SETTLED' AND m.official_outcome IN ('UP','DOWN') "
        "AND (? = 0 OR m.settle_source = 'OFFICIAL') ORDER BY m.expiry_et ASC")
    out: list[MarketRecord] = []
    for r in db.query(sql, (int(official_only),)):
        feats = {}
        if r["fj"]:
            try:
                feats = json.loads(r["fj"])
            except (ValueError, TypeError):
                feats = {}
        signals = {
            key: number
            for key in SIGNAL_KEYS
            if (number := _finite_float(feats.get(key))) is not None
            and -1.0 <= number <= 1.0
        }
        rec = MarketRecord(
            market_id=r["market_id"], event_id=r["event_id"] or "",
            expiry_et=r["expiry_et"] or "", decision_ts_et=r["decision_ts_et"],
            price_to_beat=_finite_float(r["price_to_beat"]) or 0.0,
            outcome_up=1 if r["official_outcome"] == "UP" else 0,
            signals=signals,
            bridge_p=_probability(feats.get("bridge_p")),
            market_p_up=_probability(feats.get("market_p_up")),
            p_raw=_probability(feats.get("p_raw")),
            p_up=_probability(feats.get("p_up")),
            confidence=_probability(feats.get("confidence")),
            sigma=(value if (value := _finite_float(feats.get("sigma"))) is not None
                   and value >= 0.0 else None),
            distance=_finite_float(feats.get("distance")),
            seconds_remaining=(
                value if (value := _finite_float(feats.get("seconds_remaining"))) is not None
                and value >= 0.0 else None),
            regime=(str(feats["regime"]) if feats.get("regime") is not None else None),
            up_token_id=r["up_token_id"], down_token_id=r["down_token_id"],
        )
        if require_features and not rec.has_full_features:
            continue
        out.append(rec)
    return out


def load_book_snapshots(market_id: str) -> list[dict]:
    """Real recorded order-book snapshots for a market (empty if none collected)."""
    rows = get_db().query(
        "SELECT * FROM book_snapshots WHERE market_id = ? ORDER BY ts_epoch ASC",
        (market_id,))
    return [dict(r) for r in rows]


def summary() -> dict:
    """Quick coverage report: how much REAL trainable data actually exists."""
    db = get_db()
    n_official = db.query(
        "SELECT COUNT(*) c FROM markets WHERE phase='SETTLED' "
        "AND settle_source='OFFICIAL' AND official_outcome IN ('UP','DOWN')")[0]["c"]
    full = sum(1 for r in load_records(require_features=True))
    snaps = db.query("SELECT COUNT(*) c FROM book_snapshots")[0]["c"]
    snap_markets = db.query("SELECT COUNT(DISTINCT market_id) c FROM book_snapshots")[0]["c"]
    return {"official_settled": int(n_official), "fully_logged": full,
            "book_snapshots": int(snaps), "markets_with_books": int(snap_markets)}


if __name__ == "__main__":
    s = summary()
    print("Historical dataset coverage:")
    print(f"  OFFICIAL settled markets   : {s['official_settled']}")
    print(f"  fully-logged (trainable)   : {s['fully_logged']}")
    print(f"  order-book snapshots        : {s['book_snapshots']} "
          f"across {s['markets_with_books']} markets")
    recs = load_records(require_features=True)
    if recs:
        up = sum(r.outcome_up for r in recs)
        print(f"  outcome balance            : {up} UP / {len(recs) - up} DOWN")
