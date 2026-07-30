"""Rolling official-outcome circuit breaker for promoted probability models."""
from __future__ import annotations

import bisect
import json
import math
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from config import DB_PATH, get_config
from decision_snapshot import (
    sample_quality_valid,
    snapshot_precedes_sample,
)
from probability_model import HORIZON_TARGET_SECONDS


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _brier(predictions: list[float], outcomes: list[int]) -> Optional[float]:
    if not predictions or len(predictions) != len(outcomes):
        return None
    return sum((p - y) ** 2 for p, y in zip(predictions, outcomes)) / len(predictions)


def _ece(predictions: list[float], outcomes: list[int],
         bins: int = 10) -> Optional[float]:
    if not predictions or len(predictions) != len(outcomes):
        return None
    total = len(predictions)
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            (p, y) for p, y in zip(predictions, outcomes)
            if low <= p < high or (index == bins - 1 and p == 1.0)
        ]
        if members:
            mean_p = sum(p for p, _ in members) / len(members)
            mean_y = sum(y for _, y in members) / len(members)
            error += len(members) / total * abs(mean_p - mean_y)
    return error


@dataclass(frozen=True)
class AccuracyGateResult:
    allowed: bool
    reason: str
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


class LiveAccuracyGuard:
    """Cache a rolling gate so prediction ticks never repeatedly scan SQLite."""

    def __init__(self, db_path: str | Path | None = None, cfg: Any = None,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        configured = os.getenv("QPX_DB_PATH", "").strip()
        self.db_path = str(db_path or configured or DB_PATH)
        self.cfg = cfg or get_config()
        self._monotonic = monotonic
        self._cached_key = ""
        self._cached_at = -math.inf
        self._cached: Optional[AccuracyGateResult] = None

    def check(self, model_run_id: str, *, force: bool = False,
              required_quality_limits: Any = None) -> AccuracyGateResult:
        learning = self.cfg.learning
        if not learning.runtime_guard_enabled:
            return AccuracyGateResult(
                True, "runtime accuracy guard disabled by configuration",
                {"enabled": False})
        run_id = str(model_run_id or "")
        if not run_id:
            return AccuracyGateResult(
                False, "runtime accuracy guard has no model run id",
                {"enabled": True, "markets": 0})
        try:
            limits_key = json.dumps(
                required_quality_limits, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError):
            limits_key = "<invalid>"
        key = f"{run_id}|{limits_key}"
        now = self._monotonic()
        ttl = max(1.0, float(learning.runtime_guard_cache_seconds))
        if (not force and self._cached is not None and key == self._cached_key
                and now - self._cached_at <= ttl):
            return self._cached
        result = self._evaluate(run_id, required_quality_limits)
        self._cached_key = key
        self._cached_at = now
        self._cached = result
        return result

    def _evaluate(self, model_run_id: str,
                  required_quality_limits: Any = None
                  ) -> AccuracyGateResult:
        learning = self.cfg.learning
        path = Path(self.db_path)
        if self.db_path != ":memory:" and not path.is_file():
            return AccuracyGateResult(
                False, "runtime accuracy database is missing",
                {"enabled": True, "markets": 0})
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            tables = {row["name"] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"shadow_predictions", "markets"}.issubset(tables):
                return AccuracyGateResult(
                    False, "runtime accuracy database schema is incomplete",
                    {"enabled": True, "markets": 0})
            market_rows = conn.execute("""
                SELECT m.market_id, MAX(m.expiry_et) AS expiry_et
                FROM shadow_predictions sp
                JOIN markets m ON m.market_id=sp.market_id
                WHERE sp.model_run_id=?
                  AND m.official_outcome IN ('UP','DOWN')
                  AND m.settle_source='OFFICIAL'
                GROUP BY m.market_id
                ORDER BY expiry_et DESC, m.market_id DESC
                LIMIT ?
            """, (model_run_id, int(learning.runtime_guard_window_markets))).fetchall()
            market_ids = [str(row["market_id"]) for row in market_rows]
            if not market_ids:
                return AccuracyGateResult(
                    False, "no recent official outcomes for the promoted model",
                    {"enabled": True, "markets": 0})
            rows = []
            for start in range(0, len(market_ids), 400):
                chunk = market_ids[start:start + 400]
                marks = ",".join("?" for _ in chunk)
                rows.extend(conn.execute(f"""
                    SELECT sp.*,m.official_outcome,m.expiry_et
                    FROM shadow_predictions sp
                    JOIN markets m ON m.market_id=sp.market_id
                    WHERE sp.model_run_id=? AND m.market_id IN ({marks})
                      AND m.official_outcome IN ('UP','DOWN')
                      AND m.settle_source='OFFICIAL'
                    ORDER BY m.expiry_et DESC,sp.seconds_remaining DESC,sp.id ASC
                """, (model_run_id, *chunk)).fetchall())
        except sqlite3.Error as exc:
            return AccuracyGateResult(
                False,
                f"runtime accuracy query failed: {type(exc).__name__}",
                {"enabled": True, "markets": 0})
        finally:
            try:
                conn.close()
            except (NameError, sqlite3.Error):
                pass

        quality_markets: set[str] = set()
        chosen: dict[tuple[str, str], dict[str, Any]] = {}
        valid_quality_rows = 0
        eligible_rows = 0
        for raw in rows:
            row = dict(raw)
            market_id = str(row.get("market_id") or "")
            horizon = str(row.get("horizon") or "")
            seconds = _finite(row.get("seconds_remaining"))
            if (not market_id or horizon not in HORIZON_TARGET_SECONDS
                    or seconds is None or seconds < 0.0):
                continue
            eligible_rows += 1
            try:
                payload = json.loads(row.get("features_json") or "{}")
            except (TypeError, ValueError):
                payload = {}
            quality = payload.get("sample_quality") if isinstance(payload, dict) else None
            if (not snapshot_precedes_sample(
                    payload.get("decision_books")
                    if isinstance(payload, dict) else None,
                    row.get("ts_et"))
                    or not sample_quality_valid(
                    quality,
                    features=(
                        payload.get("outcome")
                        if isinstance(payload, dict) else None),
                    books=(
                        payload.get("decision_books")
                        if isinstance(payload, dict) else None),
                    required_limits=required_quality_limits)):
                continue
            valid_quality_rows += 1
            outcome_features = (
                payload.get("outcome") if isinstance(payload, dict) else None)
            row["_outcome_features"] = (
                outcome_features if isinstance(outcome_features, dict) else {})
            quality_markets.add(market_id)
            key = (market_id, horizon)
            old = chosen.get(key)
            target = HORIZON_TARGET_SECONDS[horizon]
            old_seconds = _finite(old.get("seconds_remaining")) if old else None
            if (old is None or old_seconds is None
                    or abs(seconds - target) < abs(old_seconds - target)):
                chosen[key] = row

        candidate, market, outcomes = [], [], []
        scored_markets: set[str] = set()
        for row in chosen.values():
            p = _finite(row.get("p_up"))
            prior = _finite(row.get("market_p_up"))
            outcome = str(row.get("official_outcome") or "").upper()
            if (p is None or prior is None or not 0.0 <= p <= 1.0
                    or not 0.0 <= prior <= 1.0 or outcome not in {"UP", "DOWN"}):
                continue
            candidate.append(p)
            market.append(prior)
            outcomes.append(1 if outcome == "UP" else 0)
            scored_markets.add(str(row.get("market_id") or ""))
        scored_markets.discard("")

        total_markets = len(market_ids)
        valid_markets = len(quality_markets)
        quality_rate = valid_quality_rows / max(eligible_rows, 1)
        candidate_brier = _brier(candidate, outcomes)
        market_brier = _brier(market, outcomes)
        candidate_ece = _ece(candidate, outcomes)
        drift_payloads = [
            row.get("_outcome_features") or {} for row in chosen.values()
        ]
        drift = (
            self._feature_drift(model_run_id, drift_payloads)
            if learning.runtime_guard_drift_enabled else {
                "available": False, "reason": "runtime drift gate disabled"})
        metrics = {
            "enabled": True,
            "markets": total_markets,
            "quality_markets": valid_markets,
            "scored_markets": len(scored_markets),
            "quality_rate": quality_rate,
            "observed_rows": len(rows),
            "eligible_rows": eligible_rows,
            "quality_rows": valid_quality_rows,
            "rows": len(candidate),
            "candidate_brier": candidate_brier,
            "market_brier": market_brier,
            "candidate_ece": candidate_ece,
            "window_markets": int(learning.runtime_guard_window_markets),
            "feature_drift": drift,
        }
        failures = []
        if valid_markets < int(learning.runtime_guard_min_markets):
            failures.append(
                f"quality markets {valid_markets} < "
                f"{int(learning.runtime_guard_min_markets)}")
        if len(scored_markets) < int(learning.runtime_guard_min_markets):
            failures.append(
                f"scored markets {len(scored_markets)} < "
                f"{int(learning.runtime_guard_min_markets)}")
        if quality_rate + 1e-12 < float(learning.runtime_guard_min_quality_rate):
            failures.append(
                f"sample quality rate {quality_rate:.1%} < "
                f"{float(learning.runtime_guard_min_quality_rate):.1%}")
        if candidate_brier is None or market_brier is None:
            failures.append("rolling Brier score is unavailable")
        elif (candidate_brier >
              market_brier + float(learning.runtime_guard_max_brier_regression)):
            failures.append(
                f"candidate Brier {candidate_brier:.4f} exceeds market "
                f"{market_brier:.4f} plus tolerance")
        if candidate_ece is None:
            failures.append("rolling calibration error is unavailable")
        elif candidate_ece > float(learning.runtime_guard_max_ece):
            failures.append(
                f"candidate ECE {candidate_ece:.4f} exceeds "
                f"{float(learning.runtime_guard_max_ece):.4f}")
        if learning.runtime_guard_drift_enabled:
            max_psi = _finite(drift.get("max_psi"))
            max_missing = _finite(drift.get("max_missing"))
            if not drift.get("available"):
                failures.append(
                    "runtime feature-drift reference is unavailable")
            elif max_psi is None or max_psi > float(
                    learning.runtime_guard_max_psi):
                failures.append(
                    f"runtime feature PSI exceeds "
                    f"{float(learning.runtime_guard_max_psi):.3f}")
            if max_missing is None or max_missing > float(
                    learning.runtime_guard_max_missing):
                failures.append(
                    f"runtime feature missingness exceeds "
                    f"{float(learning.runtime_guard_max_missing):.1%}")
        return AccuracyGateResult(
            not failures,
            ("runtime accuracy gate passed" if not failures
             else "; ".join(failures)),
            metrics,
        )

    def _feature_drift(self, model_run_id: str,
                       payloads: list[dict[str, Any]]) -> dict[str, Any]:
        path = Path(self.cfg.learning.model_artifact)
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
            metadata = artifact.get("metadata") or {}
            reference = metadata.get("feature_reference")
        except (AttributeError, OSError, TypeError, ValueError):
            return {"available": False, "reason": "model drift reference unreadable"}
        if (str(metadata.get("model_run_id") or "") != model_run_id
                or not isinstance(reference, dict) or not reference
                or not payloads):
            return {"available": False, "reason": "model drift reference mismatch"}
        per_feature: dict[str, Any] = {}
        for name, raw_reference in reference.items():
            if not isinstance(raw_reference, dict):
                return {
                    "available": False,
                    "reason": f"invalid drift reference for {name}"}
            values = []
            for payload in payloads:
                value = _finite(payload.get(name))
                if value is not None:
                    values.append(value)
            missing = 1.0 - len(values) / len(payloads)
            try:
                edges = [float(value) for value in
                         raw_reference.get("bin_edges") or []]
                expected = [float(value) for value in
                            raw_reference.get("bin_proportions") or []]
            except (TypeError, ValueError, OverflowError):
                edges, expected = [], []
            if (not values or len(expected) != len(edges) + 1
                    or not expected
                    or any(not math.isfinite(value) for value in edges)
                    or any(not math.isfinite(value) or value < 0.0
                           for value in expected)
                    or any(left >= right for left, right in
                           zip(edges, edges[1:]))
                    or sum(expected) <= 0.0):
                per_feature[str(name)] = {
                    "missing": missing, "psi": math.inf}
                continue
            total = sum(expected)
            expected = [value / total for value in expected]
            counts = [0] * len(expected)
            for value in values:
                counts[bisect.bisect_right(edges, value)] += 1
            psi = 0.0
            for count, expected_share in zip(counts, expected):
                actual = max(count / len(values), 1e-6)
                baseline = max(expected_share, 1e-6)
                psi += (actual - baseline) * math.log(actual / baseline)
            per_feature[str(name)] = {"missing": missing, "psi": psi}
        psi_values = [
            _finite(item.get("psi")) for item in per_feature.values()
        ]
        available = bool(per_feature) and all(
            value is not None for value in psi_values)
        return {
            "available": available,
            "rows": len(payloads),
            "max_psi": (
                max(value for value in psi_values if value is not None)
                if available else math.inf),
            "max_missing": max(
                (float(item.get("missing", 1.0))
                 for item in per_feature.values()), default=1.0),
            "features_psi_over_limit": sorted(
                name for name, item in per_feature.items()
                if float(item.get("psi", math.inf))
                > float(self.cfg.learning.runtime_guard_max_psi)),
        }


__all__ = ["AccuracyGateResult", "LiveAccuracyGuard"]
