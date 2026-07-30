"""Shadow-model performance, drift and explicit live promotion controls."""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH, get_config
from decision_snapshot import (
    quality_contract_limits,
    sample_quality_valid,
    snapshot_precedes_sample,
)
from execution_model_v2 import ExecutionModelV2
from probability_model import (
    FEATURE_VERSION,
    HORIZON_TARGET_SECONDS,
    SCHEMA_VERSION,
    ProbabilityModel,
)
from trading_costs import fee_usd
from walkforward_v2 import (bootstrap_mean_interval, brier, calibration_error,
                            log_loss)


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _row_has_valid_quality(
        row: dict[str, Any], required_limits: Any = None) -> bool:
    try:
        payload = json.loads(row.get("features_json") or "{}")
    except (TypeError, ValueError, AttributeError):
        return False
    return bool(
        isinstance(payload, dict)
        and snapshot_precedes_sample(
            payload.get("decision_books"), row.get("ts_et"))
        and sample_quality_valid(
            payload.get("sample_quality"),
            features=payload.get("outcome"),
            books=payload.get("decision_books"),
            required_limits=required_limits))


def _valid_quality_contract(metadata: Any) -> bool:
    return quality_contract_limits(metadata) is not None


class ModelMonitor:
    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = str(db_path)
        self.cfg = get_config()

    def report(self) -> dict[str, Any]:
        identity = self._candidate_identity()
        model_run_id = identity.get("model_run_id", "")
        created_utc = identity.get("created_utc", "")
        if self.db_path != ":memory:" and not Path(self.db_path).is_file():
            return self._empty_report(identity, "monitor database missing")
        try:
            conn = sqlite3.connect(self.db_path)
        except sqlite3.Error as exc:
            return self._empty_report(
                identity, f"monitor database unavailable: {type(exc).__name__}")
        conn.row_factory = sqlite3.Row
        try:
            tables = {row["name"] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            required = {"shadow_predictions", "markets", "event_batches",
                        "model_validation_runs"}
            if not required.issubset(tables):
                missing = ", ".join(sorted(required - tables))
                return self._empty_report(
                    identity, f"monitor database schema missing: {missing}")
            rows = conn.execute("""
                SELECT sp.*,m.official_outcome,m.settle_source,m.taker_fee_rate,
                       m.fees_enabled,m.expiry_et
                FROM shadow_predictions sp JOIN markets m ON m.market_id=sp.market_id
                WHERE m.official_outcome IN ('UP','DOWN')
                  AND m.settle_source='OFFICIAL'
                  AND sp.model_run_id=?
                ORDER BY m.expiry_et ASC,sp.seconds_remaining DESC,sp.id ASC
            """, (model_run_id,)).fetchall() if model_run_id else []
            batch_columns = {row["name"] for row in conn.execute(
                "PRAGMA table_info(event_batches)")}
            drop_tracking_complete = "dropped_delta" in batch_columns
            if created_utc and drop_tracking_complete:
                batch = conn.execute(
                    "SELECT COALESCE(SUM(dropped_delta),0) AS dropped,"
                    "COALESCE(SUM(event_count),0) AS events FROM event_batches "
                    "WHERE julianday(ts_et) >= julianday(?)",
                    (created_utc,)).fetchone()
            else:
                batch = None
            validation = conn.execute(
                "SELECT status, artifact_path FROM model_validation_runs "
                "WHERE model_run_id=? ORDER BY id DESC LIMIT 1",
                (model_run_id,)).fetchone() if model_run_id else None
        except sqlite3.Error as exc:
            return self._empty_report(
                identity, f"monitor database query failed: {type(exc).__name__}")
        finally:
            conn.close()
        all_rows = [dict(row) for row in rows]
        quality_contract = bool(
            identity.get("feature_version") == FEATURE_VERSION
            and _safe_int(identity.get("schema_version")) == SCHEMA_VERSION
            and identity.get("quality_contract_valid") is True)
        synchronized_rows = [
            row for row in all_rows
            if _row_has_valid_quality(
                row, identity.get("quality_limits"))
        ]
        # Legacy/test reports remain inspectable, but only a current V15 artifact
        # can pass promotion because promotion_check requires this contract.
        quality_rows = synchronized_rows if quality_contract else all_rows
        all_markets = {str(row.get("market_id") or "") for row in all_rows}
        quality_markets = {
            str(row.get("market_id") or "") for row in synchronized_rows
        }
        all_markets.discard("")
        quality_markets.discard("")
        selected = []
        for row in self._one_per_market_horizon(quality_rows):
            candidate_p = _finite_float(row.get("p_up"))
            market_p = _finite_float(row.get("market_p_up"))
            if (candidate_p is None or market_p is None
                    or not 0.0 <= candidate_p <= 1.0
                    or not 0.0 <= market_p <= 1.0):
                continue
            selected.append({**row, "_candidate_p": candidate_p,
                             "_market_p": market_p})
        outcomes = [1 if row["official_outcome"] == "UP" else 0 for row in selected]
        candidate = [row["_candidate_p"] for row in selected]
        market = [row["_market_p"] for row in selected]
        returns = self._shadow_returns(quality_rows)
        mean_ret, low_ret, high_ret = bootstrap_mean_interval(returns, 1000)
        horizons = {}
        for horizon in ("300_180", "180_120", "120_60", "60_30", "30_15"):
            subset = [row for row in selected if row.get("horizon") == horizon]
            actionable_markets = {
                row["market_id"] for row in quality_rows
                if row.get("horizon") == horizon
                and _safe_int(row.get("actionable")) == 1
            }
            hy = [1 if row["official_outcome"] == "UP" else 0 for row in subset]
            hp = [row["_candidate_p"] for row in subset]
            horizons[horizon] = {
                "markets": len({row["market_id"] for row in subset}),
                "brier": brier(hp, hy), "ece": calibration_error(hp, hy),
                "actionable": len(actionable_markets),
            }
        validation_audit_passed = False
        if validation and str(validation["status"]).upper() == "PASSED":
            try:
                validation_audit_passed = (
                    Path(str(validation["artifact_path"])).resolve()
                    == Path(self.cfg.learning.model_artifact).resolve())
            except (OSError, TypeError, ValueError):
                validation_audit_passed = False
        result = {
            "model_version": identity.get("model_version", ""),
            "model_run_id": model_run_id,
            "candidate_created_utc": created_utc,
            "rows": len(selected),
            "markets": len({row["market_id"] for row in selected}),
            "observed_markets": len(all_markets),
            "quality_markets": (
                len(quality_markets) if quality_contract else len(all_markets)),
            "sample_quality_rate": (
                len(synchronized_rows) / len(all_rows)
                if quality_contract and all_rows else
                (1.0 if all_rows else 0.0)),
            "quality_contract_enforced": quality_contract,
            "candidate_brier": brier(candidate, outcomes),
            "market_brier": brier(market, outcomes),
            "candidate_logloss": log_loss(candidate, outcomes),
            "market_logloss": log_loss(market, outcomes),
            "candidate_ece": calibration_error(candidate, outcomes),
            "market_ece": calibration_error(market, outcomes),
            "actionable_markets": len(returns),
            "net_return_mean": mean_ret, "net_return_ci95_low": low_ret,
            "net_return_ci95_high": high_ret,
            "events_recorded": _safe_int(batch["events"] if batch else 0),
            "events_dropped": _safe_int(batch["dropped"] if batch else 0),
            "drop_tracking_complete": drop_tracking_complete,
            "validation_audit_passed": validation_audit_passed,
            "horizons": horizons,
        }
        # Training references contain one fixed row per market/horizon. Drift
        # must use the same sampling distribution, not every correlated tick.
        result["feature_drift"] = self._feature_drift(selected[-2000:])
        return result

    @staticmethod
    def _empty_report(identity: dict[str, Any], reason: str) -> dict[str, Any]:
        horizons = {
            name: {"markets": 0, "brier": math.nan,
                   "ece": math.nan, "actionable": 0}
            for name in HORIZON_TARGET_SECONDS
        }
        return {
            "model_version": identity.get("model_version", ""),
            "model_run_id": identity.get("model_run_id", ""),
            "candidate_created_utc": identity.get("created_utc", ""),
            "rows": 0, "markets": 0, "observed_markets": 0,
            "quality_markets": 0, "sample_quality_rate": 0.0,
            "quality_contract_enforced": False,
            "candidate_brier": math.nan, "market_brier": math.nan,
            "candidate_logloss": math.nan, "market_logloss": math.nan,
            "candidate_ece": math.nan, "market_ece": math.nan,
            "actionable_markets": 0,
            "net_return_mean": math.nan, "net_return_ci95_low": math.nan,
            "net_return_ci95_high": math.nan,
            "events_recorded": 0, "events_dropped": 0,
            "drop_tracking_complete": False,
            "validation_audit_passed": False,
            "horizons": horizons,
            "feature_drift": {"available": False, "reason": reason},
            "error": reason,
        }

    def _candidate_identity(self) -> dict[str, Any]:
        path = Path(self.cfg.learning.model_artifact)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            metadata = payload.get("metadata") or {}
        except (AttributeError, OSError, TypeError, ValueError):
            return {}
        return {
            "model_version": str(metadata.get("model_version") or ""),
            "model_run_id": str(metadata.get("model_run_id") or ""),
            "created_utc": str(metadata.get("created_utc") or ""),
            "schema_version": payload.get("schema_version"),
            "feature_version": str(payload.get("feature_version") or ""),
            "quality_contract_valid": _valid_quality_contract(metadata),
            "quality_limits": (
                (metadata.get("quality_contract") or {}).get("limits")
                if isinstance(metadata.get("quality_contract"), dict)
                else None),
        }

    def _feature_drift(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        path = Path(self.cfg.learning.model_artifact)
        if not path.exists():
            return {"available": False, "reason": "model artifact missing"}
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
            reference = (artifact.get("metadata") or {}).get("feature_reference") or {}
        except (AttributeError, TypeError, ValueError, OSError):
            return {"available": False, "reason": "model artifact unreadable"}
        if not isinstance(reference, dict):
            return {"available": False, "reason": "invalid feature-drift reference"}
        payloads = []
        for row in rows:
            try:
                decoded = json.loads(row.get("features_json") or "{}")
                payload = decoded.get("outcome") if isinstance(decoded, dict) else None
                payloads.append(payload if isinstance(payload, dict) else {})
            except (TypeError, ValueError, AttributeError):
                payloads.append({})
        per_feature = {}
        for name, ref in reference.items():
            if not isinstance(ref, dict):
                per_feature[name] = {
                    "missing": 1.0, "psi": math.inf,
                    "reason": "invalid drift reference"}
                continue
            values = []
            for payload in payloads:
                value = _finite_float(payload.get(name))
                if value is not None:
                    values.append(value)
            missing = 1.0 - len(values) / max(len(payloads), 1)
            if not values:
                per_feature[name] = {"missing": missing, "psi": math.inf}
                continue
            mean = sum(values) / len(values)
            ref_mean = _finite_float(ref.get("mean"))
            ref_std = _finite_float(ref.get("std"))
            shift = (math.inf if ref_mean is None or ref_std is None or ref_std < 0.0
                     else abs(mean - ref_mean) / max(ref_std, 1e-9))
            try:
                edges = [float(value) for value in ref.get("bin_edges") or []]
                expected_bins = [float(value) for value in
                                 ref.get("bin_proportions") or []]
            except (TypeError, ValueError, OverflowError):
                edges, expected_bins = [], []
            if (len(expected_bins) != len(edges) + 1
                    or not expected_bins
                    or any(not math.isfinite(value) for value in edges)
                    or any(not math.isfinite(value) or value < 0.0
                           for value in expected_bins)
                    or any(left >= right for left, right in zip(edges, edges[1:]))
                    or sum(expected_bins) <= 0.0):
                per_feature[name] = {
                    "missing": missing, "mean_shift_sd": shift,
                    "psi": math.inf, "reason": "invalid/legacy drift reference"}
                continue
            expected_total = sum(expected_bins)
            expected_bins = [value / expected_total for value in expected_bins]
            counts = [0] * len(expected_bins)
            for value in values:
                counts[bisect.bisect_right(edges, value)] += 1
            psi = 0.0
            for count, expected in zip(counts, expected_bins):
                actual = max(count / len(values), 1e-6)
                expected = max(expected, 1e-6)
                psi += (actual - expected) * math.log(actual / expected)
            per_feature[name] = {"missing": missing, "mean_shift_sd": shift, "psi": psi}
        finite_psi = [item["psi"] for item in per_feature.values()
                      if math.isfinite(float(item.get("psi", math.inf)))]
        all_psi_finite = bool(per_feature) and len(finite_psi) == len(per_feature)
        return {
            "available": bool(per_feature), "rows": len(payloads),
            "max_psi": (max(finite_psi) if all_psi_finite else math.inf),
            "features_psi_over_0_25": sorted(
                name for name, item in per_feature.items()
                if float(item.get("psi", math.inf)) > 0.25),
            "max_missing": max((float(item.get("missing", 1.0))
                                for item in per_feature.values()), default=1.0),
            "per_feature": per_feature,
        }

    @staticmethod
    def _one_per_market_horizon(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        chosen = {}
        for row in rows:
            horizon = row.get("horizon")
            if horizon not in HORIZON_TARGET_SECONDS:
                continue
            seconds = _finite_float(row.get("seconds_remaining"))
            market_id = str(row.get("market_id") or "")
            if seconds is None or seconds < 0.0 or not market_id:
                continue
            key = (market_id, horizon)
            old = chosen.get(key)
            target = HORIZON_TARGET_SECONDS[horizon]
            old_seconds = (_finite_float(old.get("seconds_remaining"))
                           if old is not None else None)
            if (old is None or old_seconds is None
                    or abs(seconds - target) < abs(old_seconds - target)):
                chosen[key] = row
        return list(chosen.values())

    @staticmethod
    def _shadow_returns(rows: list[dict[str, Any]]) -> dict[str, float]:
        grouped: dict[str, float] = {}
        notional = 25.0
        for row in sorted(rows, key=lambda item: (
                str(item.get("ts_et") or ""), _safe_int(item.get("id")))):
            if _safe_int(row.get("actionable")) != 1:
                continue
            market_id = str(row.get("market_id") or "")
            if not market_id or market_id in grouped:
                continue
            price = _finite_float(row.get("executable_price"))
            if price is None or not 0 < price < 1:
                continue
            side = str(row.get("side") or "").upper()
            outcome = str(row.get("official_outcome") or "").upper()
            if side not in {"UP", "DOWN"} or outcome not in {"UP", "DOWN"}:
                continue
            win = side == outcome
            shares = notional / price
            rate = (_finite_float(row.get("taker_fee_rate"))
                    if _safe_int(row.get("fees_enabled")) else 0.0)
            if rate is None or rate < 0.0:
                continue
            pnl = shares * (1.0 if win else 0.0) - notional - fee_usd(shares, price, rate)
            grouped[market_id] = pnl / notional
        return grouped

    def promotion_check(self) -> tuple[bool, list[str], dict[str, Any]]:
        report = self.report()
        failures = []
        minimum = self.cfg.learning.shadow_min_predictions
        if report.get("error"):
            failures.append(str(report["error"]))
        if not report.get("model_run_id"):
            failures.append("candidate artifact has no unique model_run_id")
        if not report.get("quality_contract_enforced"):
            failures.append("candidate artifact lacks the V15 synchronized quality contract")
        if report["markets"] < minimum:
            failures.append(f"shadow markets {report['markets']} < {minimum}")
        quality_rate = _finite_float(report.get("sample_quality_rate"))
        if (quality_rate is None
                or quality_rate < self.cfg.learning.runtime_guard_min_quality_rate):
            failures.append(
                "synchronized shadow sample quality rate is below "
                f"{self.cfg.learning.runtime_guard_min_quality_rate:.0%}")
        candidate_brier = _finite_float(report.get("candidate_brier"))
        market_brier = _finite_float(report.get("market_brier"))
        if (candidate_brier is None or market_brier is None
                or candidate_brier >= market_brier):
            failures.append("shadow candidate does not beat market Brier")
        candidate_logloss = _finite_float(report.get("candidate_logloss"))
        market_logloss = _finite_float(report.get("market_logloss"))
        if (candidate_logloss is None or market_logloss is None
                or candidate_logloss >= market_logloss):
            failures.append("shadow candidate does not beat market log loss")
        candidate_ece = _finite_float(report.get("candidate_ece"))
        market_ece = _finite_float(report.get("market_ece"))
        if (candidate_ece is None or market_ece is None
                or candidate_ece > market_ece + 0.01):
            failures.append("shadow calibration is materially worse than market")
        if report["actionable_markets"] < max(100, minimum // 3):
            failures.append("too few actionable shadow markets")
        low = _finite_float(report.get("net_return_ci95_low"))
        if low is None or low <= 0:
            failures.append("shadow net-return 95% lower bound is not positive")
        if report["events_dropped"] > 0:
            failures.append("event recorder dropped data; fix collection capacity first")
        if not report.get("drop_tracking_complete"):
            failures.append("event recorder drop-delta schema unavailable; restart after migration")
        if not report.get("validation_audit_passed"):
            failures.append("paired validation audit is missing or failed for this model run")
        drift = report.get("feature_drift") or {}
        if not drift.get("available"):
            failures.append("feature-drift reference unavailable")
        elif (_finite_float(drift.get("max_psi")) is None
              or float(drift["max_psi"]) > 0.25):
            failures.append("feature drift PSI exceeds 0.25")
        max_missing = _finite_float(drift.get("max_missing"))
        if max_missing is None or max_missing > 0.20:
            failures.append("live feature missingness exceeds 20%")
        return not failures, failures, report

    def promote_live(self, confirmation: str) -> dict[str, Any]:
        probability_path = Path(self.cfg.learning.model_artifact)
        execution_path = Path(self.cfg.learning.execution_artifact)
        probability = json.loads(probability_path.read_text(encoding="utf-8"))
        execution = json.loads(execution_path.read_text(encoding="utf-8"))
        version = str((probability.get("metadata") or {}).get("model_version") or "")
        model_run_id = str((probability.get("metadata") or {}).get("model_run_id") or "")
        execution_run_id = str((execution.get("metadata") or {}).get("model_run_id") or "")
        if not model_run_id or model_run_id != execution_run_id:
            raise RuntimeError("outcome/execution artifacts are not from one training run")
        if confirmation != model_run_id:
            raise ValueError(
                f"confirmation must exactly equal model run id: {model_run_id}")
        if (probability.get("metadata") or {}).get("validated") is not True:
            raise RuntimeError("probability artifact did not pass walk-forward validation")
        if (execution.get("metadata") or {}).get("validated") is not True:
            raise RuntimeError("execution artifact did not pass holdout validation")
        probability_loader = ProbabilityModel(probability_path)
        execution_loader = ExecutionModelV2(execution_path)
        if not probability_loader.validated:
            raise RuntimeError(
                "probability artifact structure/parameters failed validation: "
                + probability_loader.error)
        if not execution_loader.validated:
            raise RuntimeError(
                "execution artifact structure/parameters failed validation: "
                + execution_loader.error)
        allowed, failures, report = self.promotion_check()
        if not allowed:
            raise RuntimeError("promotion blocked: " + "; ".join(failures))
        promoted_at = datetime.now(timezone.utc).isoformat()
        promotion_id = uuid.uuid4().hex
        probability["metadata"]["live_approved"] = True
        probability["metadata"]["promoted_utc"] = promoted_at
        probability["metadata"]["promotion_id"] = promotion_id
        probability["metadata"]["shadow_report_at_promotion"] = report
        execution["metadata"]["live_approved"] = True
        execution["metadata"]["promoted_utc"] = promoted_at
        execution["metadata"]["promotion_id"] = promotion_id
        probability_original = probability_path.read_text(encoding="utf-8")
        execution_original = execution_path.read_text(encoding="utf-8")
        try:
            self._atomic_json(probability_path, probability)
            self._atomic_json(execution_path, execution)
        except Exception:
            # Best-effort process-level rollback. The shared promotion_id also
            # makes a power-loss between the two renames fail closed at runtime.
            self._atomic_text(probability_path, probability_original)
            self._atomic_text(execution_path, execution_original)
            raise
        return {"promoted": True, "model_version": version,
                "promoted_utc": promoted_at, "report": report,
                "next_step": "Set QPX_MODEL_MODE=VALIDATED; QPX_ALLOW_LIVE remains a separate key."}

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @staticmethod
    def _atomic_text(path: Path, payload: str) -> None:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.rollback.tmp")
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or promote QPX shadow models")
    parser.add_argument("--db", default=str(DB_PATH))
    parser.add_argument("--promote-live", action="store_true")
    parser.add_argument("--confirm", default="")
    args = parser.parse_args()
    monitor = ModelMonitor(args.db)
    exit_code = 0
    try:
        if args.promote_live:
            result = monitor.promote_live(args.confirm)
        else:
            allowed, failures, report = monitor.promotion_check()
            result = {"promotion_ready": allowed, "failures": failures, "report": report}
    except Exception as exc:  # CLI boundary: return structured failure, never a traceback
        result = {"promoted": False, "error": str(exc),
                  "error_type": type(exc).__name__}
        exit_code = 2
    print(json.dumps(_json_safe(result), indent=2, sort_keys=True,
                     default=str, allow_nan=False))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    _main()
