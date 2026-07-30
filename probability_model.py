"""Market-relative, horizon-specific probability models.

The model predicts a *residual* around Polymarket's executable market prior::

    logit(P(outcome=UP)) = logit(P_market) + f(point_in_time_features)

That formulation is deliberately harder to fool than a standalone directional
classifier: the candidate must add information beyond the price already quoted
by the market.  The first stage is an L2-regularized offset logistic regression;
an optional shallow boosted-stump stage can learn small non-linear residuals.

Artifacts are JSON (never pickle), carry validation/promotion flags, and are
split by time-to-expiry horizon.  The final 15 seconds are always an abstention
bucket because latency and queue position dominate the outcome there.
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np


SCHEMA_VERSION = 5
FEATURE_VERSION = "market-residual-features-v4-synchronized"
HORIZONS = ("300_180", "180_120", "120_60", "60_30", "30_15")
HORIZON_TARGET_SECONDS = {
    # The opening model is fitted at the production T+20 decision point.
    "300_180": 280.0,
    "180_120": 150.0,
    "120_60": 90.0,
    "60_30": 45.0,
    "30_15": 22.5,
}

# Stable order is part of the artifact contract.  Features are all available at
# decision time; settlement/future-price fields must never be added here.
FEATURE_NAMES = (
    "distance_frac", "distance_vol", "seconds_norm", "sqrt_seconds_norm",
    "ret_1", "ret_5", "ret_10", "ret_30", "ret_60",
    "velocity_1", "acceleration_10", "ewma_vol_5", "ewma_vol_30",
    "jump_score", "crossings_30", "reversals_30",
    "spot_trade_flow_5", "spot_trade_flow_30",
    "spot_flow_breadth_5", "spot_flow_breadth_30",
    "spot_flow_coverage_5", "spot_flow_concentration_30",
    "spot_active_venues_5", "spot_ofi_5",
    "spot_depth_imbalance_1", "spot_depth_imbalance_5",
    "spot_depth_imbalance_10", "spot_spread_bps",
    "exchange_dispersion_bps", "cross_venue_leadlag",
    "pm_microprice_delta_up", "pm_microprice_delta_down",
    "pm_imbalance_up_1", "pm_imbalance_up_5", "pm_imbalance_up_10",
    "pm_imbalance_down_1", "pm_imbalance_down_5", "pm_imbalance_down_10",
    "pm_spread_up", "pm_spread_down", "pm_slope_up", "pm_slope_down",
    "pm_wall_up", "pm_wall_down", "pm_add_cancel_imbalance_5",
    "pm_depletion_5", "pm_trade_flow_10", "pm_chainlink_lag",
    "parity_ask_gap", "parity_bid_gap", "feed_latency_ms",
    "perp_basis_bps", "perp_premium_bps", "perp_taker_imbalance_10",
    "perp_flow_coverage_10", "perp_active_venues_10",
    "open_interest_change_60", "funding_rate", "liquidation_imbalance_60",
    "distance_x_time", "vol_x_time", "market_extremity",
)

# A v4 artifact must never silently reinterpret pre-upgrade rows as zero global
# flow. These fields are populated only from a trusted multi-venue snapshot.
# Perpetual flow remains optional because that collector is optional.
REQUIRED_GLOBAL_FLOW_FEATURES = (
    "spot_trade_flow_5", "spot_trade_flow_30", "spot_flow_breadth_5",
    "spot_flow_breadth_30", "spot_flow_coverage_5",
    "spot_flow_concentration_30", "spot_active_venues_5",
)


def has_required_global_flow(features: dict[str, Any]) -> bool:
    for name in REQUIRED_GLOBAL_FLOW_FEATURES:
        raw = features.get(name) if isinstance(features, dict) else None
        if isinstance(raw, bool):
            return False
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(value):
            return False
    return True


def clamp_probability(value: float, eps: float = 1e-5) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("probability must be finite")
    return min(max(number, eps), 1.0 - eps)


def logit(value: float) -> float:
    p = clamp_probability(value)
    return math.log(p / (1.0 - p))


def sigmoid(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("logit must be finite")
    if value >= 0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


def horizon_bucket(seconds_remaining: float) -> Optional[str]:
    """Map a decision to one of the separately fitted horizon models.

    The opening 300-180 second region has its own model, fitted at the default
    T+20 decision point. The final 15 seconds intentionally return ``None``
    (forced abstention).
    """
    try:
        seconds = float(seconds_remaining)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(seconds):
        return None
    if seconds < 15.0:
        return None
    if seconds < 30.0:
        return "30_15"
    if seconds < 60.0:
        return "60_30"
    if seconds < 120.0:
        return "120_60"
    if seconds < 180.0:
        return "180_120"
    return "300_180"


def vectorize(features: dict[str, Any]) -> tuple[np.ndarray, float]:
    """Return the canonical numeric vector and observed-feature coverage."""
    values: list[float] = []
    present = 0
    for name in FEATURE_NAMES:
        raw = features.get(name)
        if isinstance(raw, bool):
            raw = None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            value = 0.0
        if raw is not None and math.isfinite(value):
            present += 1
        elif not math.isfinite(value):
            value = 0.0
        values.append(value)
    return np.asarray(values, dtype=float), present / len(FEATURE_NAMES)


@dataclass
class OffsetLogistic:
    """L2 logistic regression with a fixed market-logit offset."""

    l2: float = 4.0
    mean: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)
    coef: list[float] = field(default_factory=list)
    intercept: float = 0.0
    covariance: list[list[float]] = field(default_factory=list)
    fitted: bool = False

    def fit(self, x: np.ndarray, y: np.ndarray, market_p: np.ndarray,
            sample_weight: Optional[np.ndarray] = None, max_iter: int = 80) -> "OffsetLogistic":
        try:
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            market_p = np.asarray(market_p, dtype=float)
            l2 = float(self.l2)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid offset-logistic numeric input") from exc
        if (x.ndim != 2 or y.ndim != 1 or market_p.ndim != 1
                or x.shape[0] != y.shape[0]
                or x.shape[0] != market_p.shape[0]
                or x.shape[1] != len(FEATURE_NAMES)):
            raise ValueError("invalid offset-logistic training matrix")
        if x.shape[0] < 10 or len(np.unique(y)) < 2:
            raise ValueError("offset logistic needs at least 10 rows and both outcomes")
        if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                or not np.all(np.isfinite(market_p))
                or not np.all((y == 0.0) | (y == 1.0))
                or not np.all((market_p >= 0.0) & (market_p <= 1.0))):
            raise ValueError("offset logistic requires finite binary labels and probabilities")
        if not math.isfinite(l2) or l2 < 0.0:
            raise ValueError("offset logistic l2 must be finite and non-negative")
        if (isinstance(max_iter, bool) or not isinstance(max_iter, int)
                or max_iter < 1):
            raise ValueError("offset logistic max_iter must be an integer >= 1")
        weights = (np.ones(x.shape[0], dtype=float) if sample_weight is None
                   else np.asarray(sample_weight, dtype=float))
        if (weights.shape != (x.shape[0],) or not np.all(np.isfinite(weights))
                or np.any(weights < 0.0) or not np.any(weights > 0.0)):
            raise ValueError("offset logistic sample weights are invalid")
        weights = np.maximum(weights, 1e-8)
        mean = np.average(x, axis=0, weights=weights)
        var = np.average((x - mean) ** 2, axis=0, weights=weights)
        scale = np.sqrt(np.maximum(var, 1e-10))
        xs = np.clip((x - mean) / scale, -12.0, 12.0)
        design = np.column_stack((np.ones(xs.shape[0]), xs))
        beta = np.zeros(design.shape[1], dtype=float)
        offset = np.asarray([logit(p) for p in market_p], dtype=float)
        penalty = np.diag(np.r_[0.0, np.full(xs.shape[1], l2)])

        for _ in range(max_iter):
            eta = np.clip(offset + design @ beta, -35.0, 35.0)
            prob = 1.0 / (1.0 + np.exp(-eta))
            gradient = design.T @ (weights * (prob - y)) + penalty @ beta
            curvature = weights * np.maximum(prob * (1.0 - prob), 1e-7)
            hessian = design.T @ (design * curvature[:, None]) + penalty
            hessian += np.eye(hessian.shape[0]) * 1e-8
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                step = np.linalg.pinv(hessian) @ gradient
            if not np.all(np.isfinite(step)):
                raise ValueError("offset logistic optimization produced a non-finite step")
            beta -= step
            if float(np.max(np.abs(step))) < 1e-7:
                break

        self.mean = mean.tolist()
        self.scale = scale.tolist()
        self.intercept = float(beta[0])
        self.coef = beta[1:].tolist()
        try:
            covariance = np.linalg.pinv(hessian)
            self.covariance = (covariance.tolist()
                               if np.all(np.isfinite(covariance)) else [])
        except np.linalg.LinAlgError:
            self.covariance = []
        self.fitted = True
        return self

    def residual_logit(self, x: np.ndarray) -> float:
        if not self.fitted:
            raise RuntimeError("offset logistic is not fitted")
        mean = np.asarray(self.mean, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        xs = np.clip((np.asarray(x, dtype=float) - mean) / scale, -12.0, 12.0)
        return float(self.intercept + np.dot(np.asarray(self.coef), xs))

    def logit_standard_error(self, x: np.ndarray) -> float:
        if not self.covariance:
            return 0.5
        mean = np.asarray(self.mean, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        xs = np.clip((np.asarray(x, dtype=float) - mean) / scale, -12.0, 12.0)
        row = np.r_[1.0, xs]
        cov = np.asarray(self.covariance, dtype=float)
        variance = float(row @ cov @ row)
        return math.sqrt(max(variance, 1e-8))

    def to_dict(self) -> dict[str, Any]:
        return {
            "l2": self.l2, "mean": self.mean, "scale": self.scale,
            "coef": self.coef, "intercept": self.intercept,
            "covariance": self.covariance, "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "OffsetLogistic":
        return cls(
            l2=float(payload.get("l2", 4.0)),
            mean=list(payload.get("mean") or []),
            scale=list(payload.get("scale") or []),
            coef=list(payload.get("coef") or []),
            intercept=float(payload.get("intercept", 0.0)),
            covariance=list(payload.get("covariance") or []),
            fitted=payload.get("fitted") is True,
        )


@dataclass
class Stump:
    feature: int
    threshold: float
    left: float
    right: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.where(x[:, self.feature] <= self.threshold, self.left, self.right)


@dataclass
class ResidualBoostedStumps:
    """Small gradient-boosted residual layer; intentionally shallow/regularized."""

    rounds: int = 24
    learning_rate: float = 0.05
    min_leaf: int = 20
    stumps: list[Stump] = field(default_factory=list)

    def fit(self, x: np.ndarray, y: np.ndarray, base_logits: np.ndarray) -> "ResidualBoostedStumps":
        self.stumps = []
        try:
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            logits = np.asarray(base_logits, dtype=float).copy()
            learning_rate = float(self.learning_rate)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid boosted-residual numeric input") from exc
        if (x.ndim != 2 or y.ndim != 1 or logits.ndim != 1
                or len(y) != x.shape[0] or len(logits) != len(y)
                or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                or not np.all(np.isfinite(logits))):
            raise ValueError("invalid boosted-residual training matrix")
        if (isinstance(self.rounds, bool) or not isinstance(self.rounds, int)
                or self.rounds < 0 or isinstance(self.min_leaf, bool)
                or not isinstance(self.min_leaf, int) or self.min_leaf < 1
                or not math.isfinite(learning_rate)
                or not 0.0 <= learning_rate <= 1.0):
            raise ValueError("invalid boosted-residual configuration")
        n = len(y)
        if n < max(2 * self.min_leaf, 50):
            return self
        for _ in range(max(0, self.rounds)):
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
            residual = y - prob
            curvature = np.maximum(prob * (1.0 - prob), 1e-4)
            best: tuple[float, Stump] | None = None
            for j in range(x.shape[1]):
                values = x[:, j]
                thresholds = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9)))
                for threshold in thresholds:
                    left_mask = values <= threshold
                    nl = int(left_mask.sum())
                    nr = n - nl
                    if nl < self.min_leaf or nr < self.min_leaf:
                        continue
                    right_mask = ~left_mask
                    lv = float(residual[left_mask].sum() /
                               (curvature[left_mask].sum() + 1.0))
                    rv = float(residual[right_mask].sum() /
                               (curvature[right_mask].sum() + 1.0))
                    lv, rv = float(np.clip(lv, -1.0, 1.0)), float(np.clip(rv, -1.0, 1.0))
                    predicted = np.where(left_mask, lv, rv)
                    gain = float(np.sum(residual * predicted)
                                 - 0.5 * np.sum(curvature * predicted * predicted))
                    stump = Stump(j, float(threshold), lv, rv)
                    if best is None or gain > best[0]:
                        best = (gain, stump)
            if best is None or best[0] <= 1e-8:
                break
            stump = best[1]
            self.stumps.append(stump)
            logits += learning_rate * stump.predict(x)
        return self

    def residual_logit(self, row: np.ndarray) -> float:
        matrix = np.asarray(row, dtype=float).reshape(1, -1)
        return float(sum(self.learning_rate * stump.predict(matrix)[0]
                         for stump in self.stumps))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds, "learning_rate": self.learning_rate,
            "min_leaf": self.min_leaf,
            "stumps": [stump.__dict__ for stump in self.stumps],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResidualBoostedStumps":
        model = cls(
            rounds=int(payload.get("rounds", 24)),
            learning_rate=float(payload.get("learning_rate", 0.05)),
            min_leaf=int(payload.get("min_leaf", 20)),
        )
        model.stumps = [Stump(
            feature=int(item["feature"]), threshold=float(item["threshold"]),
            left=float(item["left"]), right=float(item["right"]))
            for item in payload.get("stumps") or []]
        return model


@dataclass
class HorizonModel:
    logistic: OffsetLogistic
    boost: ResidualBoostedStumps = field(default_factory=ResidualBoostedStumps)
    rows: int = 0
    markets: int = 0
    calibration_logit_error: float = 0.35

    def predict(self, features: np.ndarray, market_p: float,
                interval_z: float = 1.64) -> tuple[float, float, float]:
        residual = self.logistic.residual_logit(features)
        mean = np.asarray(self.logistic.mean, dtype=float)
        scale = np.asarray(self.logistic.scale, dtype=float)
        standardized = np.clip((features - mean) / scale, -12.0, 12.0)
        residual += self.boost.residual_logit(standardized)
        center_logit = logit(market_p) + residual
        se = math.sqrt(self.logistic.logit_standard_error(features) ** 2
                       + max(self.calibration_logit_error, 0.0) ** 2)
        p = sigmoid(center_logit)
        lower = sigmoid(center_logit - interval_z * se)
        upper = sigmoid(center_logit + interval_z * se)
        return clamp_probability(p), clamp_probability(lower), clamp_probability(upper)

    def to_dict(self) -> dict[str, Any]:
        return {
            "logistic": self.logistic.to_dict(), "boost": self.boost.to_dict(),
            "rows": self.rows, "markets": self.markets,
            "calibration_logit_error": self.calibration_logit_error,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HorizonModel":
        return cls(
            logistic=OffsetLogistic.from_dict(payload.get("logistic") or {}),
            boost=ResidualBoostedStumps.from_dict(payload.get("boost") or {}),
            rows=int(payload.get("rows", 0)), markets=int(payload.get("markets", 0)),
            calibration_logit_error=float(payload.get("calibration_logit_error", 0.35)),
        )


@dataclass
class ModelPrediction:
    available: bool
    p_up: float
    lower_up: float
    upper_up: float
    horizon: Optional[str]
    feature_coverage: float
    reason: str = ""

    def conservative_probability(self, side: str) -> float:
        return self.lower_up if side == "UP" else 1.0 - self.upper_up


class ProbabilityModel:
    """Validated artifact loader and live inference facade."""

    def __init__(self, artifact_path: str | Path | None = None) -> None:
        self.path = Path(artifact_path) if artifact_path else None
        self.metadata: dict[str, Any] = {}
        self.models: dict[str, HorizonModel] = {}
        self.error = "artifact not configured"
        if self.path:
            self.load(self.path)

    @property
    def loaded(self) -> bool:
        return bool(self.models)

    @property
    def validated(self) -> bool:
        return self.loaded and self.metadata.get("validated") is True

    @property
    def live_approved(self) -> bool:
        return self.validated and self.metadata.get("live_approved") is True

    def artifact_age_days(self) -> float:
        raw = self.metadata.get("created_utc")
        if not raw:
            return math.inf
        try:
            created = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - created).total_seconds() / 86400.0
        except (TypeError, ValueError):
            return math.inf

    def is_stale(self, max_age_days: float) -> bool:
        try:
            maximum = float(max_age_days)
        except (TypeError, ValueError):
            return True
        age = self.artifact_age_days()
        # More than one hour in the future is not a fresh artifact; it is a bad
        # clock or tampered timestamp that could otherwise bypass expiry forever.
        return (not math.isfinite(maximum) or maximum < 0.0
                or not math.isfinite(age) or age < -(1.0 / 24.0)
                or age > maximum)

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version") or "market-relative-v4-synchronized")

    @property
    def model_run_id(self) -> str:
        """Unique training-run identity used to isolate shadow evidence.

        ``model_version`` describes the algorithm and can remain unchanged across
        many retrains. Promotion monitoring must therefore key observations to a
        unique run rather than silently mixing old and new candidates.
        """
        return str(self.metadata.get("model_run_id") or "")

    def load(self, path: str | Path) -> bool:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if int(payload.get("schema_version", 0)) != SCHEMA_VERSION:
                raise ValueError("unsupported model artifact schema")
            if payload.get("feature_version") != FEATURE_VERSION:
                raise ValueError("feature version mismatch")
            if tuple(payload.get("feature_names") or ()) != FEATURE_NAMES:
                raise ValueError("feature order mismatch")
            models = {
                name: HorizonModel.from_dict(model_payload)
                for name, model_payload in (payload.get("models") or {}).items()
                if name in HORIZONS
            }
            if not models:
                raise ValueError("artifact contains no horizon models")
            width = len(FEATURE_NAMES)
            for name, model in models.items():
                logistic = model.logistic
                if (not logistic.fitted or len(logistic.mean) != width
                        or len(logistic.scale) != width
                        or len(logistic.coef) != width):
                    raise ValueError(f"invalid logistic shape for {name}")
                numeric = [logistic.l2, logistic.intercept,
                           *logistic.mean, *logistic.scale, *logistic.coef]
                if any(not math.isfinite(float(value)) for value in numeric):
                    raise ValueError(f"non-finite logistic parameter for {name}")
                if any(float(value) <= 0.0 for value in logistic.scale):
                    raise ValueError(f"invalid logistic scale for {name}")
                if logistic.covariance:
                    if (len(logistic.covariance) != width + 1
                            or any(len(row) != width + 1
                                   for row in logistic.covariance)
                            or any(not math.isfinite(float(value))
                                   for row in logistic.covariance for value in row)):
                        raise ValueError(f"invalid covariance for {name}")
                if (not math.isfinite(float(model.calibration_logit_error))
                        or model.calibration_logit_error < 0.0
                        or not math.isfinite(float(model.boost.learning_rate))
                        or not 0.0 <= model.boost.learning_rate <= 1.0):
                    raise ValueError(f"invalid uncertainty/boost parameter for {name}")
                for stump in model.boost.stumps:
                    if (not 0 <= stump.feature < width
                            or any(not math.isfinite(float(value)) for value in
                                   (stump.threshold, stump.left, stump.right))):
                        raise ValueError(f"invalid residual stump for {name}")
            metadata = payload.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise ValueError("model metadata must be an object")
            for flag in ("validated", "live_approved", "shadow_approved"):
                if flag in metadata and not isinstance(metadata[flag], bool):
                    raise ValueError(f"model metadata {flag} must be boolean")
            if metadata.get("live_approved") is True \
                    and metadata.get("validated") is not True:
                raise ValueError("live-approved model must also be validated")
            self.path = Path(path)
            self.metadata = dict(metadata)
            self.models = models
            self.error = ""
            return True
        except Exception as exc:  # fail closed; prediction remains unavailable
            self.models = {}
            self.metadata = {}
            self.error = str(exc)
            return False

    def predict(self, features: dict[str, Any], market_p: float,
                seconds_remaining: float, interval_z: float = 1.64,
                min_coverage: float = 0.80) -> ModelPrediction:
        try:
            safe_market = clamp_probability(market_p)
            interval_z = float(interval_z)
            min_coverage = float(min_coverage)
        except (TypeError, ValueError):
            safe_market, interval_z, min_coverage = 0.5, math.nan, math.nan
        if (not math.isfinite(interval_z) or interval_z < 0.0
                or not math.isfinite(min_coverage) or not 0.0 <= min_coverage <= 1.0):
            return ModelPrediction(False, safe_market, safe_market, safe_market,
                                   None, 0.0, "invalid model inference input")
        # Coverage is computed before any gate so declined predictions still
        # report the observed value instead of a misleading 0.0.
        row, coverage = vectorize(features)
        bucket = horizon_bucket(seconds_remaining)
        if bucket is None:
            return ModelPrediction(False, safe_market, safe_market, safe_market, None, coverage,
                                   "final 15 seconds are disabled")
        if bucket not in self.models:
            return ModelPrediction(False, safe_market, safe_market, safe_market, bucket, coverage,
                                   f"no trained model for {bucket}")
        if not has_required_global_flow(features):
            return ModelPrediction(
                False, safe_market, safe_market, safe_market, bucket, coverage,
                "trusted global spot-flow features unavailable")
        if coverage + 1e-12 < min_coverage:
            return ModelPrediction(False, safe_market, safe_market, safe_market, bucket, coverage,
                                   f"feature coverage {coverage:.0%} < {min_coverage:.0%}")
        try:
            p, lower, upper = self.models[bucket].predict(
                row, safe_market, interval_z)
        except Exception as exc:
            return ModelPrediction(False, safe_market, safe_market, safe_market,
                                   bucket, coverage, f"model inference failed: {exc}")
        if (not all(math.isfinite(float(value)) for value in (p, lower, upper))
                or not 0.0 < lower <= p <= upper < 1.0):
            return ModelPrediction(False, safe_market, safe_market, safe_market,
                                   bucket, coverage, "invalid model probability output")
        return ModelPrediction(True, p, lower, upper, bucket, coverage)

    @staticmethod
    def save(path: str | Path, models: dict[str, HorizonModel],
             metadata: dict[str, Any]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "feature_version": FEATURE_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "metadata": metadata,
            "models": {name: model.to_dict() for name, model in models.items()},
        }
        # The caller performs promotion; writing a new artifact is atomic so a
        # live process never observes half-written JSON.
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        return target


def recency_weights(count: int, half_life: float = 1500.0) -> np.ndarray:
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        return np.asarray([], dtype=float)
    try:
        half_life = float(half_life)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("recency half-life must be finite and positive") from exc
    if not math.isfinite(half_life) or half_life <= 0.0:
        raise ValueError("recency half-life must be finite and positive")
    age = np.arange(count - 1, -1, -1, dtype=float)
    return np.power(0.5, age / half_life)


def fit_horizon_model(rows: Iterable[dict[str, Any]], l2: float = 4.0,
                      boost_rounds: int = 24, recency_half_life: float = 1500.0,
                      min_leaf: int = 20) -> HorizonModel:
    try:
        l2 = float(l2)
        recency_half_life = float(recency_half_life)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid horizon-model numeric configuration") from exc
    if not math.isfinite(l2) or l2 < 0.0:
        raise ValueError("l2 must be finite and non-negative")
    if not math.isfinite(recency_half_life) or recency_half_life <= 0.0:
        raise ValueError("recency_half_life must be finite and positive")
    if (isinstance(boost_rounds, bool) or not isinstance(boost_rounds, int)
            or boost_rounds < 0 or isinstance(min_leaf, bool)
            or not isinstance(min_leaf, int) or min_leaf < 1):
        raise ValueError("boost_rounds/min_leaf must be non-negative/positive integers")
    materialized = list(rows)
    x_rows, y, market_p, market_ids = [], [], [], []
    for row in materialized:
        if not isinstance(row, dict):
            continue
        features = row.get("features") or {}
        if not has_required_global_flow(features):
            continue
        vector, coverage = vectorize(features)
        if coverage < 0.80:
            continue
        label = row.get("outcome_up")
        prior = row.get("market_p_up")
        if isinstance(label, bool) or label not in (0, 1, 0.0, 1.0) or prior is None:
            continue
        try:
            prior_value = float(prior)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(prior_value) or not 0.0 < prior_value < 1.0:
            continue
        x_rows.append(vector)
        y.append(float(label))
        market_p.append(clamp_probability(prior_value, 0.01))
        market_ids.append(str(row.get("market_id") or ""))
    if len(x_rows) < 50:
        raise ValueError(f"only {len(x_rows)} usable rows; need at least 50")
    x = np.vstack(x_rows)
    labels = np.asarray(y, dtype=float)
    priors = np.asarray(market_p, dtype=float)
    weights = recency_weights(len(labels), recency_half_life)
    logistic = OffsetLogistic(l2=l2).fit(x, labels, priors, weights)
    standardized = np.clip(
        (x - np.asarray(logistic.mean)) / np.asarray(logistic.scale), -12.0, 12.0)
    base_logits = np.asarray([logit(p) for p in priors]) + np.asarray(
        [logistic.residual_logit(row) for row in x])
    boost = ResidualBoostedStumps(
        rounds=boost_rounds, learning_rate=0.05, min_leaf=min_leaf)
    boost.fit(standardized, labels, base_logits)
    fitted_logits = base_logits + np.asarray(
        [boost.residual_logit(row) for row in standardized])
    # Empirical logit-scale residual supplies a conservative uncertainty floor.
    empirical = np.asarray([logit((label + 0.05) / 1.10) for label in labels])
    logit_error = float(np.sqrt(np.average(
        np.minimum((empirical - fitted_logits) ** 2, 16.0), weights=weights)))
    logit_error = float(np.clip(logit_error, 0.20, 1.25))
    return HorizonModel(
        logistic=logistic, boost=boost, rows=len(labels),
        markets=len(set(market_ids)), calibration_logit_error=logit_error)


__all__ = [
    "FEATURE_NAMES", "FEATURE_VERSION", "HORIZONS", "SCHEMA_VERSION",
    "REQUIRED_GLOBAL_FLOW_FEATURES", "has_required_global_flow",
    "HorizonModel", "ModelPrediction", "OffsetLogistic", "ProbabilityModel",
    "ResidualBoostedStumps", "fit_horizon_model", "horizon_bucket", "logit",
    "sigmoid", "vectorize",
]
