"""Separate fill/slippage model trained on actual order attempts.

Outcome probability and execution probability answer different questions.  A
correct directional forecast is not a tradable edge if a FOK is unlikely to
fill, the visible book is too thin, or latency moves the ask beyond the limit.
This module keeps that second problem explicit and independently validated.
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


EXECUTION_SCHEMA_VERSION = 2
EXECUTION_FEATURES = (
    "price", "spread", "size_usd", "visible_depth_usd", "size_depth_ratio",
    "seconds_remaining", "latency_ms", "volatility", "book_imbalance",
    "queue_depletion", "parity_gap", "limit_distance", "is_fok",
    "recent_fill_rate",
)


def _sigmoid(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("execution logit must be finite")
    if value >= 0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


def execution_vector(features: dict[str, Any]) -> tuple[np.ndarray, float]:
    values, observed = [], 0
    for name in EXECUTION_FEATURES:
        raw = features.get(name) if isinstance(features, dict) else None
        if isinstance(raw, bool):
            raw = None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            value = 0.0
        if raw is not None and math.isfinite(value):
            observed += 1
        elif not math.isfinite(value):
            value = 0.0
        values.append(value)
    return np.asarray(values, dtype=float), observed / len(EXECUTION_FEATURES)


@dataclass
class ExecutionEstimate:
    available: bool
    fill_probability: float
    expected_price: float
    expected_slippage: float
    coverage: float
    reason: str = ""


@dataclass
class ExecutionLogistic:
    l2: float = 6.0
    mean: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)
    coef: list[float] = field(default_factory=list)
    intercept: float = 0.0
    fitted: bool = False

    def fit(self, x: np.ndarray, y: np.ndarray, max_iter: int = 80) -> "ExecutionLogistic":
        try:
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            l2 = float(self.l2)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid execution-model numeric input") from exc
        if (x.ndim != 2 or y.ndim != 1 or x.shape[0] != len(y)
                or x.shape[1] != len(EXECUTION_FEATURES)):
            raise ValueError("invalid execution-model training matrix")
        if len(y) < 50 or len(np.unique(y)) < 2:
            raise ValueError("execution model needs >=50 attempts and both fill outcomes")
        if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                or not np.all((y == 0.0) | (y == 1.0))):
            raise ValueError("execution model requires finite binary observations")
        if not math.isfinite(l2) or l2 < 0.0:
            raise ValueError("execution-model l2 must be finite and non-negative")
        if (isinstance(max_iter, bool) or not isinstance(max_iter, int)
                or max_iter < 1):
            raise ValueError("execution-model max_iter must be an integer >= 1")
        mean = x.mean(axis=0)
        scale = np.sqrt(np.maximum(x.var(axis=0), 1e-10))
        xs = np.clip((x - mean) / scale, -12.0, 12.0)
        design = np.column_stack((np.ones(len(y)), xs))
        beta = np.zeros(design.shape[1])
        penalty = np.diag(np.r_[0.0, np.full(xs.shape[1], l2)])
        for _ in range(max_iter):
            logits = np.clip(design @ beta, -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            gradient = design.T @ (p - y) + penalty @ beta
            curv = np.maximum(p * (1 - p), 1e-7)
            hessian = design.T @ (design * curv[:, None]) + penalty
            hessian += np.eye(hessian.shape[0]) * 1e-8
            step = np.linalg.pinv(hessian) @ gradient
            if not np.all(np.isfinite(step)):
                raise ValueError("execution-model optimization produced a non-finite step")
            beta -= step
            if np.max(np.abs(step)) < 1e-7:
                break
        self.mean, self.scale = mean.tolist(), scale.tolist()
        self.intercept, self.coef = float(beta[0]), beta[1:].tolist()
        self.fitted = True
        return self

    def predict(self, row: np.ndarray) -> float:
        if not self.fitted:
            raise RuntimeError("execution model is not fitted")
        row = np.asarray(row, dtype=float)
        if (row.shape != (len(EXECUTION_FEATURES),)
                or not np.all(np.isfinite(row))):
            raise ValueError("invalid execution-model inference row")
        xs = np.clip((row - np.asarray(self.mean)) / np.asarray(self.scale), -12.0, 12.0)
        return _sigmoid(self.intercept + float(np.dot(np.asarray(self.coef), xs)))

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExecutionLogistic":
        return cls(
            l2=float(payload.get("l2", 6.0)), mean=list(payload.get("mean") or []),
            scale=list(payload.get("scale") or []), coef=list(payload.get("coef") or []),
            intercept=float(payload.get("intercept", 0.0)),
            fitted=payload.get("fitted") is True)


class ExecutionModelV2:
    def __init__(self, artifact_path: str | Path | None = None) -> None:
        self.path = Path(artifact_path) if artifact_path else None
        self.model: Optional[ExecutionLogistic] = None
        self.metadata: dict[str, Any] = {}
        self.error = "artifact not configured"
        if self.path:
            self.load(self.path)

    @property
    def validated(self) -> bool:
        return self.model is not None and self.metadata.get("validated") is True

    @property
    def live_approved(self) -> bool:
        return self.validated and self.metadata.get("live_approved") is True

    @property
    def model_run_id(self) -> str:
        return str(self.metadata.get("model_run_id") or "")

    def is_stale(self, max_age_days: float) -> bool:
        raw = self.metadata.get("created_utc")
        try:
            created = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - created).total_seconds() / 86400.0
        except (TypeError, ValueError):
            return True
        try:
            maximum = float(max_age_days)
        except (TypeError, ValueError):
            return True
        if not math.isfinite(maximum) or maximum < 0.0:
            return True
        return age < -(1.0 / 24.0) or age > maximum

    def load(self, path: str | Path) -> bool:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if int(payload.get("schema_version", 0)) != EXECUTION_SCHEMA_VERSION:
                raise ValueError("execution artifact schema mismatch")
            if tuple(payload.get("feature_names") or ()) != EXECUTION_FEATURES:
                raise ValueError("execution feature order mismatch")
            model = ExecutionLogistic.from_dict(payload.get("model") or {})
            width = len(EXECUTION_FEATURES)
            if (not model.fitted or len(model.coef) != width
                    or len(model.mean) != width or len(model.scale) != width):
                raise ValueError("invalid execution coefficients")
            numeric = [model.l2, model.intercept,
                       *model.coef, *model.mean, *model.scale]
            if any(not math.isfinite(float(value)) for value in numeric):
                raise ValueError("non-finite execution parameter")
            if model.l2 < 0.0:
                raise ValueError("invalid execution regularization")
            if any(float(value) <= 0.0 for value in model.scale):
                raise ValueError("invalid execution feature scale")
            metadata = payload.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise ValueError("execution metadata must be an object")
            for flag in ("validated", "live_approved"):
                if flag in metadata and not isinstance(metadata[flag], bool):
                    raise ValueError(f"execution metadata {flag} must be boolean")
            if metadata.get("live_approved") is True \
                    and metadata.get("validated") is not True:
                raise ValueError(
                    "live-approved execution model must also be validated")
            self.path, self.model = Path(path), model
            self.metadata = dict(metadata)
            self.error = ""
            return True
        except Exception as exc:
            self.model, self.metadata = None, {}
            self.error = str(exc)
            return False

    def estimate(self, features: dict[str, Any], fallback_price: float) -> ExecutionEstimate:
        row, coverage = execution_vector(features)
        def nonnegative(name: str) -> float:
            raw = features.get(name) if isinstance(features, dict) else None
            if isinstance(raw, bool):
                return 0.0
            try:
                value = float(raw or 0.0)
            except (TypeError, ValueError, OverflowError):
                return 0.0
            return value if math.isfinite(value) and value >= 0.0 else 0.0
        spread = nonnegative("spread")
        ratio = nonnegative("size_depth_ratio")
        latency = nonnegative("latency_ms")
        volatility = nonnegative("volatility")
        try:
            fallback_price = float(fallback_price)
        except (TypeError, ValueError, OverflowError):
            fallback_price = math.nan
        if not math.isfinite(fallback_price) or not 0.0 < fallback_price < 1.0:
            return ExecutionEstimate(False, 0.0, 0.5, 0.0, coverage,
                                     "invalid fallback execution price")
        expected_slippage = (spread * max(ratio - 1.0, 0.0) * 0.5
                             + fallback_price * volatility * math.sqrt(latency / 1000.0))
        if not math.isfinite(expected_slippage) or expected_slippage < 0.0:
            return ExecutionEstimate(False, 0.0, fallback_price, 0.0, coverage,
                                     "invalid execution cost inputs")
        expected_price = min(max(fallback_price + expected_slippage, 0.001), 0.999)
        if self.model is None:
            # Honest heuristic for display/shadow only; unavailable means it may
            # never satisfy a validated-live gate.
            depth_factor = math.exp(-max(ratio - 0.8, 0.0) * 2.0)
            latency_factor = math.exp(-latency / 2500.0)
            return ExecutionEstimate(
                False, min(max(depth_factor * latency_factor, 0.01), 0.95),
                expected_price, expected_slippage, coverage,
                f"unvalidated execution model: {self.error}")
        if coverage < 0.80:
            return ExecutionEstimate(False, 0.0, expected_price, expected_slippage,
                                     coverage, "execution feature coverage below 80%")
        try:
            probability = self.model.predict(row)
        except Exception as exc:
            return ExecutionEstimate(False, 0.0, expected_price,
                                     expected_slippage, coverage,
                                     f"execution model inference failed: {exc}")
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            return ExecutionEstimate(False, 0.0, expected_price,
                                     expected_slippage, coverage,
                                     "invalid execution model output")
        return ExecutionEstimate(True, probability, expected_price,
                                 expected_slippage, coverage)

    @staticmethod
    def fit(rows: Iterable[dict[str, Any]], l2: float = 6.0) -> ExecutionLogistic:
        x, y = [], []
        for item in rows:
            if not isinstance(item, dict):
                continue
            vector, coverage = execution_vector(item.get("features") or {})
            if coverage < 0.80 or item.get("filled") not in (True, False, 1, 0):
                continue
            x.append(vector)
            y.append(float(bool(item["filled"])))
        if not x:
            raise ValueError("no usable execution observations")
        return ExecutionLogistic(l2=l2).fit(np.vstack(x), np.asarray(y))

    @staticmethod
    def save(path: str | Path, model: ExecutionLogistic,
             metadata: dict[str, Any]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": EXECUTION_SCHEMA_VERSION,
            "feature_names": list(EXECUTION_FEATURES),
            "metadata": metadata, "model": model.to_dict(),
        }
        tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        return target


def build_execution_features(data: Any, pred: Any, side: str, size_usd: float,
                             limit_price: Optional[float], latency_ms: float,
                             order_type: str = "FOK", recent_fill_rate: float = 0.5) -> dict[str, Any]:
    book = data.pm_up_book if side == "UP" else data.pm_down_book
    ask = book.best_ask
    spread = book.spread
    visible = sum(price * shares for price, shares in book.asks
                  if limit_price is None or price <= limit_price)
    imbalance = book.imbalance(5) if book.bids or book.asks else None
    pm_events = list(getattr(data, "pm_book_events", []))
    now = __import__("time").time()
    cutoff = now - 5.0
    depletions = []
    for row in pm_events:
        if not isinstance(row, (tuple, list)) or len(row) < 2:
            continue
        try:
            ts = float(row[0])
            value = float(row[-2])
        except (TypeError, ValueError):
            continue
        if math.isfinite(ts) and math.isfinite(value) and cutoff <= ts <= now:
            depletions.append(value)
    dep_total = sum(abs(value) for value in depletions)
    queue_depletion = sum(depletions) / dep_total if dep_total else None
    up_ask, down_ask = data.pm_up_book.best_ask, data.pm_down_book.best_ask
    try:
        seconds_remaining = float(pred.features.seconds_remaining)
    except (AttributeError, TypeError, ValueError, OverflowError):
        try:
            seconds_remaining = float(pred.market.seconds_remaining())
        except (AttributeError, TypeError, ValueError, OverflowError):
            seconds_remaining = math.nan
    if not math.isfinite(seconds_remaining):
        seconds_remaining = None
    return {
        "price": ask, "spread": spread, "size_usd": size_usd,
        "visible_depth_usd": visible,
        "size_depth_ratio": size_usd / visible if visible > 0 else None,
        "seconds_remaining": seconds_remaining,
        "latency_ms": latency_ms,
        "volatility": float(getattr(getattr(pred, "features", None),
                                    "volatility", 0.0)),
        "book_imbalance": imbalance, "queue_depletion": queue_depletion,
        "parity_gap": (up_ask + down_ask - 1.0
                       if up_ask is not None and down_ask is not None else None),
        "limit_distance": ((limit_price - ask) if limit_price is not None and ask is not None else None),
        "is_fok": 1.0 if str(order_type).upper() == "FOK" else 0.0,
        "recent_fill_rate": recent_fill_rate,
    }


__all__ = [
    "EXECUTION_FEATURES", "ExecutionEstimate", "ExecutionLogistic",
    "ExecutionModelV2", "build_execution_features", "execution_vector",
]
