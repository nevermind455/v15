"""
model_registry.py — Versioning and activation for QUANTUM PRIME X models.

Tracks the model version, calibration version, and feature-set version that the
quant department is currently running, plus historical performance per model so
the research department can promote/retire models. Persists snapshots to the
model_performance table.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from config import now_et
from database import get_db
from logger import get_logger

log = get_logger("system")


@dataclass
class ModelVersion:
    model_version: str
    calibration_version: str
    feature_version: str
    active: bool = False
    note: str = ""


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ModelVersion] = {}
        self._active: str | None = None
        # Seed with the inaugural ensemble model.
        self.register(ModelVersion(
            model_version="ensemble-v1",
            calibration_version="brownian-bridge-v2",
            feature_version="features-v1",
            note="8-signal ensemble; fat-tailed (Student-t) bridge v2 + learned "
                 "Platt calibration + fitted logistic model (both data-gated). "
                 "Dashboard shows the live stage, not this static label.",
        ))
        self.activate("ensemble-v1")

    def register(self, model: ModelVersion) -> None:
        self._models[model.model_version] = model
        log.info("registered model %s", model.model_version)

    def activate(self, model_version: str) -> None:
        if model_version not in self._models:
            raise KeyError(f"unknown model: {model_version}")
        for mv in self._models.values():
            mv.active = False
        self._models[model_version].active = True
        self._active = model_version
        log.info("activated model %s", model_version)

    @property
    def active(self) -> ModelVersion:
        if self._active is None:
            raise RuntimeError("no active model")
        return self._models[self._active]

    def all(self) -> list[ModelVersion]:
        return list(self._models.values())

    def record_performance(self, trades: int, wins: int, avg_edge: float) -> None:
        m = self.active
        win_rate = (wins / trades) if trades else 0.0
        get_db().record_model_performance(
            ts_et=now_et().isoformat(),
            model_version=m.model_version,
            calibration_version=m.calibration_version,
            feature_version=m.feature_version,
            trades=trades, wins=wins, win_rate=win_rate, avg_edge=avg_edge,
        )
        log.info("model %s perf: %d trades, %.1f%% win, edge %.3f",
                 m.model_version, trades, win_rate * 100, avg_edge)


_REGISTRY: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = ModelRegistry()
    return _REGISTRY


if __name__ == "__main__":
    reg = get_registry()
    print("active model:", asdict(reg.active))
    reg.record_performance(trades=10, wins=6, avg_edge=0.035)
