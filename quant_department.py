"""
quant_department.py — The brain of QUANTUM PRIME X.

Pipeline:
    features -> six signal engines -> ensemble blend -> Brownian-bridge
    calibration -> probability -> expected value -> confidence -> prediction.

Each signal engine returns a directional score in [-1, +1] (positive favours UP).
The ensemble is a weighted blend (config.quant.weights). The blended directional
score tilts the Brownian-bridge baseline P(final > price_to_beat) in logit space
to produce a calibrated UP probability. Expected value uses the corrected
formula:

    EV_UP   = P_UP   - executable_up_ask   - taker_fee
    EV_DOWN = P_DOWN - executable_down_ask - taker_fee

(Earlier inversion bug `market_prob = 1 - up_price` is NOT used.)
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field


from config import get_config
from data_department import MarketData
from dataset_builder import build_live_features
from decision_snapshot import (
    assess_sample_quality,
    capture_decision_books,
    quality_contract_limits,
)
from entry_policy import interval_model_confidence
from live_accuracy_guard import AccuracyGateResult, LiveAccuracyGuard
from logger import get_logger
from latency_metrics import get_latency_registry
from model_registry import ModelVersion, get_registry
from market_outlook import NextMarketOutlook, build_next_market_outlook
from probability_model import ModelPrediction, ProbabilityModel
from state_manager import Market, get_state
from trading_costs import net_edge, taker_fee_per_share

log = get_logger("system")


def _phi(x: float) -> float:
    """Standard normal CDF via erf (no scipy dependency)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued-fraction for the incomplete beta (Numerical Recipes). No scipy."""
    MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delt = d * c
        h *= delt
        if abs(delt - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t: float, dof: float) -> float:
    """CDF of Student-t with `dof` degrees of freedom. dof->inf is the normal CDF;
    lower dof = fatter tails. Used for the v2 bridge so P isn't overconfident near
    expiry. Falls back to the Gaussian for very large dof (and the v1 path)."""
    if not math.isfinite(dof) or dof >= 1e6:
        return _phi(t)
    x = dof / (dof + t * t)
    half = 0.5 * _betai(dof / 2.0, 0.5, x)   # = 0.5 * I_x(dof/2, 1/2)
    return half if t <= 0 else 1.0 - half


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class _Calibrator:
    """Validation-gated Platt calibration learned from realized outcomes.

    The old version always applied the fitted Platt map once enough samples
    existed. That can make calibration worse out of sample. This version tests
    the fitted map on the most recent holdout block and only blends it in when
    it beats the raw probability on Brier score without hurting log loss.
    """

    def __init__(self, min_samples: int = 30, half_life: float = 150.0,
                 refit_interval: float = 30.0) -> None:
        self.a, self.b = 1.0, 0.0
        self.blend = 0.0
        self.n = 0
        self.min_samples = min_samples
        self.half_life = max(half_life, 1.0)
        self._refit_interval = refit_interval
        self._last_fit = 0.0
        self.identity_brier: float | None = None
        self.val_brier: float | None = None
        self.val_logloss: float | None = None

    @property
    def active(self) -> bool:
        return self.n >= self.min_samples and self.blend > 0.0

    @property
    def effective_min_samples(self) -> int:
        """Samples needed before calibration can first be EVALUATED. `min_samples`
        only gates the `active` flag; the holdout gate in `_choose_blend` also
        requires the validation block (samples after cut=max(30,0.6n)) to hold
        >=12 points. Below this n the Platt map is never even tested -> stays raw.
        Mirrors the literals in `_choose_blend` so the dashboard label is honest."""
        n = self.min_samples
        while n - max(30, int(n * 0.60)) < 12:
            n += 1
        return n

    @property
    def label(self) -> str:
        if not self.active:
            return f"identity n{self.n}/{self.effective_min_samples}"
        return f"validated-platt blend={self.blend:.2f} n{self.n}"

    def describe(self) -> str:
        if not self.active:
            return f"identity (n={self.n}/{self.effective_min_samples})"
        detail = f"platt a={self.a:.2f} b={self.b:+.2f} blend={self.blend:.2f} n={self.n}"
        if self.identity_brier is not None and self.val_brier is not None:
            detail += f" val_brier {self.identity_brier:.3f}->{self.val_brier:.3f}"
        return detail

    def maybe_refit(self) -> None:
        now = time.time()
        if now - self._last_fit < self._refit_interval:
            return
        self._last_fit = now
        try:
            from database import get_db
            rows = get_db().query(
                "SELECT p_raw AS p, official_outcome FROM markets "
                "WHERE phase = 'SETTLED' AND p_raw IS NOT NULL "
                "AND settle_source = 'OFFICIAL' "
                "AND official_outcome IN ('UP','DOWN') ORDER BY settled_et ASC")
        except Exception:  # noqa: BLE001 - calibration must never break predict()
            return
        pairs = []
        for row in rows:
            try:
                probability = float(row["p"])
            except (TypeError, ValueError):
                continue
            if math.isfinite(probability) and 0.0 <= probability <= 1.0:
                pairs.append((probability,
                              1.0 if row["official_outcome"] == "UP" else 0.0))
        self.n = len(pairs)
        if pairs:
            self._log_reliability(pairs)
        if self.n < self.min_samples:
            self._set_identity()
            return

        blend, ident_brier, val_brier, val_logloss = self._choose_blend(pairs)
        self.identity_brier = ident_brier
        self.val_brier = val_brier
        self.val_logloss = val_logloss
        if blend <= 0.0:
            self._set_identity()
            return
        self.a, self.b = self._fit_platt(pairs, self.half_life)
        self.blend = blend

    def _set_identity(self) -> None:
        self.a, self.b = 1.0, 0.0
        self.blend = 0.0

    @classmethod
    def _choose_blend(cls, pairs: list[tuple[float, float]]) -> tuple[float, float, float, float]:
        """Return the Platt blend selected by a temporal holdout.

        Returns (blend, identity_brier, selected_brier, selected_logloss). A
        blend of 0 means raw probabilities won the validation block.
        """
        n = len(pairs)
        cut = max(30, int(n * 0.60))
        if n - cut < 12:
            base = cls._score_pairs(pairs)[0]
            return 0.0, base, base, cls._score_pairs(pairs)[1]
        train, val = pairs[:cut], pairs[cut:]
        a, b = cls._fit_platt(train, 150.0)
        identity = [(p, y) for p, y in val]
        ident_brier, ident_logloss = cls._score_pairs(identity)
        best_blend = 0.0
        best_brier = ident_brier
        best_logloss = ident_logloss
        for blend in (0.25, 0.50, 0.75, 1.0):
            preds = []
            for p, y in val:
                mapped = _sigmoid(a * _logit(p) + b)
                preds.append(((1.0 - blend) * p + blend * mapped, y))
            brier, logloss = cls._score_pairs(preds)
            # Require a real Brier win and do not accept a calibration that buys
            # Brier by making log loss worse.
            if brier < best_brier - 0.001 and logloss <= ident_logloss + 0.002:
                best_blend, best_brier, best_logloss = blend, brier, logloss
        return best_blend, ident_brier, best_brier, best_logloss

    @staticmethod
    def _score_pairs(pairs: list[tuple[float, float]]) -> tuple[float, float]:
        if not pairs:
            return 0.0, 0.0
        brier = sum((min(max(p, 1e-6), 1 - 1e-6) - y) ** 2 for p, y in pairs) / len(pairs)
        logloss = 0.0
        for p, y in pairs:
            p = min(max(p, 1e-6), 1 - 1e-6)
            logloss += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
        return brier, logloss / len(pairs)

    @staticmethod
    def _log_reliability(pairs: list[tuple[float, float]]) -> None:
        """Track whether reported probabilities match reality by decile."""
        bins: dict[int, list[float]] = {}
        for p, y in pairs:
            bins.setdefault(min(9, int(p * 10)), []).append(y)
        parts = [f"{b/10:.1f}-{(b+1)/10:.1f}->{sum(ys)/len(ys):.0%}(n{len(ys)})"
                 for b, ys in sorted(bins.items())]
        log.info("[calib] reliability (n=%d): %s", len(pairs), "  ".join(parts))

    @staticmethod
    def _fit_platt(pairs: list[tuple[float, float]], half_life: float) -> tuple[float, float]:
        xs = [_logit(p) for p, _ in pairs]
        ys = [y for _, y in pairs]
        n = len(xs)
        ws = [0.5 ** ((n - 1 - i) / half_life) for i in range(n)]
        wsum = sum(ws) or 1.0
        a, b, lr = 1.0, 0.0, 0.1
        for _ in range(600):
            ga = gb = 0.0
            for x, y, w in zip(xs, ys, ws):
                err = (_sigmoid(a * x + b) - y) * w
                ga += err * x
                gb += err
            a -= lr * ga / wsum
            b -= lr * gb / wsum
        return max(0.1, min(5.0, a)), max(-5.0, min(5.0, b))

    def apply(self, p: float) -> float:
        p = min(max(p, 1e-6), 1 - 1e-6)
        if not self.active:
            return p
        mapped = _sigmoid(self.a * _logit(p) + self.b)
        return (1.0 - self.blend) * p + self.blend * mapped

# Canonical ordering of the engine signals fed to the fitted model and logged
# per decision. MUST match QuantDepartment._signal_vector keys.
_SIGNAL_KEYS = ("order_flow", "trade_flow", "momentum", "volatility",
                "rsi", "macd", "pm_flow", "cross_exchange")

# Optional design-matrix columns appended AFTER _SIGNAL_KEYS when
# quant.extended_signals is on. Kept separate from _SIGNAL_KEYS on purpose:
#   * _signal_vector / per-signal attribution / the dashboard stay stable
#   * historical rows that predate a column train normally (absent -> 0.0)
# Each entry is (key, source, scale). `source` is "root" for a top-level
# features_json key or "model" for one inside the v4 model_features block.
# `scale` squashes the value to [-1,1] via tanh(x/scale) so an L2 penalty
# treats it on the same footing as the core signals, which are already
# bounded. A scale of 0 means the value is already in [-1,1].
_EXTENDED_SIGNAL_SPEC: tuple[tuple[str, str, float], ...] = (
    ("macd_slope", "root", 0.0),
    ("ema_alignment", "root", 0.0),
    ("vwap_distance", "root", 0.002),
    ("atr_pct", "root", 0.004),
    ("perp_basis_bps", "model", 20.0),
    ("perp_premium_bps", "model", 20.0),
    ("perp_taker_imbalance_10", "model", 0.0),
    ("funding_rate", "model", 0.0002),
    ("open_interest_change_60", "model", 0.005),
    ("liquidation_imbalance_60", "model", 0.0),
)
_EXTENDED_KEYS = tuple(name for name, _src, _scale in _EXTENDED_SIGNAL_SPEC)


def _squash(value: float, scale: float) -> float:
    """Bound a raw feature to [-1,1]; `scale` 0 means it already is."""
    if scale <= 0.0:
        return max(-1.0, min(1.0, value))
    return math.tanh(value / scale)


def extended_signal_values(feats: dict) -> dict[str, float]:
    """Pull + squash the extended columns from a logged features_json dict.

    Missing columns yield 0.0 rather than dropping the row, so enabling a new
    column cannot retroactively invalidate the training history.
    """
    model = feats.get("model_features")
    model = model if isinstance(model, dict) else {}
    out: dict[str, float] = {}
    for name, source, scale in _EXTENDED_SIGNAL_SPEC:
        raw = (model if source == "model" else feats).get(name)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.0
        if not math.isfinite(value):
            value = 0.0
        out[name] = _squash(value, scale)
    return out


class _SignalModel:
    """L2-regularized logistic regression learned from fully-logged settled
    markets:

        logit P(UP) = b0 + Σ w_i·signal_i + w_bridge·logit(bridge)
                                          + w_mkt·logit(market)

    This replaces the hand-set ensemble weights with weights fit to realized
    outcomes — the short-horizon technical engines that carry no signal get
    driven toward zero automatically, and the Brownian bridge and market price
    enter as first-class features rather than a fixed baseline. L2 keeps the fit
    honest with limited data.

    Dormant (predict() returns None, so the caller uses the bridge-led prior)
    until `min_samples` settled markets carry the FULL logged feature vector —
    i.e. only markets recorded after decision-input logging was expanded.
    """

    def __init__(self, min_samples: int = 120, l2: float = 2.0,
                 refit_interval: float = 45.0,
                 extended: tuple[str, ...] = ()) -> None:
        self.extended = tuple(extended)
        self.min_samples = min_samples
        self.l2 = l2
        self._refit_interval = refit_interval
        self._last_fit = 0.0
        self.n = 0
        # len(_SIGNAL_KEYS)+len(extended)+2 weights + bias; None = dormant
        self.w: list[float] | None = None
        self.baseline_brier: float | None = None
        self.val_brier: float | None = None

    @property
    def active(self) -> bool:
        return self.w is not None and self.n >= self.min_samples

    def _design_row(self, feats: dict) -> list[float] | None:
        """Feature vector from a logged features_json dict, or None if any
        REQUIRED field is missing (older partial rows are skipped).

        Only the core _SIGNAL_KEYS are required. Extended columns are optional
        and default to 0.0 — otherwise enabling one would drop every historical
        row at once and send the model dormant on a live path.
        """
        try:
            row = [float(feats[k]) for k in _SIGNAL_KEYS]
            if self.extended:
                values = extended_signal_values(feats)
                row += [values[k] for k in self.extended]
            bp, mp = feats.get("bridge_p"), feats.get("market_p_up")
            if bp is None or mp is None:
                return None
            row.append(_logit(float(bp)))
            row.append(_logit(float(mp)))
            if any(not math.isfinite(value) for value in row):
                return None
            return row
        except (KeyError, TypeError, ValueError):
            return None

    def maybe_refit(self) -> None:
        now = time.time()
        if now - self._last_fit < self._refit_interval:
            return
        self._last_fit = now
        try:
            import json
            from database import get_db
            rows = get_db().query(
                "SELECT m.official_outcome AS o, p.features_json AS fj "
                "FROM markets m JOIN predictions p ON p.market_id = m.market_id "
                "WHERE m.phase='SETTLED' AND m.official_outcome IN ('UP','DOWN') "
                "AND m.settle_source='OFFICIAL' "
                "AND p.features_json IS NOT NULL ORDER BY m.settled_et ASC")
        except Exception:  # noqa: BLE001 — must never break predict()
            return
        X: list[list[float]] = []
        Y: list[float] = []
        for r in rows:
            try:
                feats = json.loads(r["fj"])
            except (ValueError, TypeError):
                continue
            xr = self._design_row(feats)
            if xr is None:
                continue
            X.append(xr)
            Y.append(1.0 if r["o"] == "UP" else 0.0)
        self.n = len(X)
        if self.n < self.min_samples:
            self.w = None
            return
        if not self._passes_validation(X, Y):
            self.w = None
            log.info("[sigmodel] dormant: holdout did not beat bridge baseline "
                     "(model %.3f vs bridge %.3f, n=%d)",
                     self.val_brier or 0.0, self.baseline_brier or 0.0, self.n)
            return
        self.w = self._fit_logistic(X, Y, self.l2)

    def _passes_validation(self, X: list[list[float]], Y: list[float]) -> bool:
        n = len(X)
        cut = max(int(n * 0.65), min(self.min_samples, n - 12))
        if n - cut < 12:
            self.baseline_brier = None
            self.val_brier = None
            return False
        w = self._fit_logistic(X[:cut], Y[:cut], self.l2)
        bridge_idx = len(_SIGNAL_KEYS) + len(self.extended)
        model_terms: list[tuple[float, float]] = []
        bridge_terms: list[tuple[float, float]] = []
        for xr, y in zip(X[cut:], Y[cut:]):
            model_terms.append((self._predict_with_weights(w, xr), y))
            bridge_terms.append((_sigmoid(xr[bridge_idx]), y))
        self.val_brier = self._brier(model_terms)
        self.baseline_brier = self._brier(bridge_terms)
        return self.val_brier < self.baseline_brier - 0.002

    @staticmethod
    def _predict_with_weights(w: list[float], xr: list[float]) -> float:
        d = len(xr)
        return _sigmoid(w[d] + sum(w[j] * xr[j] for j in range(d)))

    @staticmethod
    def _brier(pairs: list[tuple[float, float]]) -> float:
        if not pairs:
            return 0.0
        return sum((min(max(p, 1e-6), 1 - 1e-6) - y) ** 2 for p, y in pairs) / len(pairs)

    @staticmethod
    def _fit_logistic(X: list[list[float]], Y: list[float], l2: float) -> list[float]:
        d = len(X[0])
        n = len(X)
        w = [0.0] * (d + 1)   # weights[0:d] + bias at index d
        lr = 0.05
        for _ in range(800):
            g = [0.0] * (d + 1)
            for xr, y in zip(X, Y):
                z = w[d] + sum(w[j] * xr[j] for j in range(d))
                err = _sigmoid(z) - y
                for j in range(d):
                    g[j] += err * xr[j]
                g[d] += err
            for j in range(d):
                w[j] -= lr * (g[j] / n + l2 * w[j] / n)   # L2 on weights, not bias
            w[d] -= lr * g[d] / n
        return w

    def predict(self, signals: dict, bridge_logit: float, market_logit: float,
                extended: dict | None = None):
        if not self.active:
            return None
        try:
            xr = [float(signals.get(k, 0.0)) for k in _SIGNAL_KEYS]
            if self.extended:
                values = extended or {}
                xr += [float(values.get(k, 0.0)) for k in self.extended]
            xr += [float(bridge_logit), float(market_logit)]
        except (TypeError, ValueError):
            return None
        if any(not math.isfinite(value) for value in xr):
            return None
        return self._predict_with_weights(self.w, xr)


# ----------------------------------------------------------------------------
# Feature container
# ----------------------------------------------------------------------------
@dataclass
class Features:
    current_btc: float
    distance: float
    momentum: float          # directional score [-1,1]
    volatility: float        # realized per-second vol (fraction)
    vol_score: float         # [-1,1]: low vol favours current side persistence
    ob_imbalance: float      # [-1,1]
    trade_flow: float        # [-1,1]
    pm_flow: float           # [-1,1] Polymarket book lean (the crowd)
    cross_exchange: float    # [-1,1] Binance-vs-Coinbase lead-lag
    buyer_pressure: float    # 0..1 share of aggressive buy volume
    seller_pressure: float   # 0..1 share of aggressive sell volume
    liquidity_score: float   # 0..1 normalized book depth
    exchange_spread: float   # |binance - coinbase| price gap
    regime: str              # TRENDING | CHOPPY | VOLATILE
    rsi: float               # 0..100
    rsi_score: float         # [-1,1]
    macd_hist: float
    macd_score: float        # [-1,1]
    tick_velocity: float
    spread: float
    liquidity_usd: float
    seconds_remaining: float
    # --- extended analytics (display + per-decision logging). Computed every
    # prediction but NOT yet folded into the live ensemble blend — they're logged
    # so the fitted signal model / backtest can validate them before they earn a
    # weight (same log-first discipline as the original engines). ---
    macd_slope: float = 0.0          # [-1,1] momentum of the MACD histogram
    ema_alignment: float = 0.0       # [-1,1] 9/21/50 EMA trend stack
    vwap_distance: float = 0.0       # fractional (price − vwap)/vwap
    vwap_score: float = 0.0          # [-1,1] squashed vwap distance
    atr: float = 0.0                 # ATR-like range in price units
    atr_pct: float = 0.0             # atr / current price
    volume_recent: float = 0.0       # base volume over the order-flow window
    delta_volume: float = 0.0        # signed cumulative delta (buy − sell)
    whale_flow: float = 0.0          # [-1,1] large-trade direction
    whale_count: int = 0             # large trades in the window
    global_flow_breadth: float = 0.0 # [-1,1] cross-venue directional agreement
    global_flow_coverage: float = 0.0
    global_flow_venues: int = 0
    global_flow_concentration: float = 1.0
    global_flow_dispersion_bps: float = 0.0
    global_perp_flow: float = 0.0
    trend_60: float = 0.0            # [-1,1] last-60s trend
    trend_30: float = 0.0            # [-1,1] last-30s trend
    trend_10: float = 0.0            # [-1,1] last-10s trend
    accel_10: float = 0.0            # [-1,1] last-10s acceleration
    mom_5: float = 0.0               # [-1,1] last-5s momentum


@dataclass
class Prediction:
    market: Market
    current_btc: float
    distance: float
    expected_resolution: float
    p_up: float
    p_down: float
    confidence: float
    expected_value: float    # EV of the predicted side that will be traded
    ev_up: float
    ev_down: float
    prediction: str          # UP | DOWN — the most-likely OUTCOME (argmax probability).
                             # This is what model-accuracy / Brier are scored against.
    trade_side: str          # UP | DOWN; always equals prediction.
    bridge_p: float
    ensemble_score: float
    features: Features
    coherence: float = 0.0
    market_p_up: float = 0.5     # market-implied P(UP) used as the prior anchor
    prior_p: float = 0.5         # blended prior (market+bridge) before the signal tilt
    p_raw: float = 0.5           # probability BEFORE learned calibration (what calib fits on)
    model_stage: str = ""        # live model/calibration stage (for honest display)
    reasoning: dict = field(default_factory=dict)
    # Candidate v2 model is always observable in SHADOW mode but can drive an
    # order only when its artifact is validation-passed and explicitly promoted.
    candidate_model: ModelPrediction | None = None
    candidate_model_version: str = ""
    candidate_model_run_id: str = ""
    candidate_confidence: float | None = None
    model_promotion_id: str = ""
    model_features: dict = field(default_factory=dict)
    sample_quality: dict = field(default_factory=dict)
    decision_books: dict = field(default_factory=dict)
    accuracy_gate: dict = field(default_factory=dict)
    using_validated_model: bool = False
    model_live_approved: bool = False
    conservative_p_win: float | None = None
    conservative_edge: float | None = None
    abstain_reason: str = ""


class QuantDepartment:
    def __init__(self, data: MarketData) -> None:
        self.cfg = get_config()
        self.q = self.cfg.quant
        self.data = data
        self.registry = get_registry()
        self.state = get_state()
        self._v2_model = ProbabilityModel(self.cfg.learning.model_artifact)
        self._accuracy_guard = LiveAccuracyGuard(cfg=self.cfg)
        if (self.cfg.learning.model_mode == "VALIDATED"
                and self._v2_model.live_approved
                and not self._v2_model.is_stale(
                    self.cfg.learning.artifact_max_age_days)):
            version = self._v2_model.model_version
            self.registry.register(ModelVersion(
                model_version=version, calibration_version="interval-lcb-v4",
                feature_version="market-residual-features-v4-synchronized",
                note="Validated synchronized horizon bundle; executable LCB and drift gates."))
            self.registry.activate(version)
        self._calib = _Calibrator(min_samples=self.q.calib_min_samples,
                                  half_life=self.q.calib_half_life)
        self._sigmodel = _SignalModel(
            extended=_EXTENDED_KEYS if self.q.extended_signals else (),
            min_samples=self.q.signal_model_min_samples,
                                      l2=self.q.signal_model_l2)

    # ===== feature engines =================================================
    def _rsi(self, prices: list[float]) -> float:
        n = self.q.rsi_period
        if len(prices) < n + 1:
            return 50.0
        deltas = [prices[i + 1] - prices[i] for i in range(len(prices) - 1)][-n:]
        gains = [d for d in deltas if d > 0]
        losses = [-d for d in deltas if d < 0]
        avg_gain = sum(gains) / n if gains else 0.0
        avg_loss = sum(losses) / n if losses else 0.0
        if avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _ema_series(values: list[float], period: int) -> list[float]:
        if not values:
            return []
        k = 2 / (period + 1)
        out = [values[0]]
        for v in values[1:]:
            out.append(v * k + out[-1] * (1 - k))
        return out

    def _macd(self, prices: list[float]) -> tuple[float, float]:
        """MACD histogram and its 1-bar slope. Histogram = (fastEMA − slowEMA)
        line minus its signal EMA; slope = last bar's change (momentum of the
        histogram itself — a rising hist confirms strengthening trend)."""
        if len(prices) < self.q.macd_slow + self.q.macd_signal + 1:
            return 0.0, 0.0
        fast = self._ema_series(prices, self.q.macd_fast)
        slow = self._ema_series(prices, self.q.macd_slow)
        macd_line = [f - s for f, s in zip(fast, slow)]
        signal = self._ema_series(macd_line, self.q.macd_signal)
        hist = [m - s for m, s in zip(macd_line, signal)]
        return hist[-1], hist[-1] - hist[-2]

    def _ema_alignment(self, prices: list[float]) -> float:
        """Trend-stack alignment in [-1,1]: average of three pairwise EMA
        orderings (fast 9 / mid 21 / slow 50). +1 = fast>mid>slow (clean uptrend
        stack), -1 = fast<mid<slow (downtrend), graded when mixed."""
        if len(prices) < 50:
            return 0.0
        fast = self._ema_series(prices, 9)[-1]
        mid = self._ema_series(prices, 21)[-1]
        slow = self._ema_series(prices, 50)[-1]
        s = ((1 if fast > mid else -1) + (1 if mid > slow else -1)
             + (1 if fast > slow else -1))
        return s / 3.0

    def _atr(self, window_s: float = 70.0, n_bars: int = 14) -> float:
        """ATR-like realized range in PRICE units. Tick data has no OHLC bars, so
        split the recent tape into n_bars equal-time buckets and average their
        true ranges (bucket high-low, widened by the gap to the prior close)."""
        series = self.data.tape_within(window_s)
        if len(series) < n_bars + 1:
            return 0.0
        t0, t1 = series[0][0], series[-1][0]
        span = t1 - t0
        if span <= 0:
            return 0.0
        bucket = span / n_bars
        bars: list[list[float]] = [[] for _ in range(n_bars)]
        for ts, p in series:
            bars[min(n_bars - 1, int((ts - t0) / bucket))].append(p)
        trs: list[float] = []
        prev_close = None
        for b in bars:
            if not b:
                continue
            hi, lo, close = max(b), min(b), b[-1]
            tr = (hi - lo) if prev_close is None else max(
                hi - lo, abs(hi - prev_close), abs(lo - prev_close))
            trs.append(tr)
            prev_close = close
        return (sum(trs) / len(trs)) if trs else 0.0

    def _window_return(self, seconds: float) -> float:
        """Log-return of the freshest-venue tape over the last `seconds`."""
        series = self.data.tape_within(seconds)
        if len(series) >= 2 and series[0][1] > 0:
            return math.log(series[-1][1] / series[0][1])
        return 0.0

    def _realized_vol_per_sec(self) -> float:
        """Per-second realized volatility — dt-aware and recency-weighted.

        Realized variance over the window is the (recency-weighted) sum of
        squared log-returns divided by the elapsed time they span. Because both
        numerator and denominator scale with sampling, the estimate is invariant
        to tick ARRIVAL RATE — a feed that briefly goes silent no longer
        collapses sigma and snaps the bridge probability to 0/1 (the old
        `sigma_tick * sqrt(tick_velocity)` did exactly that during feed flaps).
        Bounded by [vol_floor, vol_cap]; when coverage is thin (a gap, or too
        few points) it is pulled toward a humble prior so the bridge stays near
        50/50 rather than feigning certainty on stale data.
        """
        q = self.q
        # venue-agnostic tape: Binance when fresh, else Coinbase (US-accessible),
        # so the geo-block can't collapse sigma to the prior.
        series = [(ts, p) for ts, p in self.data.tape_within(q.vol_window) if p > 0]
        if len(series) < 3:
            return q.vol_prior
        span = series[-1][0] - series[0][0]
        if span <= 0:
            return q.vol_prior
        now = time.time()
        tau = max(q.vol_tau, 1.0)
        sw = wspan = 0.0
        for i in range(1, len(series)):
            (t0, p0), (t1, p1) = series[i - 1], series[i]
            dt = t1 - t0
            if dt <= 0 or p0 <= 0 or p1 <= 0:
                continue
            r = math.log(p1 / p0)
            w = 0.5 ** ((now - t1) / tau)     # recency weight (half-life = tau)
            sw += w * r * r
            wspan += w * dt
        if wspan <= 0:
            return q.vol_prior
        sigma = math.sqrt(sw / wspan)          # weighted variance per second
        # coverage: short span or few points -> trust the prior more (humility),
        # and never let thin data report a vol BELOW the prior.
        coverage = (min(1.0, span / max(q.vol_window, 1.0))
                    * min(1.0, (len(series) - 1) / 10.0))
        sigma = coverage * sigma + (1 - coverage) * max(sigma, q.vol_prior)
        return max(q.vol_floor, min(q.vol_cap, sigma))

    # ===== explicit named engines ==========================================
    def order_flow_engine(self, seconds: float) -> tuple[float, float, float, float]:
        """Return (imbalance, trade_flow, buyer_pressure, seller_pressure)."""
        imb = (self.data.book.imbalance(10)
               if self.data.book_is_fresh() else 0.0)
        if self.cfg.feeds.global_flow_enabled:
            global_flow = self.data.global_flow_snapshot(seconds, "spot")
            return (imb, global_flow.signal, global_flow.buyer_pressure,
                    global_flow.seller_pressure)
        buy, sell = self.data.trade_flow(seconds)
        tot = buy + sell
        trade_flow = ((buy - sell) / tot) if tot else 0.0
        buyer_pressure = (buy / tot) if tot else 0.5
        seller_pressure = (sell / tot) if tot else 0.5
        return imb, trade_flow, buyer_pressure, seller_pressure

    def liquidity_engine(self) -> tuple[float, float]:
        """Return (liquidity_usd, liquidity_score in 0..1)."""
        liq = (self.data.book.liquidity_usd(10)
               if self.data.book_is_fresh() else 0.0)
        # normalize against a soft reference of $100k book depth
        score = max(0.0, min(1.0, liq / 100_000.0))
        return liq, score

    def polymarket_engine(self) -> float:
        """The crowd's own directional lean from the Polymarket book on the very
        market we resolve against: net of UP-token bid pressure and (negated)
        DOWN-token bid pressure. Orthogonal to the exchange signals and uses the
        actual resolution venue, so it is highly informative. 0 when no PM book
        snapshot has arrived yet."""
        up_b, dn_b = self.data.pm_up_book, self.data.pm_down_book
        leans = []
        if up_b.bids or up_b.asks:
            leans.append(up_b.imbalance(10))
        if dn_b.bids or dn_b.asks:
            leans.append(-dn_b.imbalance(10))   # DOWN-book buy pressure is bearish for UP
        return max(-1.0, min(1.0, sum(leans) / len(leans))) if leans else 0.0

    def cross_exchange_engine(self) -> float:
        """Binance-vs-Coinbase lead-lag, squashed to [-1,1]. Input is now a
        Z-SCORED transient dislocation (see cross_exchange_skew) — de-meaned so
        the persistent venue basis and stale-feed constants no longer pin it to
        ±1. 0 when Binance is stale or there's too little history to z-score."""
        z = self.data.cross_exchange_skew()
        if z is None:
            return 0.0
        return math.tanh(0.5 * z)   # ~0.76 at a 2-sigma dislocation

    def statistical_engine(self, prices: list[float]) -> tuple[float, float, float, float, float]:
        """Return (rsi, rsi_score, macd_hist, macd_score, macd_slope_score)."""
        rsi = self._rsi(prices)
        rsi_score = math.tanh((rsi - 50) / 20)
        macd_hist, macd_slope = self._macd(prices)
        # normalize by price level so the scores are scale-invariant
        scale = prices[-1] if prices else 1.0
        macd_score = math.tanh((macd_hist / scale) * 1500) if scale else 0.0
        macd_slope_score = math.tanh((macd_slope / scale) * 1500) if scale else 0.0
        return rsi, rsi_score, macd_hist, macd_score, macd_slope_score

    def regime_detection_engine(self, momentum: float, sigma: float,
                                ensemble_score: float) -> str:
        if sigma > 0.0015:
            return "VOLATILE"
        if abs(ensemble_score) > 0.4 or abs(momentum) > 0.5:
            return "TRENDING"
        return "CHOPPY"

    def build_features(self, market: Market) -> Features:
        cur = self.data.current_price() or market.price_to_beat
        distance = cur - market.price_to_beat
        secs = max(market.seconds_remaining(), 1.0)

        # momentum: net log-return over momentum window, squashed. Uses the
        # venue-agnostic tape so a geo-blocked Binance feed doesn't flatten it.
        mom_prices = [p for _, p in self.data.tape_within(self.q.momentum_window)]
        if len(mom_prices) >= 2 and mom_prices[0] > 0:
            mom_ret = math.log(mom_prices[-1] / mom_prices[0])
            momentum = math.tanh(mom_ret * 400)     # scale to [-1,1]
        else:
            momentum = 0.0

        sigma = self._realized_vol_per_sec()
        vol_ref = 0.0004
        vol_score = math.tanh((vol_ref - sigma) * 3000)

        ob_imb, trade_flow, buyer_p, seller_p = self.order_flow_engine(
            min(self.q.momentum_window, secs))
        spot_global = self.data.global_flow_snapshot(
            min(self.q.momentum_window, secs), "spot")
        perp_global = self.data.global_flow_snapshot(10.0, "perp")
        liq_usd, liq_score = self.liquidity_engine()
        # venue-agnostic price series (Binance when fresh, else Coinbase) so the
        # RSI / MACD / EMA engines don't go dead when Binance is geo-blocked.
        all_prices = [p for _, p in self.data.tape_within(self.q.vol_window * 5)]
        rsi, rsi_score, macd_hist, macd_score, macd_slope = self.statistical_engine(all_prices)
        ema_align = self._ema_alignment(all_prices)
        exch_spread = self.data.exchange_spread() or 0.0
        pm_flow = self.polymarket_engine()
        cross_exchange = self.cross_exchange_engine()

        # VWAP distance (current price vs volume-weighted avg over the vol window)
        vwap = self.data.vwap(self.q.vol_window)
        if vwap and cur > 0:
            vwap_dist = (cur - vwap) / vwap
            vwap_score = math.tanh(vwap_dist * 2000)
        else:
            vwap_dist = vwap_score = 0.0

        # ATR-like range, and order-flow extras over the order-flow window
        atr = self._atr()
        atr_pct = (atr / cur) if cur > 0 else 0.0
        of_win = max(self.q.momentum_window, 30)
        volume_recent = self.data.volume(of_win)
        delta_vol = self.data.delta_volume(of_win)
        whale_score, whale_n = self.data.whale_flow(of_win)

        # multi-timeframe time analysis (squashed log-returns); accel = recent-5s
        # push minus the prior-5s push (2·ret5 − ret10).
        trend_60 = math.tanh(self._window_return(60) * 400)
        trend_30 = math.tanh(self._window_return(30) * 400)
        trend_10 = math.tanh(self._window_return(10) * 400)
        mom_5 = math.tanh(self._window_return(5) * 400)
        accel_10 = math.tanh((2 * self._window_return(5) - self._window_return(10)) * 400)

        # provisional ensemble score for regime tag (recomputed in predict)
        prelim_score = (0.25 * ob_imb + 0.25 * trade_flow + 0.20 * momentum
                        + 0.10 * rsi_score + 0.10 * macd_score)
        regime = self.regime_detection_engine(momentum, sigma, prelim_score)

        return Features(
            current_btc=cur, distance=distance, momentum=momentum,
            volatility=sigma, vol_score=vol_score, ob_imbalance=ob_imb,
            trade_flow=trade_flow, pm_flow=pm_flow, cross_exchange=cross_exchange,
            buyer_pressure=buyer_p, seller_pressure=seller_p,
            liquidity_score=liq_score, exchange_spread=exch_spread, regime=regime,
            rsi=rsi, rsi_score=rsi_score, macd_hist=macd_hist, macd_score=macd_score,
            tick_velocity=self.data.tape_velocity(1.0),
            spread=self.data.book.spread or 0.0,
            liquidity_usd=liq_usd, seconds_remaining=secs,
            macd_slope=macd_slope, ema_alignment=ema_align,
            vwap_distance=vwap_dist, vwap_score=vwap_score, atr=atr, atr_pct=atr_pct,
            volume_recent=volume_recent, delta_volume=delta_vol,
            whale_flow=whale_score, whale_count=whale_n,
            global_flow_breadth=spot_global.breadth,
            global_flow_coverage=spot_global.coverage,
            global_flow_venues=len(spot_global.active_venues),
            global_flow_concentration=spot_global.concentration,
            global_flow_dispersion_bps=spot_global.dispersion_bps,
            global_perp_flow=perp_global.signal,
            trend_60=trend_60, trend_30=trend_30, trend_10=trend_10,
            accel_10=accel_10, mom_5=mom_5,
        )

    # ===== ensemble + calibration ==========================================
    def _signal_vector(self, f: Features) -> dict:
        """Canonical engine signals in [-1,1] (positive favours UP). The single
        source of truth for the ensemble blend, the coherence measure, the
        fitted signal model, AND the per-decision log — so attribution lines up
        with exactly what drove the probability. Keys MUST match _SIGNAL_KEYS."""
        return {
            "order_flow": f.ob_imbalance,
            "trade_flow": f.trade_flow,
            "momentum": f.momentum,
            "volatility": f.vol_score * (1 if f.distance >= 0 else -1),
            "rsi": f.rsi_score,
            "macd": f.macd_score,
            "pm_flow": f.pm_flow,
            "cross_exchange": f.cross_exchange,
        }

    def _signal_terms(self, f: Features) -> list[tuple[float, float]]:
        """The weighted directional engine outputs (weight, score) — the shared
        basis for the ensemble blend AND the coherence measure."""
        w = self.q.weights
        return [(w.get(name, 0.0), val) for name, val in self._signal_vector(f).items()]

    def _ensemble_score(self, f: Features) -> float:
        net = sum(wt * s for wt, s in self._signal_terms(f))
        return max(-1.0, min(1.0, net))

    def _signal_coherence(self, f: Features) -> float:
        """How aligned the independent engines are: |net push| / |total push|,
        in [0,1]. 1 = every engine points the same way (a real, confident
        signal); 0 = they cancel (noise). Used to (a) damp the probability tilt
        so conflicting signals don't drag the estimate off the calibrated
        baseline, and (b) lift confidence above perpetual-WEAK when signals
        genuinely agree."""
        terms = self._signal_terms(f)
        net = abs(sum(wt * s for wt, s in terms))
        gross = sum(wt * abs(s) for wt, s in terms)
        return (net / gross) if gross > 1e-9 else 0.0

    def _bridge_prob_up(self, f: Features, market: Market) -> float:
        """Brownian-bridge baseline: P(final price > price_to_beat).

        v2: the terminal log-return is modelled as Student-t (fat tails) rather
        than Gaussian, so the probability isn't overconfident in the final seconds
        where BTC can jump across the line. `bridge_t_dof` controls tail fatness
        (>= 1e6 -> the v1 normal bridge)."""
        S = f.current_btc
        K = market.price_to_beat
        sigma = max(f.volatility, 1e-6)
        T = max(f.seconds_remaining, 1.0)
        sigma_T = sigma * math.sqrt(T)
        if sigma_T <= 0:
            return 1.0 if S > K else (0.0 if S < K else 0.5)
        z = math.log(S / K) / sigma_T if S > 0 and K > 0 else 0.0
        return _student_t_cdf(z, self.q.bridge_t_dof)

    def predict(self, market: Market) -> Prediction:
        metrics = get_latency_registry()
        # Refresh the cached rolling guard before taking the decision snapshot;
        # a periodic SQLite scan must never age the features/books it protects.
        mode = str(self.cfg.learning.model_mode or "SHADOW").upper()
        v2_live_approved = bool(
            self._v2_model.live_approved
            and not self._v2_model.is_stale(
                self.cfg.learning.artifact_max_age_days))
        if mode == "VALIDATED" and v2_live_approved:
            required_quality_limits = quality_contract_limits(
                self._v2_model.metadata)
            if required_quality_limits is None:
                accuracy_result = AccuracyGateResult(
                    False,
                    "promoted model lacks a valid synchronized quality contract",
                    {"enabled": True, "markets": 0})
            else:
                accuracy_result = self._accuracy_guard.check(
                    self._v2_model.model_run_id,
                    required_quality_limits=required_quality_limits)
        else:
            accuracy_result = None
        feature_start_ns = time.monotonic_ns()
        metrics.state_update_to(
            feature_start_ns, name="state_update_to_feature_calculation")
        f = self.build_features(market)
        feature_end_ns = time.monotonic_ns()
        metrics.observe_ns(
            "feature_calculation", feature_end_ns - feature_start_ns)
        bridge_p = self._bridge_prob_up(f, market)
        score = self._ensemble_score(f)
        coherence = self._signal_coherence(f)
        signals = self._signal_vector(f)

        # Market-implied probability: the Polymarket mid is the crowd's near-
        # efficient estimate on the very market we resolve against. We anchor to
        # it (a far better Brier than our standalone bridge) and let our signals
        # create the DEVIATION that earns EV. Fall back to the bridge baseline as
        # an efficient-market proxy when no PM quote has arrived yet.
        synchronized_mid = (
            self.data.pm_up_book.mid
            if (getattr(self.data, "pm_book_synchronized", False)
                and self.data.pm_book_is_fresh(
                    "UP", self.cfg.learning.sample_max_book_age_seconds))
            else None)
        pm_up_q = (
            synchronized_mid
            if synchronized_mid is not None else self.data.pm_up_price)
        market_p = min(max(pm_up_q if pm_up_q is not None else bridge_p, 0.02), 0.98)

        # RAW probability. Prefer the fitted signal model once it has enough
        # fully-logged outcomes (it subsumes the ensemble weights, bridge, and
        # market into one calibrated fit). Until then, anchor a blended prior
        # (market + our bridge) and tilt it by the coherence-damped ensemble
        # signal — conflicting signals stay near the prior, coherent ones move.
        self._sigmodel.maybe_refit()
        self._calib.maybe_refit()
        # Calibration validates probability scaling, not the directional engine tilt.
        # Only the fitted signal model proves that the signals themselves should
        # receive full weight.
        validated = self._sigmodel.active
        # Built once here: the v4 vector is both the candidate model's input and
        # the source of the perp/OI extended columns, and it must be identical
        # in each so the logged row matches what actually scored.
        model_features = build_live_features(
            self.data, market, latency_ms=float(self.state.feeds.latency_ms))
        decision_books = capture_decision_books(self.data)
        quality = assess_sample_quality(
            self.data, model_features, decision_books, self.cfg,
            float(self.state.feeds.latency_ms))
        sample_quality = quality.to_dict()
        extended_live = None
        if self.q.extended_signals:
            extended_live = extended_signal_values({
                "macd_slope": f.macd_slope,
                "ema_alignment": f.ema_alignment,
                "vwap_distance": f.vwap_distance,
                "atr_pct": f.atr_pct,
                "model_features": model_features,
            })
        model_p = self._sigmodel.predict(signals, _logit(bridge_p), _logit(market_p),
                                         extended=extended_live)
        if model_p is not None:
            raw_up = model_p
            prior_p = market_p
        else:
            wm = self.q.market_blend_weight
            prior_logit = wm * _logit(market_p) + (1 - wm) * _logit(bridge_p)
            prior_p = _sigmoid(prior_logit)
            # The bridge is currently the best measured probability source; the
            # directional engines stay heavily shrunk until the fitted signal
            # model proves they add out-of-sample edge. Calibration can adjust
            # probability scale, but it does not validate signal direction.
            trust = 1.0 if validated else self.q.unvalidated_tilt_scale
            raw_up = _sigmoid(prior_logit + self.q.tilt_k * score * coherence * trust)
        raw_up = min(max(raw_up, 0.02), 0.98)

        # Validation-gated calibration maps RAW probability onto realized
        # frequencies only when a temporal holdout says it improves Brier.
        # Otherwise it is identity, so a learned layer cannot worsen p_up.
        legacy_p_up = min(max(self._calib.apply(raw_up), 0.02), 0.98)

        # V2 learns only the residual around Polymarket and is horizon-specific.
        # It runs in SHADOW by default. A VALIDATED deployment additionally needs
        # the artifact's explicit live_approved promotion flag.
        raw_candidate = self._v2_model.predict(
            model_features, market_p, f.seconds_remaining,
            interval_z=self.cfg.learning.interval_z,
            min_coverage=self.cfg.learning.min_feature_coverage)
        if quality.valid:
            candidate = raw_candidate
        else:
            quality_reason = "; ".join(quality.reasons)
            reason = (
                f"point-in-time sample rejected: {quality_reason}"
                if quality_reason else "point-in-time sample rejected")
            if raw_candidate.reason:
                reason = f"{raw_candidate.reason}; {reason}"
            candidate = ModelPrediction(
                False, raw_candidate.p_up, raw_candidate.lower_up,
                raw_candidate.upper_up, raw_candidate.horizon,
                raw_candidate.feature_coverage, reason)
        accuracy_gate = (
            accuracy_result.to_dict() if accuracy_result is not None else {
                "allowed": mode != "VALIDATED",
                "reason": (
                    "runtime gate applies after a model is promoted"
                    if mode == "VALIDATED"
                    else "runtime gate is not enforced in shadow/legacy mode"),
                "metrics": {},
            })
        runtime_model_allowed = bool(
            v2_live_approved
            and accuracy_result is not None
            and accuracy_result.allowed)
        using_v2 = bool(
            mode == "VALIDATED" and candidate.available
            and runtime_model_allowed)
        abstain_reason = ""
        if mode == "VALIDATED" and not using_v2:
            abstain_reason = (
                candidate.reason
                or (accuracy_result.reason if accuracy_result is not None else "")
                or self._v2_model.error
                or "model artifact is not validated and live-approved")
        p_up = candidate.p_up if using_v2 else legacy_p_up
        p_down = 1 - p_up

        # Executable BUY prices, not midpoints/last trades. Mid/bridge is only a
        # display fallback before the CLOB book arrives; the final trade guard
        # still fails closed when no real ask exists.
        pm_up = (self.data.pm_up_book.best_ask
                 if self.data.pm_up_book.best_ask is not None else
                 (pm_up_q if pm_up_q is not None else round(bridge_p, 3)))
        pm_down = (self.data.pm_down_book.best_ask
                   if self.data.pm_down_book.best_ask is not None else
                   (self.data.pm_down_price if self.data.pm_down_price is not None
                    else round(1 - bridge_p, 3)))
        fee_rate = market.taker_fee_rate if market.fees_enabled else 0.0
        ev_up = net_edge(p_up, pm_up, fee_rate)
        ev_down = net_edge(p_down, pm_down, fee_rate)

        # DIRECTIONAL PREDICTION: the most-likely OUTCOME (argmax probability).
        # Kept separate from trade_side so model accuracy / Brier are scored on
        # the directional call. Opposite-side EV remains display-only.
        prediction = "UP" if p_up >= p_down else "DOWN"

        # TRADE SIDE: always trade the model's directional prediction. Opposite-side
        # EV is display-only and never changes the ordered side.
        max_ev_side, max_ev = ("UP", ev_up) if ev_up >= ev_down else ("DOWN", ev_down)
        trade_side = prediction
        ev = ev_up if prediction == "UP" else ev_down
        conservative_p = None
        conservative_edge = None
        if candidate.available:
            candidate_side = "UP" if candidate.p_up >= 0.5 else "DOWN"
            conservative_p = candidate.conservative_probability(candidate_side)
            candidate_price = pm_up if candidate_side == "UP" else pm_down
            conservative_edge = net_edge(conservative_p, candidate_price, fee_rate)

        # Confidence reflects BOTH how decisive the probability is (margin) and
        # how strongly the independent engines agree (coherence), gated by live
        # data quality. The old formula was margin-only, so it sat perpetually
        # WEAK because a weighted blend of conflicting signals rarely pushes the
        # probability far from 0.5. Coherence lets genuine signal agreement lift
        # confidence even at a moderate margin — without faking the probability.
        edge_conf = 2 * abs(p_up - 0.5)
        data_quality = min(1.0, f.tick_velocity / 5.0) if f.tick_velocity else 0.4
        candidate_confidence = None
        if candidate.available:
            candidate_confidence = interval_model_confidence(
                candidate.p_up, candidate.lower_up, candidate.upper_up,
                quality.score)
        if using_v2:
            confidence = candidate_confidence or 0.0
        else:
            conviction = 0.5 * edge_conf + 0.5 * coherence
            confidence = max(
                0.0, min(1.0, conviction * (0.7 + 0.3 * data_quality)))

        # expected resolution price: martingale (current) + small drift from the
        # ensemble tilt, scaled by realized vol over remaining time, clamped to a
        # sane ±2% band so the displayed projection stays realistic.
        drift = score * f.volatility * f.current_btc * math.sqrt(min(f.seconds_remaining, 300))
        band = 0.02 * f.current_btc
        expected_res = f.current_btc + max(-band, min(band, drift))

        # Honest live-stage tag (the registry's static "brownian-bridge-v1" lied —
        # this reports what's ACTUALLY mapping raw->final right now).
        bridge_v = "bridge-v2" if self.q.bridge_t_dof < 1e6 else "bridge-v1"
        if using_v2:
            model_stage = (f"{self._v2_model.model_version} VALIDATED "
                           f"{candidate.horizon} LCB")
        elif mode == "VALIDATED" and v2_live_approved:
            model_stage = (
                f"{self._v2_model.model_version} RUNTIME ABSTAIN · "
                f"{abstain_reason}")
        elif candidate.available and mode == "SHADOW":
            model_stage = (f"{bridge_v} live · {self._v2_model.model_version} "
                           f"SHADOW {candidate.horizon}")
        elif self._sigmodel.active:
            model_stage = f"fitted-model n{self._sigmodel.n} · {bridge_v}"
        elif self._calib.active:
            model_stage = f"{bridge_v}+{self._calib.label}"
        else:
            model_stage = (f"{bridge_v} raw (calib "
                           f"{self._calib.n}/{self._calib.effective_min_samples})")

        pred = Prediction(
            market=market, current_btc=f.current_btc, distance=f.distance,
            expected_resolution=expected_res, p_up=p_up, p_down=p_down,
            confidence=confidence, expected_value=ev, ev_up=ev_up, ev_down=ev_down,
            prediction=prediction, trade_side=trade_side, bridge_p=bridge_p,
            ensemble_score=score, features=f, coherence=coherence,
            market_p_up=market_p, prior_p=prior_p, p_raw=raw_up, model_stage=model_stage,
            candidate_model=candidate,
            candidate_model_version=self._v2_model.model_version,
            candidate_model_run_id=self._v2_model.model_run_id,
            candidate_confidence=candidate_confidence,
            model_promotion_id=str(
                self._v2_model.metadata.get("promotion_id") or ""),
            model_features=model_features, sample_quality=sample_quality,
            decision_books=decision_books, accuracy_gate=accuracy_gate,
            using_validated_model=using_v2,
            model_live_approved=runtime_model_allowed,
            conservative_p_win=conservative_p,
            conservative_edge=conservative_edge,
            abstain_reason=abstain_reason,
            reasoning={
                "Momentum": f"{f.momentum:+.2f}",
                "Volatility": f"{f.volatility:.5f}/s (score {f.vol_score:+.2f})",
                "Spot Book": f"imbalance {f.ob_imbalance:+.2f}",
                "Trusted Flow": f"signal {f.trade_flow:+.2f} | buy {f.buyer_pressure:.0%} / sell {f.seller_pressure:.0%}",
                "Global Flow": (
                    f"breadth {f.global_flow_breadth:+.2f} | "
                    f"venues {f.global_flow_venues} | coverage {f.global_flow_coverage:.0%} | "
                    f"HHI {f.global_flow_concentration:.2f}"),
                "Global Perp Flow": f"{f.global_perp_flow:+.2f}",
                "PM Flow": f"{f.pm_flow:+.2f}",
                "Executable Cost": (
                    f"UP ask {pm_up:.3f} + fee {taker_fee_per_share(pm_up, fee_rate):.4f} | "
                    f"DOWN ask {pm_down:.3f} + fee {taker_fee_per_share(pm_down, fee_rate):.4f}"),
                "Cross-Exch": f"{f.cross_exchange:+.2f}",
                "Liquidity": f"${f.liquidity_usd:,.0f} (score {f.liquidity_score:.2f})",
                "Exchange Spread": f"${f.exchange_spread:,.2f}",
                "Regime": f.regime,
                "RSI": f"{f.rsi:.0f}",
                "MACD": f"{f.macd_score:+.2f} (slope {f.macd_slope:+.2f})",
                "EMA Align": f"{f.ema_alignment:+.2f}",
                "VWAP Dist": f"{f.vwap_distance:+.3%} (score {f.vwap_score:+.2f})",
                "ATR": f"${f.atr:,.1f} ({f.atr_pct:.3%})",
                "Volume": f"{f.volume_recent:.3f} BTC",
                "Delta Vol": f"{f.delta_volume:+.3f} BTC",
                "Whales": f"{f.whale_flow:+.2f} (n{f.whale_count})",
                "Trend 60/30/10s": f"{f.trend_60:+.2f} / {f.trend_30:+.2f} / {f.trend_10:+.2f}",
                "Accel 10s / Mom 5s": f"{f.accel_10:+.2f} / {f.mom_5:+.2f}",
                "Bridge P(UP)": f"{bridge_p:.1%}",
                "Market P(UP)": f"{market_p:.1%}" + ("" if pm_up_q is not None else " (bridge proxy)"),
                "Prior P(UP)": f"{prior_p:.1%}",
                "Raw P(UP)": f"{raw_up:.1%}",
                "Ensemble": f"{score:+.2f}",
                "Coherence": f"{coherence:.2f}",
                "Signal Model": (f"fitted (n={self._sigmodel.n})" if self._sigmodel.active
                                 else f"dormant (n={self._sigmodel.n}/{self._sigmodel.min_samples})"),
                "Calibration": self._calib.describe(),
                "V2 Candidate": (
                    f"P {candidate.p_up:.1%} [{candidate.lower_up:.1%}, "
                    f"{candidate.upper_up:.1%}] · {candidate.horizon or 'ABSTAIN'} · "
                    f"coverage {candidate.feature_coverage:.0%}"
                    if candidate.available else f"unavailable: {candidate.reason}"),
                "Conservative Edge": (
                    f"{conservative_edge:+.3f}" if conservative_edge is not None else "n/a"),
                "Expected Value": f"{ev:+.3f}",
                "Trade Side": (
                    f"{trade_side} (= prediction; opposite {max_ev_side} EV {max_ev:+.3f} ignored)"
                    if max_ev_side != prediction else f"{trade_side} (= prediction)"),
            },
        )
        decision_ns = time.monotonic_ns()
        metrics.observe_ns(
            "feature_calculation_to_decision",
            decision_ns - feature_end_ns)
        metrics.mark_decision(decision_ns)
        return pred

    def forecast_next_market(
            self, pred: Prediction, *, standby_market_id: str = "",
            standby_market_p_up: float | None = None, trusted: bool = False,
            readiness_reason: str = "") -> NextMarketOutlook:
        """Create an analysis-only forecast for the contiguous next window."""
        return build_next_market_outlook(
            pred,
            market_seconds=self.cfg.cycle.market_seconds,
            tilt_k=self.q.tilt_k,
            unvalidated_tilt_scale=self.q.unvalidated_tilt_scale,
            signal_validated=self._sigmodel.active,
            standby_market_id=standby_market_id,
            standby_market_p_up=standby_market_p_up,
            trusted=trusted,
            readiness_reason=readiness_reason,
        )

    def format_decision(self, p: Prediction) -> str:
        m = p.market
        mm, ss = divmod(int(max(m.seconds_remaining(), 0)), 60)
        lines = [
            "MARKET: BTC 5M",
            f"MARKET ID: {m.market_id}",
            f"EVENT ID: {m.event_id}",
            f"PRICE TO BEAT: {m.price_to_beat:,.2f}",
            f"CURRENT BTC: {p.current_btc:,.2f}",
            f"DISTANCE TO BEAT: {p.distance:+,.2f}",
            f"TIME REMAINING: {mm:02d}:{ss:02d}",
            f"EXPECTED RESOLUTION PRICE: {p.expected_resolution:,.2f}",
            f"YES (UP): {p.p_up:.0%}    NO (DOWN): {p.p_down:.0%}",
            f"UP PROBABILITY: {p.p_up:.0%}",
            f"DOWN PROBABILITY: {p.p_down:.0%}",
            f"CONFIDENCE: {p.confidence:.0%}",
            f"EXPECTED VALUE: {p.expected_value:+.3f}",
            f"EXPECTED EDGE: {p.expected_value:+.1%}",
            f"FINAL PREDICTION: {p.prediction}",
            f"TRADE SIDE: {p.trade_side}",
            "REASONING SUMMARY:",
        ]
        for k in ("Momentum", "Volatility", "Spot Book", "Trusted Flow",
                  "Liquidity", "Regime"):
            if k == "Liquidity":
                lines.append(f"  Liquidity: {p.reasoning.get('Liquidity', '')}")
            elif k == "Regime":
                lines.append(f"  Regime: {p.features.regime}")
            else:
                lines.append(f"  {k}: {p.reasoning.get(k, '')}")
        return "\n".join(lines)


if __name__ == "__main__":
    import asyncio
    import tempfile
    os.environ["QPX_SIMULATE"] = "1"
    # Throwaway DB so the self-test never writes to the live trading DB.
    os.environ.setdefault("QPX_DB_PATH", os.path.join(tempfile.gettempdir(), "qpx_selftest.db"))
    from data_department import DataDepartment
    from market_discovery_department import MarketDiscoveryDepartment

    async def _demo() -> None:
        dd = DataDepartment()
        await dd.start()
        await asyncio.sleep(2.5)
        market = await MarketDiscoveryDepartment(dd.data).discover()
        quant = QuantDepartment(dd.data)
        pred = quant.predict(market)
        print(quant.format_decision(pred))
        await dd.stop()

    asyncio.run(_demo())
