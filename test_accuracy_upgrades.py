"""Coverage for the adaptive book sampler and the extended design matrix."""
from __future__ import annotations

from types import SimpleNamespace

import conftest  # noqa: F401 - test-runtime bootstrap before project imports
del conftest

from quant_department import (_EXTENDED_KEYS, _SignalModel, _SIGNAL_KEYS,
                              extended_signal_values)
from scheduler import Scheduler


def _sampler_delay(secs, coarse=10.0, fine=1.0, window=60.0):
    stub = SimpleNamespace(
        _active_market=None if secs is None
        else SimpleNamespace(seconds_remaining=lambda: secs))
    return Scheduler._snapshot_delay(stub, coarse, fine, window)


def test_sampler_is_fine_grained_only_inside_the_final_window():
    assert _sampler_delay(300.0) == 10.0
    assert _sampler_delay(61.0) == 10.0
    assert _sampler_delay(60.0) == 1.0
    assert _sampler_delay(5.0) == 1.0


def test_sampler_falls_back_to_coarse_without_a_market_or_after_expiry():
    assert _sampler_delay(None) == 10.0
    assert _sampler_delay(-1.0) == 10.0


def test_disabling_the_fine_phase_restores_a_flat_cadence():
    assert _sampler_delay(5.0, fine=0.0) == 10.0
    assert _sampler_delay(5.0, window=0.0) == 10.0


def test_extended_values_are_squashed_into_range():
    values = extended_signal_values({
        "macd_slope": 5.0,               # already bounded -> clamped
        "vwap_distance": 0.05,           # scaled
        "model_features": {"perp_basis_bps": 5000.0, "funding_rate": -0.01},
    })
    assert set(values) == set(_EXTENDED_KEYS)
    assert all(-1.0 <= v <= 1.0 for v in values.values())
    assert values["macd_slope"] == 1.0
    assert values["perp_basis_bps"] > 0.99
    assert values["funding_rate"] < -0.99


def test_missing_extended_columns_default_to_zero_not_dropped():
    values = extended_signal_values({})
    assert values == {key: 0.0 for key in _EXTENDED_KEYS}


def _legacy_row():
    """A historical row logged before any extended column existed."""
    row = {key: 0.1 for key in _SIGNAL_KEYS}
    row.update(bridge_p=0.55, market_p_up=0.52)
    return row


def test_legacy_rows_still_train_when_extended_columns_are_enabled():
    plain = _SignalModel()
    widened = _SignalModel(extended=_EXTENDED_KEYS)

    base = plain._design_row(_legacy_row())
    wide = widened._design_row(_legacy_row())

    assert base is not None
    # The critical property: enabling a column must not drop historical rows.
    assert wide is not None
    assert len(wide) == len(base) + len(_EXTENDED_KEYS)
    # Core signals and the bridge/market anchors keep their meaning.
    assert wide[:len(_SIGNAL_KEYS)] == base[:len(_SIGNAL_KEYS)]
    assert wide[-2:] == base[-2:]


def test_a_row_missing_a_core_signal_is_still_rejected():
    incomplete = _legacy_row()
    del incomplete["momentum"]
    assert _SignalModel(extended=_EXTENDED_KEYS)._design_row(incomplete) is None
