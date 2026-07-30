"""Coverage for the dark quant theme and the live share-price readout."""
from __future__ import annotations

import re
from types import SimpleNamespace

import dashboard_department as dd
from dashboard_department import DashboardDepartment


def _hex_to_luma(value: str) -> float:
    value = value.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_panel_background_is_black_with_light_ink():
    assert dd.Q_BG == "#000000"
    assert _hex_to_luma(dd.Q_INK) > 0.6
    assert _hex_to_luma(dd.Q_BG_ALT) < 0.15


def test_chip_ink_stays_dark_for_the_light_badge_backgrounds():
    """*_SOFT tones are chip BACKGROUNDS. Printing the light body ink on them
    would be unreadable, so chips must use the dark chip ink instead."""
    assert _hex_to_luma(dd.Q_CHIP_INK) < 0.15
    for soft in (dd.Q_GREEN_SOFT, dd.Q_RED_SOFT, dd.Q_GOLD_SOFT):
        assert _hex_to_luma(soft) > 0.6


def test_no_badge_prints_body_ink_on_a_pastel_background():
    with open(dd.__file__.replace(".pyc", ".py"), encoding="utf-8") as source_file:
        source = source_file.read()
    offenders = re.findall(r"\{Q_INK\} on \{(Q_\w*SOFT|bg)\}", source)
    assert offenders == [], f"light-on-light contrast bug: {offenders}"


def _line(up, down, up_fresh=True, down_fresh=True):
    stub = SimpleNamespace(data=SimpleNamespace(
        pm_up_price=up, pm_down_price=down,
        pm_book_is_fresh=lambda side, age: up_fresh if side == "UP" else down_fresh))
    return DashboardDepartment._share_price_line(stub)


def test_both_sides_are_always_shown():
    out = _line(0.532, 0.471)
    assert "UP" in out and "0.532" in out
    assert "DOWN" in out and "0.471" in out


def test_stale_quote_is_marked_and_dimmed():
    out = _line(0.532, 0.471, down_fresh=False)
    assert "0.471*" in out
    assert "0.532*" not in out


def test_missing_quotes_do_not_raise():
    assert "—" in _line(None, None)
    assert "0.532" in _line(0.532, None)


def test_parity_sum_is_flagged_only_when_it_drifts():
    assert dd.Q_GOLD not in _line(0.532, 0.471)     # sums to 1.003 - fine
    assert dd.Q_GOLD in _line(0.640, 0.470)         # sums to 1.110 - suspect


def test_price_line_survives_a_broken_freshness_probe():
    def boom(_side, _age):
        raise RuntimeError("book probe failed")

    stub = SimpleNamespace(data=SimpleNamespace(
        pm_up_price=0.5, pm_down_price=0.5, pm_book_is_fresh=boom))
    # Rendering must degrade to "stale", never propagate into the render loop.
    assert "0.500*" in DashboardDepartment._share_price_line(stub)
