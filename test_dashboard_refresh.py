import time

import dashboard_department as dd
from dashboard_department import DashboardDepartment


def test_refresh_rate_defaults_and_clamps(monkeypatch):
    monkeypatch.delenv("QPX_DASH_REFRESH_HZ", raising=False)
    assert DashboardDepartment._configured_refresh_hz() == 8.0

    monkeypatch.setenv("QPX_DASH_REFRESH_HZ", "1")
    assert DashboardDepartment._configured_refresh_hz() == 2.0

    monkeypatch.setenv("QPX_DASH_REFRESH_HZ", "99")
    assert DashboardDepartment._configured_refresh_hz() == 12.0

    monkeypatch.setenv("QPX_DASH_REFRESH_HZ", "not-a-number")
    assert DashboardDepartment._configured_refresh_hz() == 8.0

    monkeypatch.setenv("QPX_DASH_REFRESH_HZ", "nan")
    assert DashboardDepartment._configured_refresh_hz() == 8.0


def test_display_cache_avoids_per_frame_io():
    dash = DashboardDepartment.__new__(DashboardDepartment)
    dash._display_cache = {}
    calls = []

    def load():
        calls.append(True)
        return 42

    assert dash._cached_display("answer", 10.0, load, 0) == 42
    assert dash._cached_display("answer", 10.0, load, 0) == 42
    assert len(calls) == 1


def test_display_cache_keeps_prior_value_on_transient_error():
    dash = DashboardDepartment.__new__(DashboardDepartment)
    dash._display_cache = {"answer": (0.0, 42)}
    assert dash._cached_display(
        "answer", 0.0, lambda: (_ for _ in ()).throw(RuntimeError("busy")), 0
    ) == 42


def test_safe_render_keeps_last_good_frame(monkeypatch):
    dash = DashboardDepartment.__new__(DashboardDepartment)
    dash._last_renderable = "stable frame"
    dash._last_render_error_at = time.monotonic()
    dash._last_error = "—"
    monkeypatch.setattr(
        dash, "render", lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert dash._safe_render() == "stable frame"
    assert "dashboard render" in dash._last_error
