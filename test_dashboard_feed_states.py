from dashboard_department import DashboardDepartment, Q_GOLD_SOFT, Q_GREEN_SOFT, Q_RED_SOFT


def _snap(chainlink="DISCONNECTED", coinbase="DISCONNECTED", polymarket="WAITING"):
    return {"feeds": {"chainlink": chainlink, "coinbase": coinbase, "polymarket": polymarket}}


def test_core_startup_is_not_reported_as_pass_or_warming_zero():
    state, bg = DashboardDepartment._core_feed_state(_snap())
    assert state == "STARTING"
    assert bg == Q_GOLD_SOFT


def test_core_pass_requires_all_three_live():
    state, bg = DashboardDepartment._core_feed_state(_snap("LIVE", "LIVE", "LIVE"))
    assert state == "PASS"
    assert bg == Q_GREEN_SOFT


def test_core_offline_is_explicit():
    state, bg = DashboardDepartment._core_feed_state(
        _snap("DISCONNECTED", "DISCONNECTED", "DISCONNECTED"))
    assert state == "OFFLINE"
    assert bg == Q_RED_SOFT


# --- precedence: the partial/degraded matrix the original three tests missed --

def test_partial_coverage_is_degraded_not_offline():
    """OFFLINE means every core transport is down. Two of three live is a
    warning, and reporting it as a total outage cried wolf."""
    state, bg = DashboardDepartment._core_feed_state(
        _snap("LIVE", "LIVE", "DISCONNECTED"))
    assert state == "DEGRADED"
    assert bg == Q_GOLD_SOFT


def test_partial_coverage_while_one_feed_reconnects_is_still_degraded():
    state, _bg = DashboardDepartment._core_feed_state(
        _snap("LIVE", "LIVE", "CONNECTING"))
    assert state == "DEGRADED"


def test_stale_outranks_connecting():
    """A stale feed is reconnected immediately, so it sits in CONNECTING moments
    later. Checking CONNECTING first hid the common degraded path as warm-up."""
    state, bg = DashboardDepartment._core_feed_state(
        _snap("LIVE", "STALE", "CONNECTING"))
    assert state == "STALE"
    assert bg == Q_RED_SOFT


def test_a_bad_outage_is_never_reported_as_warming_up():
    state, _bg = DashboardDepartment._core_feed_state(
        _snap("STALE", "STALE", "CONNECTING"))
    assert state == "STALE"


def test_warm_up_is_credible_briefly():
    state, _bg = DashboardDepartment._core_feed_state(
        _snap("CONNECTING", "CONNECTING", "WAITING"), 5.0)
    assert state == "STARTING"


def test_warm_up_stops_being_credible_and_escalates():
    """A permanent reconnect loop is an outage that happens to be retrying; it
    must not sit gold for a whole session."""
    state, bg = DashboardDepartment._core_feed_state(
        _snap("CONNECTING", "CONNECTING", "WAITING"), 90.0)
    assert state == "OFFLINE"
    assert bg == Q_RED_SOFT


def test_escalation_is_opt_in_so_the_function_stays_pure():
    state, _bg = DashboardDepartment._core_feed_state(
        _snap("CONNECTING", "CONNECTING", "WAITING"))
    assert state == "STARTING"


def test_status_matching_is_case_insensitive():
    state, _bg = DashboardDepartment._core_feed_state(_snap("live", "live", "live"))
    assert state == "PASS"


def test_warm_up_clock_latches_and_resets_on_recovery():
    """A feed that flaps in and out of warm-up must restart the clock rather
    than accumulating toward the escalation threshold."""
    import time

    dash = DashboardDepartment.__new__(DashboardDepartment)
    dash._core_starting_since = None
    warming = _snap("CONNECTING", "CONNECTING", "WAITING")
    healthy = _snap("LIVE", "LIVE", "LIVE")

    first = dash._core_starting_elapsed(warming)
    time.sleep(0.02)
    second = dash._core_starting_elapsed(warming)
    assert first is not None and second > first

    assert dash._core_starting_elapsed(healthy) is None
    assert dash._core_starting_since is None

    restarted = dash._core_starting_elapsed(warming)
    assert restarted < second
