"""Pytest bootstrap that isolates diagnostics from operational artifacts."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


_TEST_RUNTIME = Path(tempfile.gettempdir()) / f"qpx_pytest_{os.getpid()}"
os.environ.update({
    "BOT_MODE": "DRY_RUN",
    "QPX_ALLOW_LIVE": "0",
    "QPX_ALLOW_WALLET_AUTH": "0",
    "QPX_DB_PATH": str(_TEST_RUNTIME / "pytest.db"),
    "QPX_LOG_DIR": str(_TEST_RUNTIME / "logs"),
    "MIN_EDGE": "0.02",
    "MIN_CONFIDENCE": "0.55",
    "QPX_CONF_FLOOR": "0.50",
    "QPX_EDGE_OPEN": "0.06",
})
for _key, _value in {
    "QPX_SIMULATE": "1",
    "QPX_MARKET_SECONDS": "4",
    "QPX_TRADE_OPEN": "3",
    "QPX_TRADE_CLOSE": "1",
    "QPX_LOCK": "1",
    "QPX_GRACE": "1",
    "QPX_SETTLE_LAG": "2",
    "QPX_SETTLE_POLL": "1",
    "QPX_TRADE_POLL": "1",
    "QPX_SCALEIN": "0",
    # Neutralize a developer's local .env so tests stay hermetic: the tiny
    # test markets (4s) would otherwise clash with a real early-entry setting.
    "QPX_FORCE_ENTRY_AFTER": "0",
    "QPX_DRY_RUN_FORCE_TRADE": "0",
    # Legacy lifecycle tests use four-second synthetic markets. Dedicated
    # pipeline tests exercise the fail-closed requirement explicitly. Both
    # gates are opted out of by name so neither is disabled by accident.
    "QPX_REQUIRE_PREPARED_MARKET": "0",
    "QPX_REQUIRE_SYNCHRONIZED_SAMPLE": "0",
    "QPX_STARTUP_WARMUP_SEC": "0",
    "QPX_NEXT_PREP_LEAD_SEC": "4",
    "QPX_NEXT_PREP_POLL_SEC": "0.25",
    "QPX_NEXT_PREP_BOOK_MAX_AGE": "2",
    "QPX_NEXT_PREP_HTTP_TIMEOUT": "1",
}.items():
    os.environ[_key] = _value
