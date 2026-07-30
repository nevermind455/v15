"""
live_balance.py — READ-ONLY fetch of the account's real Polymarket USDC balance.

Used at startup (main.py) in LIVE_TRADING to SEED the bot's bankroll from actual
capital instead of the static STARTING_BANKROLL, so position sizing and the risk
breakers (daily-loss / drawdown) gate on real money.

Safety: the balance endpoint is read-only. Pre-issued L2 credentials require no
signature; deriving missing L2 credentials may create a wallet authentication
signature and therefore requires ``QPX_ALLOW_WALLET_AUTH=1`` (or the live key).
It never signs an order, places, or cancels one. Any failure returns ``None``.
"""
from __future__ import annotations

import math
import threading
from typing import Optional

from logger import get_logger

log = get_logger("system")

_BALANCE_CLIENT = None
_BALANCE_CLIENT_LOCK = threading.Lock()


def fetch_live_usdc_balance() -> Optional[float]:
    """Return the account's USDC collateral balance in dollars, or None on any
    failure (missing creds, import error, network/auth error)."""
    from config import get_config
    cfg = get_config()
    if (not cfg.pm_private_key
            or (cfg.pm_signature_type in (1, 2, 3) and not cfg.pm_funder)):
        log.warning("[balance] missing credentials/funder for signature type %s — "
                    "cannot read live balance", cfg.pm_signature_type)
        return None
    try:
        from py_clob_client_v2.client import ClobClient
        from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams

        global _BALANCE_CLIENT
        with _BALANCE_CLIENT_LOCK:
            st = cfg.pm_signature_type
            if _BALANCE_CLIENT is None:
                kwargs = {"key": cfg.pm_private_key, "chain_id": 137,
                          "signature_type": st}
                if cfg.pm_funder:
                    kwargs["funder"] = cfg.pm_funder
                client = ClobClient(cfg.feeds.polymarket_clob_rest, **kwargs)
                from clob_auth import configure_l2_auth
                configure_l2_auth(
                    client, cfg, "read-only balance authentication")
                _BALANCE_CLIENT = client
            # The SDK client isn't documented as thread-safe. Keep one narrow
            # lock around its read so startup/refresh calls reuse auth and pools
            # without overlapping one another.
            bal = _BALANCE_CLIENT.get_balance_allowance(
                BalanceAllowanceParams(
                    asset_type=AssetType.COLLATERAL, signature_type=st))
        raw = bal.get("balance") if isinstance(bal, dict) else bal
        usd = float(raw) / 1e6           # CLOB collateral is 6-decimal USDC base units
        return usd if math.isfinite(usd) and usd >= 0.0 else None
    except Exception as exc:  # noqa: BLE001 — a balance read must never break startup
        log.error("[balance] live USDC read failed: %s: %s", type(exc).__name__, exc)
        return None


if __name__ == "__main__":
    b = fetch_live_usdc_balance()
    print(f"live USDC balance: {'$%.2f' % b if b is not None else 'unavailable'}")
