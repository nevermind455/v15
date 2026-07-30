"""
safety.py — Hard execution safety locks for QUANTUM PRIME X.

Guarantees that no real order/cancellation can occur unless the operator opts in
with ``QPX_ALLOW_LIVE=1``. Wallet authentication signatures used to derive L2
API credentials are also blocked unless either live trading is enabled or the
separate read-only authentication key ``QPX_ALLOW_WALLET_AUTH=1`` is set.

Any attempt to reach a real-order path while locked raises RealOrderBlocked,
which the caller must NOT swallow — it aborts the order and is logged loudly.
"""
from __future__ import annotations

import os

from logger import get_logger

log = get_logger("system")
err = get_logger("error")


class RealOrderBlocked(RuntimeError):
    """Raised when a real-money action is attempted while the safety lock is on."""


class WalletAuthBlocked(RuntimeError):
    """Raised before an implicit wallet authentication signature."""


def live_allowed() -> bool:
    """Real trading is OFF unless QPX_ALLOW_LIVE=1 is explicitly set."""
    return os.getenv("QPX_ALLOW_LIVE", "0") == "1"


def force_dry_run() -> bool:
    """If set, the bot must run DRY_RUN regardless of BOT_MODE."""
    return os.getenv("QPX_FORCE_DRY_RUN", "0") == "1"


def wallet_auth_allowed() -> bool:
    """Allow a read-only L1 authentication signature only by explicit opt-in."""
    return live_allowed() or os.getenv("QPX_ALLOW_WALLET_AUTH", "0") == "1"


def guard_wallet_auth_signature(action: str = "derive L2 API credentials") -> None:
    if not wallet_auth_allowed():
        msg = (f"SAFETY LOCK: wallet authentication signature '{action}' BLOCKED "
               "(set QPX_ALLOW_WALLET_AUTH=1 for read-only authentication, or "
               "provide pre-issued POLYMARKET_API_* credentials).")
        err.error(msg)
        raise WalletAuthBlocked(msg)
    log.warning("Wallet authentication signature '%s' explicitly allowed.", action)


def guard_real_order(action: str = "order") -> None:
    """Abort any real-money action unless live is explicitly allowed.

    Call this BEFORE order signing / submission / cancellation. When the
    lock is engaged it raises RealOrderBlocked (must not be caught by execution).
    """
    if not live_allowed():
        msg = (f"SAFETY LOCK: real-order action '{action}' BLOCKED — live trading "
               f"disabled (set QPX_ALLOW_LIVE=1 to enable). No order was submitted.")
        err.error(msg)
        raise RealOrderBlocked(msg)
    log.warning("SAFETY LOCK released: real-order action '%s' ALLOWED "
                "(QPX_ALLOW_LIVE=1) — REAL CAPITAL AT RISK.", action)


def safety_status() -> dict:
    return {
        "live_allowed": live_allowed(),
        "force_dry_run": force_dry_run(),
        "real_orders": "ENABLED" if live_allowed() else "BLOCKED",
        "wallet_auth_signatures": (
            "ENABLED" if wallet_auth_allowed() else "BLOCKED"),
    }


if __name__ == "__main__":
    print("safety status:", safety_status())
    try:
        guard_real_order("post_order")
        print("guard did NOT raise (live allowed)")
    except RealOrderBlocked as e:
        print("guard raised as expected:", str(e)[:60], "...")
