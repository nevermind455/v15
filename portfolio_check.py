"""
portfolio_check.py — READ-ONLY Polymarket account probe for QUANTUM PRIME X.

Answers one question: can the bot authenticate with YOUR credentials and read
YOUR Polymarket portfolio (USDC balance, open orders, positions)?

Safety: this script never signs an order, places a trade, cancels, or moves
funds. Read endpoints use pre-issued L2 credentials when available. Deriving
missing credentials creates a wallet authentication signature and requires
``QPX_ALLOW_WALLET_AUTH=1``; the real-order key remains independent.

Usage:
    python portfolio_check.py
"""
from __future__ import annotations

import json
import math
import os
import urllib.parse
import urllib.request

from config import get_config, now_et

# Public Polymarket Data API (read-only, keyed by wallet address). Overridable.
DATA_API = os.getenv("POLYMARKET_DATA_API", "https://data-api.polymarket.com")


def _mask(s: str) -> str:
    """Show a credential is present without ever printing its full value."""
    if not s:
        return "(empty)"
    return f"{s[:6]}…{s[-4:]} (len {len(s)})" if len(s) > 12 else "(set)"


def _to_float(raw) -> float:
    """CLOB collateral balance is in 6-decimal USDC base units → dollars."""
    try:
        value = float(raw) / 1e6
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _usdc(raw) -> str:
    return f"${_to_float(raw):,.2f}"


def _get_positions(address: str) -> list | dict:
    parsed = urllib.parse.urlsplit(str(DATA_API))
    if (parsed.scheme.lower() != "https" or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.fragment):
        raise ValueError("POLYMARKET_DATA_API must be a credential-free HTTPS endpoint")
    base = urllib.parse.urlunsplit(
        ("https", parsed.netloc, parsed.path.rstrip("/"), "", ""))
    query = urllib.parse.urlencode({"user": str(address), "sizeThreshold": "0.1"})
    url = f"{base}/positions?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "qpx-portfolio-check"})
    # DATA_API is restricted to credential-free HTTPS by the checks above.
    with urllib.request.urlopen(req, timeout=15) as response:  # nosec B310
        raw = response.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Polymarket positions response exceeds 8 MiB")
    return json.loads(raw.decode("utf-8"))


def _position_rows(payload) -> list[dict]:
    """Normalize public API payloads without trusting their JSON shape."""
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = payload.get("positions", [])
    else:
        return []
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def get_redeemable_positions(address: str) -> list[dict]:
    """Read-only list of positions Polymarket marks redeemable."""
    rows = _position_rows(_get_positions(address))
    return [p for p in rows if isinstance(p, dict) and p.get("redeemable") is True]


def main() -> None:
    cfg = get_config()
    print("=" * 66)
    print(f"QUANTUM PRIME X — POLYMARKET PORTFOLIO READ CHECK  "
          f"{now_et().strftime('%Y-%m-%d %H:%M:%S ET')}")
    print("=" * 66)
    print("READ-ONLY: never signs an order, cancels, or moves funds.\n")

    # 1) credentials present? EOA reads need only the key; proxy/deposit wallet
    # reads also need their funder address.
    print("Credentials (loaded from .env):")
    print(f"  PRIVATE_KEY    : {_mask(cfg.pm_private_key)}")
    print(f"  FUNDER_ADDRESS : {cfg.pm_funder or '(empty)'}")
    print(f"  API_KEY        : {_mask(cfg.pm_api_key)}")
    missing = ["POLYMARKET_PRIVATE_KEY"] if not cfg.pm_private_key else []
    if missing:
        print(f"\n  [BLOCKED] missing required values: {', '.join(missing)}")
        print("  Put your (rotated) credentials in .env, then re-run. Reading your")
        print("  portfolio needs POLYMARKET_PRIVATE_KEY; proxy/deposit wallets also")
        print("  need POLYMARKET_FUNDER_ADDRESS.")
        return

    # 2+3) authenticate and read USDC balance across wallet/signature types.
    # Polymarket funds usually sit in a PROXY wallet (the funder address), which
    # needs the matching signature_type — 0=EOA, 1=email/Magic, 2=browser/Safe,
    # 3=POLY_1271 deposit wallet.
    # We probe each and report the balance so the correct one is obvious. (If you
    # set POLYMARKET_SIGNATURE_TYPE in .env, that's the one the bot will use.)
    from py_clob_client_v2.client import ClobClient
    from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams
    from clob_auth import configure_l2_auth

    sig_types = {0: "EOA (key holds funds)",
                 1: "email / Magic proxy",
                 2: "browser proxy / Safe",
                 3: "POLY_1271 deposit wallet"}
    print("\nProbing wallet/signature types (funds usually live in a proxy):")
    best = None
    for st, label in sig_types.items():
        if st in (1, 2, 3) and not cfg.pm_funder:
            print(f"  signature_type={st} ({label:<24}) -> skipped: FUNDER_ADDRESS missing")
            continue
        try:
            kwargs = {"key": cfg.pm_private_key, "chain_id": 137,
                      "signature_type": st}
            if cfg.pm_funder:
                kwargs["funder"] = cfg.pm_funder
            client = ClobClient(cfg.feeds.polymarket_clob_rest, **kwargs)
            configure_l2_auth(
                client, cfg, f"portfolio probe signature_type={st}")
            bal = client.get_balance_allowance(
                BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=st))
            raw = bal.get("balance") if isinstance(bal, dict) else bal
            print(f"  signature_type={st} ({label:<22}) -> USDC {_usdc(raw)}")
            if best is None and _to_float(raw) > 0:
                best = (st, label, client)
        except Exception as exc:  # noqa: BLE001
            print(f"  signature_type={st} ({label:<22}) -> error: {type(exc).__name__}: {exc}")

    if best is None:
        print("\n  All signature types returned $0 (or errored). If you DEFINITELY have")
        print("  a USDC balance, the likely cause is a wrong FUNDER_ADDRESS — it must be")
        print("  your Polymarket DEPOSIT/proxy address (Profile -> Deposit), not your EOA.")
        print("  (A cash-only account shows 0 positions but should still show USDC here.)")
        return

    st, label, client = best
    print(f"\n  [FOUND] balance visible with signature_type={st} ({label}).")
    print(f"  -> add  POLYMARKET_SIGNATURE_TYPE={st}  to .env so the bot uses it too.")

    # 4) open orders
    try:
        orders = client.get_open_orders()
        n = len(orders) if hasattr(orders, "__len__") else orders
        print(f"  open orders    : {n}")
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] open-orders read failed: {type(exc).__name__}: {exc}")

    # 5) positions via public Data API (keyed by funder/proxy address)
    if not cfg.pm_funder:
        print("  positions      : skipped (EOA mode has no FUNDER_ADDRESS configured)")
        print("\n  Done. The CLOB balance read above verifies account access.")
        return
    try:
        rows = _position_rows(_get_positions(cfg.pm_funder))
        redeemable = [p for p in rows if isinstance(p, dict) and p.get("redeemable") is True]
        print(f"  positions      : {len(rows)} open")
        for p in rows[:10]:
            title = (p.get("title") or p.get("asset") or "?")[:40]
            size = p.get("size", "?")
            cur = p.get("curPrice", p.get("currentPrice", "?"))
            print(f"      • {title:<40} size={size} @ {cur}")
        if len(rows) > 10:
            print(f"      … and {len(rows) - 10} more")
        print(f"  redeemable     : {len(redeemable)}")
        if redeemable:
            value = 0.0
            for p in redeemable:
                try:
                    value += float(p.get("currentValue") or 0)
                except (TypeError, ValueError):
                    pass
            print(f"  [ACTION] Redeem resolved winning positions in Polymarket "
                  f"(reported value ~${value:,.2f}). The bot never moves funds "
                  "without an explicit wallet action.")
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] positions read failed: {type(exc).__name__}: {exc}")

    print("\n  Done. If balance/positions printed above, the bot can read your"
          " portfolio.")


if __name__ == "__main__":
    main()
