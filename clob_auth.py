"""Single CLOB L2-authentication path with an explicit signing boundary."""
from __future__ import annotations

from typing import Any


def configured_api_credentials(cfg: Any):
    """Return SDK credentials when all three pre-issued L2 values exist."""
    api_key = getattr(cfg, "pm_api_key", "")
    api_secret = getattr(cfg, "pm_api_secret", "")
    api_passphrase = getattr(cfg, "pm_api_passphrase", "")
    if not (api_key and api_secret and api_passphrase):
        return None
    from py_clob_client_v2.clob_types import ApiCreds
    return ApiCreds(
        api_key=str(api_key), api_secret=str(api_secret),
        api_passphrase=str(api_passphrase))


def configure_l2_auth(client: Any, cfg: Any, purpose: str) -> Any:
    """Attach L2 credentials, deriving them only after an explicit auth unlock.

    Pre-issued API credentials need no wallet signature. ``create_or_derive``
    performs an EIP-712 authentication signature and is therefore separately
    guarded even when the eventual API call is read-only.
    """
    creds = configured_api_credentials(cfg)
    if creds is None:
        from safety import guard_wallet_auth_signature
        guard_wallet_auth_signature(purpose)
        creds = client.create_or_derive_api_key()
    client.set_api_creds(creds)
    return creds


__all__ = ["configure_l2_auth", "configured_api_credentials"]
