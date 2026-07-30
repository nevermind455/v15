# Security & Reliability Patches — QUANTUM PRIME X

Applied following the adversarial security audit of `btcv2-main.zip`. All eight
confirmed findings are addressed. The changes are minimal, fail-closed, and were
verified against the full test suite (209 tests) plus a synthetic DRY_RUN
lifecycle with `PRAGMA quick_check = ok`.

## Files changed

| File | Finding(s) | Summary |
|------|-----------|---------|
| `execution_department.py` | H-2, M-1, M-3 | Pre-sign balance recheck; preserve genuine-zero fill fields; warm-up defer_exec capability check |
| `main.py` | M-2 | Refuse LIVE_TRADING if `.env` is group/world accessible |
| `market_discovery_department.py` | H-1 | Reject large (unauthenticated) clock-offset jumps |
| `settlement_department.py` | L-3 | Explicit None-handling in PnL |
| `data_department.py` | L-1 | Explicit WebSocket `max_size` cap |

L-2 (single-instance guard is per-host) is documented as an operational
constraint — keep the database on local disk and run one instance per host; the
`order_intents` `BEGIN IMMEDIATE` lock already prevents duplicate live orders.

## Findings addressed

- **H-1 (CWE-345)** — The bot's clock is anchored to an unauthenticated HTTP
  `Date` header. The accepted drift band was narrowed from 1s–86400s to
  1s–300s; a larger jump is logged and NOT applied until confirmed against an
  authenticated time source. Prevents an attacker (or a bad proxy/CDN) from
  skewing the market countdown, entry-window gating, or the near-expiry snipe.

- **H-2 (CWE-367 TOCTOU)** — Balance/allowance were read once before the order
  attempt loop and reused across signing. Balance is now re-read immediately
  before **each** `create_market_order`, and the order is refused (fail-closed,
  intent marked FAILED) if the wallet can no longer cover it. Mirrors the
  existing pre-sign order-book re-check.

- **M-1 (CWE-480)** — `price/size/shares` after a fill used a truthy `or`
  fallback, which would silently substitute the pre-fill requested value if a
  fill legitimately reported `0.0`. Replaced with explicit `is None` checks in
  both `execute()` and `add_to_position()`. Fees keep their correct `0.0`
  default via explicit None handling.

- **M-2 (CWE-732)** — `.env` holds the private key and the `QPX_ALLOW_LIVE`
  gate. Live startup now refuses to run if `.env` exists and is group/world
  readable or writable (POSIX), directing the operator to `chmod 600 .env`.

- **M-3 (CWE-477)** — The `defer_exec` fast path is probed by runtime signature
  inspection. `warm_live_client()` now verifies the capability at startup and
  logs a clear warning if the installed SDK lacks it, so a slow-polling
  degradation is visible before the first live order rather than mid-trade.

- **L-1 (CWE-770)** — WebSocket connections relied on the `websockets` library's
  default `max_size`. An explicit 4 MiB cap is now set so oversized frames are
  rejected deterministically regardless of library defaults.

- **L-3 (CWE-480)** — Settlement PnL used `m["size_usd"] or 0.0`; now uses
  explicit None handling for consistency with M-1 (no behavioural change for
  real data, removes the latent trap).

## Verification performed on the patched tree

- `python -m py_compile *.py` — OK
- `pyflakes` on all changed files — clean
- Test suites: `test_quantum_prime_x` 121, `test_model_v2` 12,
  `test_global_flow` 16, `test_release_hardening` 32, `test_sync_hardening` 28,
  `test_dry_run_forced_entry` — all pass (209 total)
- Synthetic DRY_RUN lifecycle + graceful SIGTERM — clean; `PRAGMA quick_check = ok`
- Targeted checks: M-2 blocks a 0644 `.env` and passes 0600; H-1 rejects a 3600s
  skew but applies a legitimate 45s drift
- `bandit` — no new issues introduced (only pre-existing false positives remain)

## Before enabling LIVE_TRADING

1. Ensure `.env` is `chmod 600` and owned by the `qpx` service user.
2. Confirm the deployed `py-clob-client-v2` is exactly `1.1.0` and that the
   startup log does not warn about a missing `defer_exec`.
3. Keep the SQLite database on local disk (not a network mount).
4. Smoke-test the live path on a throwaway wallet with a tiny balance and
   `QPX_LIVE_ORDER_ATTEMPTS=1` before scaling.

See the full audit report for the trust-boundary map, per-finding detail, and
the residual-risk register.
