# Safety and correctness update — 2026-07-14

This update focuses on failure modes that could change a real-money position or
make reported performance misleading. It does not claim the strategy is
profitable, and it does not remove the need for supervised paper/live testing.

## Corrected weaknesses

1. **Frozen Polymarket order book** — the market WebSocket parser now applies
   official `price_change.price_changes[]` level updates, removes zero-size
   levels, handles `best_bid_ask`, requests custom events, and does not coalesce
   away incremental book messages.
2. **Duplicate orders after a timeout** — every live submission is journaled in
   `order_intents` before `post_order`. The canonical V2 EIP-712 order hash is
   derived and committed before the HTTP submission, so even a lost response has
   a queryable order ID. Timeout/connection/5xx/delayed outcomes become
   `UNKNOWN`/`PENDING`, are never blindly retried, block the market, and are
   reconciled by that ID during runtime and after restart. If hash derivation is
   unavailable, submission is refused before capital is touched.
3. **FAK partial fill recorded as full** — FOK is now the default. If FAK is
   explicitly selected, actual making/taking or matched-size fields determine
   the position. An unquantified FAK match remains unresolved instead of being
   called a full fill.
4. **Midpoint EV overstated executable edge** — prediction uses the buy ask and
   taker-fee curve. The final guard walks visible asks, calculates order-size
   VWAP, reduces size to depth, and derives a maximum price that preserves the
   configured minimum net edge.
5. **Fees omitted from PnL** — market fee metadata is captured with a
   conservative configurable fallback; estimated fees flow through fills,
   positions, settlement, and portfolio money accounting.
6. **Premature settlement** — `closed=true` is no longer resolution proof.
   Explicit resolved/finalized status, winning outcome, or winning asset is
   required. Explicit 50/50 resolution is handled as a half-dollar payout.
7. **Synthetic backtest presented silently** — research now refuses to invent
   a series by default. `--synthetic` is a clearly labelled smoke demo. Runtime
   records a low-frequency primary-price series for later real-data research.
8. **Single-venue order flow** — public aggressor trades from seven spot venues
   are normalized to BTC and timestamp-aligned. The signal balances per-venue
   imbalance with reliability/freshness/latency/activity weights, rejects stale,
   duplicate and outlier prints, and requires a fresh multi-venue quorum. Binance
   Futures and Deribit form a separate perpetual-flow feature.
9. **Blocking CLOB calls on the feed loop** — live client calls run off the
   asyncio loop with timeouts. A timed-out submission is still treated as
   ambiguous because cancelling a worker wait cannot cancel a server request.
10. **Redeemable proceeds could go unnoticed** — LIVE mode performs a read-only
    redemption check and logs an action warning. `portfolio_check.py` reports
    redeemable positions. Redemption remains an explicit wallet action.
11. **Unbounded dependency upgrades** — compatibility upper bounds were added,
    and the audited CLOB v2 client API is pinned.

## Deliberate safety choices

- Live orders still require both `BOT_MODE=LIVE_TRADING` and `QPX_ALLOW_LIVE=1`.
- Default live order type is `FOK`; default submission attempts is one.
- An unresolved order blocks only its market but settlement for that market is
  deferred so a possible fill cannot be erased as `N/A`.
- Automatic redemption is not enabled: proxy/EOA signing and on-chain fund
  movement require a separately reviewed implementation and explicit consent.

## Validation

Run from the project directory:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m py_compile *.py
PYTHONDONTWRITEBYTECODE=1 python -B test_quantum_prime_x.py
PYTHONDONTWRITEBYTECODE=1 python -B test_model_v2.py
PYTHONDONTWRITEBYTECODE=1 python -B test_global_flow.py
PYTHONDONTWRITEBYTECODE=1 python -B test_release_hardening.py
PYTHONDONTWRITEBYTECODE=1 python -B test_sync_hardening.py
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q
```

The updated suite includes regression reproductions for incremental CLOB book
updates, partial fills, ambiguous submission idempotency, ask/fee-aware edge,
strict resolution, 50/50 payout, durable intent blocking, multi-venue flow
normalization/quality gates, telemetry capture, and synthetic-data opt-in.

## Remaining limitations

- Seven public spot venues are still not literal worldwide volume: private OTC,
  internalized/dark flow, and licensed feeds such as CME are not available from
  these public WebSockets and are not fabricated.
- Public API schemas and fee schedules can change; rerun the network preflight
  and a supervised paper session after dependency or exchange API changes.
- The strategy still needs a statistically adequate, out-of-sample real dataset
  including recorded CLOB depth. Passing software tests is not evidence of an
  exploitable trading edge.
- Read-only redemption alerts do not turn resolved tokens into USDC; the wallet
  owner must redeem them.

## Model/data upgrade added after the live-loss review

12. **No reconstructable event dataset** — `event_recorder.py` now captures
    normalized spot, Chainlink, Polymarket L2, discovery/PTB, fee, lifecycle,
    settlement, optional derivatives, and authenticated user-order events into
    bounded asynchronous Parquet batches. SQLite stores coverage manifests and
    drop counts. Credentials are redacted and never written.
13. **Standalone direction model ignored the market prior** —
    `probability_model.py` fits an L2 offset-logistic residual around the
    Polymarket probability, with an optional shallow boosted residual. Models
    are separate for five time-to-expiry horizons; the final 15 seconds abstain.
14. **Accuracy confused with tradability** — `execution_model_v2.py` separately
    estimates FOK fill/slippage risk from real attempts. Decisions require the
    lower probability bound to clear executable price, fee, and edge buffer,
    plus a validated minimum fill probability.
15. **Forced low-quality trades** — the minimum-size "trade every market" floor
    was removed. Missing features, wide intervals, low net edge, poor execution
    odds, late timing, or stale artifacts produce an explicit abstention.
16. **Backtest leakage/promotion risk** — `walkforward_v2.py` purges whole market
    ids between expanding past/future blocks, compares against Polymarket and
    bridge baselines, includes executable asks/fees/real fill observations, and
    uses market-level bootstrap confidence intervals. Training never grants live
    approval.
17. **No deployment evidence gate** — `shadow_runner.py` records candidate
    choices without order access. `model_monitor.py` checks fresh official Brier,
    log loss, calibration, net PnL bounds, missingness, event drops, horizon
    behavior, and PSI drift. Both outcome and execution artifacts need an
    explicit promotion before the live guard will accept them.
18. **Telemetry publish/reconnect loop** — the event bus formerly used the same
    parameter name as captured `event_type`, so a valid live capture could raise
    a duplicate-argument error after ingestion. The bus boundary now permits the
    payload field and connector regression tests exercise a real accepted frame.
19. **Frozen spot-depth signal** — Binance depth snapshots now carry their own
    freshness timestamp. A disconnected or crossed/malformed book becomes a
    missing/neutral feature instead of influencing predictions indefinitely.
20. **Fill-before-ledger crash window** — exchange-confirmed responses first
    persist as `FILLED_PENDING_LEDGER`. Restart reconstructs the exact fill and
    any scale-in aggregate before marking the intent final.
21. **Split settlement writes** — settlement insertion, market finalization, and
    closure of every fill row now happen in one idempotent SQLite transaction.
22. **Normal API rejection stranded as pending** — explicit rejection dictionaries
    now become `FAILED`; only genuinely ambiguous submissions remain blocked.
23. **Current wallet/signature mismatch** — EOA clients omit `funder`, proxy/Safe
    clients keep it, and POLY_1271 deposit wallets (`signature_type=3`) are
    supported and preflight-checked.
24. **SDK/API drift** — live requirements pin `py-clob-client-v2==1.1.0`; VPS
    preflight verifies the installed version, order methods, reconciliation
    methods, and canonical hash builder before service start. Order posting asks
    the SDK for an immediate trade-ID response instead of waiting for settlement
    transaction-hash polling beyond the application timeout.
25. **Chainlink false disconnect** — a successful REST fallback is no longer
    overwritten with `DISCONNECTED` when the live socket fails.
26. **Malformed-frame crashes** — scalar/wrong-shape spot, derivatives,
    Polymarket, CLOB reconciliation, and portfolio payloads are rejected without
    restarting the feed or recovery sweep. Non-finite money/prices fail closed.
27. **Reversed outcome-token purchase** — token IDs are mapped by explicit
    Up/Down outcome labels; conflicting or ambiguous API shapes block the market.
28. **Synthetic lifecycle called the real resolver** — only explicit `SIM-*`
    markets settle offline, tagged `TEST`; real markets still require official
    resolution and synthetic results remain excluded from training/headlines.
29. **VPS service ownership mismatch** — the installer creates and switches to
    the same unprivileged `qpx` account used by systemd, avoiding root-owned
    DB/log restart loops. The unit now has additional filesystem/kernel guards.
30. **Lead/lag probe ran during import** — importing the diagnostic previously
    scanned and opened the live project database, printed a report, and emitted
    a meaningless `-9` correlation when samples were insufficient. It is now an
    inert import with an explicit CLI, read-only SQLite access, finite-data
    validation, closed connections, and honest insufficient-data output.
31. **Reference dashboard could imply fabricated analytics** — the new `quant`
    terminal reproduces the dense ledger structure using only observed feed,
    model, portfolio, order, settlement, and official-PnL records. Candles are
    contiguous aggregations of real buffered ticks; the distribution is recorded
    official PnL, not a simulated Monte Carlo claim. The renderer is display-only,
    filters non-finite chart inputs, collapses responsively, and cannot influence
    signals, sizing, orders, or settlement.
32. **Static terminal obscured the live decision path** — synchronized UI-only
    packet rails, a seven-venue freshness orbit, and a scanned observed-tick
    field now make state changes visible at the existing 4 Hz refresh cadence.
    Animation phases are deterministic and fixed-width, non-finite inputs are
    ignored, and `QPX_DASH_ANIMATIONS=0` provides a static reduced-motion mode.

## Cross-file synchronization pass — 2026-07-20

33. **Future-data joins and duplicate training rows** — dataset, historical,
    calibration, analytics, and research queries select the latest eligible
    prediction per market and never attach a book, trade, or feature observation
    that occurred after the decision timestamp. Malformed, boolean, out-of-range,
    and non-finite model inputs are excluded rather than coerced into evidence.
34. **Outcome/execution artifacts from different fits** — each training run has
    a unique `model_run_id`; validation, shadow monitoring, and promotion require
    the exact paired run. Old shadow rows cannot be mixed into a new candidate's
    report, and validation data remains separate from the final execution holdout.
35. **Shadow path differed from production** — shadow decisions now reuse the
    same entry policy, risk sizing, cost/depth guard, model-pair gate, and
    execution-model checks as the order path, while retaining no order capability.
36. **Database and artifact partial-write windows** — order-intent creation and
    settlement finalization are transactional, failed statements roll back,
    JSON columns are strict (`NaN`/infinity become `null`), and datasets/model
    artifacts use unique temporary files plus atomic replacement. Market identity
    is frozen after analysis so rediscovery cannot rewrite an open or settled bet.
37. **Missing files created by diagnostics** — dataset, walk-forward, monitor,
    status, trade-report, and lead/lag tools open operational databases read-only
    where appropriate, return actionable exit codes, and do not create a blank
    database when the requested source is absent.
38. **Authentication and SDK surfaces diverged** — one CLOB authentication path
    distinguishes pre-issued L2 credentials from wallet signatures, wallet auth
    has its own explicit safety key, the exact SDK is pinned and preflight-checked,
    and portfolio order inspection uses the audited `get_open_orders` method.
39. **Malformed configuration and network boundaries** — live endpoints require
    credential-free TLS URLs, credential groups and wallet formats are validated,
    public responses have bounded reads where used, and the environment template
    exposes the same confidence/edge thresholds consumed by runtime and backtests.
40. **Offline-model crash inputs** — zero-length walk-forward steps, invalid fold
    sizes/notional, non-finite cost inputs, corrupted features, and invalid model
    optimizer settings now fail closed with a clear result instead of looping,
    emitting invalid metrics, or leaving half-written output.
41. **Service lifecycle mismatch** — permanent preflight/configuration failures
    exit with status 2 and are excluded from systemd restart loops; normal SIGTERM
    performs coordinated scheduler, feed, recorder, settlement, dashboard, and
    database shutdown.

Until enough real, officially settled observations exist, `QPX_MODEL_MODE=SHADOW`
is the honest operating mode. The new code supplies the evidence pipeline; it
does not claim that the historical strategy or the new candidate is profitable.
