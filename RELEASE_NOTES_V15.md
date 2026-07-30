# QPX V15 synchronized-accuracy upgrade

Date: 2026-07-26

V15 tightens the candidate-model evidence path. It does not claim or guarantee
profitability.

## V15.3 concurrent market preparation

1. The bot keeps the current market active while a separate read-only worker
   prepares only the immediately following five-minute window.
2. Standby UP/DOWN books are strictly identity-checked and held in isolated
   immutable buffers. They never replace, seed, or merge with the active
   WebSocket books.
3. Live execution metadata for both next-market tokens is prewarmed without
   constructing or submitting an order. Negative-risk metadata is parsed
   strictly, so a textual `"false"` value cannot be mistaken for true.
4. At expiry the standby result must have fresh receipts, both token identities,
   the contiguous next window within two seconds, and live metadata. The market
   is then re-fetched through discovery before activation; no stored payload is
   trusted at the signing boundary.
5. A cold-start market is observation-only by default. Entry, forced-entry,
   scale-in, and snipe paths all require the prepared handoff, startup feed
   warmup, and a synchronized active decision sample.
6. `market_preparations` records READY, NOT_READY, ACTIVATED, and REJECTED
   transitions with book ages and refresh counts.

## V15.2 opening-entry timing

1. The default planned decision is now 280 seconds remaining: 20 seconds after
   a standard five-minute market opens.
2. Early timing does not force an order. Confidence, the stricter opening edge,
   synchronized sample quality, risk, liquidity, execution, and live model
   promotion gates still fail closed.
3. A separate `300_180` probability horizon is fitted at the 280-second
   production target. Model artifact schema 5 prevents an older artifact,
   trained only for later horizons, from silently driving the opening decision.

## V15.1 point-in-time bug fixes

1. Candidate horizon selection now reuses the countdown captured with the
   feature vector. It can no longer cross a 120/60/30-second boundary between
   two successive clock reads and score a different horizon than the logged
   sample.
2. Outcome, execution, and shadow records reuse that same captured countdown.
   Their database timestamp is the decision-snapshot time rather than a later
   write time, so local database contention cannot invalidate or relabel a
   correct decision.
3. `VALIDATED` mode now rejects a promoted artifact that lacks the complete V15
   synchronized-quality contract before querying rolling performance.
4. Logged quality scores are recomputed from their recorded metrics and limits.
   A modified score no longer passes training, monitoring, or runtime gates.

## Main changes

1. Every prediction now logs one atomic point-in-time package containing the
   model feature vector, feed-quality measurements, and exact UP/DOWN executable
   book ladders.
2. A sample is rejected unless Chainlink, multi-venue spot flow, both full CLOB
   books, feature coverage, and latency satisfy the recorded quality contract.
3. The Polymarket stream is marked synchronized only after both token snapshots.
   A missing, malformed, or unappliable incremental update clears synchronization
   and forces a full reconnect/resnapshot.
4. Offline training defaults to official settlements and synchronized V15 rows.
   Legacy rows cannot be silently joined to a nearby asynchronous book snapshot.
5. Walk-forward calibration still uses one fixed row per market/horizon, while
   policy replay now scores every out-of-sample tick and selects the same first
   strong read as the production scheduler.
6. Candidate confidence uses the logged data-quality score and the same shared
   interval formula in live and replay paths.
7. A cached rolling circuit breaker forces `VALIDATED` mode to abstain when
   recent official Brier score, calibration error, synchronized-sample coverage,
   PSI drift, or feature missingness crosses its configured limit.
8. Model schema/feature versions are bumped to
   `market-residual-features-v4-synchronized`; older probability artifacts fail
   closed and must be retrained and promoted again.

## Upgrade behavior

- Keep `QPX_MODEL_MODE=SHADOW` after installing V15.
- Collect new synchronized rows; pre-V15 rows are intentionally quarantined from
  V15 training.
- Run `dataset_builder.py`, `walkforward_v2.py`, and `model_monitor.py`.
- Promote only a paired probability/execution run that passes validation and
  fresh shadow evidence.
- `QPX_ALLOW_LIVE` remains a separate capital-risk switch.

No database reset is required. Existing market, settlement, and trade history
remains available for auditing; the new preparation audit table is created
automatically, and only the V15 model-training cohort is stricter.
