# QUANTUM PRIME X — Hedge Edition

Research-first quantitative engine for **Polymarket BTC 5-Minute Up/Down**
markets. Predicts only the official final resolution (final BTC vs. price-to-beat),
can hold at most one directional position per market, waits for official
settlement, evaluates, then rotates. **Default mode is `DRY_RUN`.**

## Architecture (data flow)

```
Feeds ─► Event Recorder (Parquet) ─► Dataset Builder ─► Purged Walk-Forward
  │                                                   └► Shadow + Drift Monitor
  └► Market Discovery ─► Quant ─► Risk ─► Execution ─► Official Settlement
```

All timing is **America/New_York (ET)** everywhere — logs, dashboard, trade records.

## Default trade timeline

For the standard 300-second market, the bot starts evaluating at 290 seconds
remaining and now reaches its planned decision point at **280 seconds remaining
(20 seconds after market open)**. It submits an order only when confidence,
time-decaying edge, synchronized data quality, risk, liquidity, execution-model,
and live-promotion gates all pass. A weak or unsafe opening signal is skipped;
the scheduler keeps evaluating once per second through the normal trade window.
Override the decision point with `QPX_PLANNED_ENTRY` (seconds remaining).

The current and next markets now run as two isolated lanes:

| Time | Active-market lane | Next-market standby lane |
|---|---|---|
| 90s before expiry | Keep managing/evaluating the current market | Resolve only the contiguous next identity; fetch isolated UP/DOWN books; prewarm tick/negative-risk metadata |
| Current expiry / next T+0 | Capture expiry and hand settlement to the background checker | Freeze and audit standby, re-fetch canonical identity, establish the opening price-to-beat, then rotate active WebSocket tokens |
| Next T+0 to T+20 | Build synchronized Chainlink, global-flow, and active CLOB state; prediction only | Wait without touching active state |
| Next T+20 | Order becomes eligible only if preparation, synchronized sample quality, signal, risk, liquidity, and execution gates all pass | Begin preparing the following market later in this cycle |

Standby snapshots never seed or merge into the active order books and can never
reach order signing. The price-to-beat is deliberately not guessed in advance;
it is established at activation. On startup, the cold-discovered market is
observation-only by default. This gives the bot one prepared transition and at
least 90 seconds of feed history before any entry is allowed. Preparation
results are recorded in the `market_preparations` audit table.

Pipeline controls are `QPX_NEXT_PREP_ENABLED`, `QPX_NEXT_PREP_LEAD_SEC`,
`QPX_NEXT_PREP_POLL_SEC`, `QPX_NEXT_PREP_BOOK_MAX_AGE`,
`QPX_NEXT_PREP_HTTP_TIMEOUT`, `QPX_REQUIRE_PREPARED_MARKET`, and
`QPX_STARTUP_WARMUP_SEC`.

Current packaged release: **V15.3 synchronized accuracy and concurrent market
preparation**, retaining the V6 motion terminal and V4 safety core. See
[`RELEASE_NOTES_V15.md`](RELEASE_NOTES_V15.md) for the model/timeline pipeline,
[`RELEASE_NOTES_V6.md`](RELEASE_NOTES_V6.md) for the animated UI,
[`RELEASE_NOTES_V5.md`](RELEASE_NOTES_V5.md) for the original quant-terminal
upgrade, and [`RELEASE_NOTES_V4.md`](RELEASE_NOTES_V4.md) for the corrected
crash/order paths and required deployment sequence.

## Trade guard flow

```mermaid
flowchart TD
  FLOW["Global Flow Guard<br/>fresh venue quorum + coverage"]
  GAP["PTB Gap Guard<br/>abs(current_price - price_to_beat)"]
  TIME["Time Remaining Guard<br/>50s / 30s / 15s"]
  LIQ["Liquidity + Cost Guard<br/>ask depth, VWAP, fee, net edge"]
  REJ["Durable Order Intent<br/>FOK, reconcile, no ambiguous retry"]
  KILL["Kill Switch<br/>feed stale, DB error, CLOB error, high latency"]

  FLOW --> GAP --> TIME --> LIQ --> REJ --> KILL
```

`trade_guard.py` runs before normal entries, scale-in adds, and near-expiry
snipes. In LIVE mode it first requires a trusted fresh multi-venue BTC-flow
snapshot. It also blocks new orders when the BTC/PTB percent gap is too small, when a
normal entry is inside the 30s close, when any order is inside the 15s hard
close, when the CLOB book has no real ask/spread/depth, or when the order-only
kill switch is active. Late orders inside 50s use the stricter PTB gap.

The guard prices a buy from the real ask ladder, computes visible-book VWAP and
the market-specific taker fee, and derives a worst acceptable limit that still
preserves `QPX_MIN_EXECUTION_EDGE`. `execution_department.py` uses FOK by default.
Before submission it commits an `order_intents` row; a timeout, connection loss,
5xx, delayed response, or other ambiguous result is **never retried**. It remains
`UNKNOWN`/`PENDING`, blocks another order on that market, and is reconciled by
the canonical EIP-712 order ID already persisted before submission. If that ID
cannot be derived, the order is not submitted. Optional FAK fills are recorded from their actual
making/taking amounts, not the requested amount.

Guard knobs: `QPX_PTB_GAP_MIN_FRAC` (default `0.00020`),
`QPX_PTB_GAP_LATE_FRAC` (`0.00035`), `QPX_TIME_LATE_GUARD` (`50`),
`QPX_TIME_NORMAL_CLOSE` (`30`), `QPX_TIME_HARD_CLOSE` (`15`),
`QPX_KILL_LATENCY_MS` (`1000`), `QPX_KILL_CLOB_ERRORS` (`3`), and
`QPX_KILL_COOLDOWN_SEC` (`60`), `QPX_LIVE_ORDER_TYPE` (`FOK`),
`QPX_LIVE_ORDER_ATTEMPTS` (`1`), `QPX_LIVE_CALL_TIMEOUT` (`10`),
`QPX_TAKER_FEE_RATE` (`0.07` fallback), and `QPX_MIN_EXECUTION_EDGE` (`0.02`).

## V4 synchronized learning and deployment pipeline

The candidate predicts a **residual around Polymarket**, not BTC direction in
isolation:

```
logit(P_model(UP)) = logit(P_market(UP)) + f(point-in-time features)
```

`f` starts as L2-regularized logistic regression and may add a shallow boosted
stump residual. Separate models are fitted for `300–180` (targeting the T+20
decision), `180–120`, `120–60`, `60–30`, and `30–15` seconds remaining. The
final 15 seconds are a forced abstention.
The old bridge-only near-expiry snipe is disabled by default.

The canonical feature vector includes normalized PTB distance, multihorizon
returns, velocity/acceleration, EWMA volatility and jumps, strike crossings and
reversals, robust global spot/perpetual flow, venue breadth, coverage and
concentration, spot OFI/depth, cross-venue dispersion, Polymarket microprice,
multi-depth imbalance, slope/walls, additions/cancellations/depletion, UP/DOWN
parity, feed latency, and optional perp basis/premium/OI/funding/liquidations.
Every training row is point-in-time; official outcomes are joined only after
settlement. V15 records the feature vector, feed-quality facts, and both exact
executable ladders in one synchronous decision snapshot. Pre-V15 rows without
that snapshot are quarantined rather than joined to a nearby sampler row, so a
v3 artifact cannot be reused as the synchronized v4 model.

Outcome probability and execution are independent models. An order is eligible
only when the **lower confidence-bound probability** still clears executable
ask/VWAP + fee + edge buffer and the execution model predicts an adequate fill
probability. Otherwise the correct action is `ABSTAIN`; there is no minimum-size
“trade every market” fallback.

Deployment sequence:

1. Leave `QPX_MODEL_MODE=SHADOW`, `QPX_EVENT_RECORDING=1`, and
   `QPX_ALLOW_LIVE=0`. Run live feeds in DRY/PAPER mode. The recorder writes raw
   market, Chainlink, discovery/PTB, order/fill, settlement, derivatives, and
   authenticated user-channel events without blocking the feed loop.
2. Build an inspectable dataset:

   ```bash
   python dataset_builder.py --output data/training/qpx_features.parquet
   ```

3. After at least several thousand **officially settled** markets, fit and test
   strictly future, market-purged blocks:

   ```bash
   python walkforward_v2.py
   ```

   Passing requires improvement over the Polymarket baseline on Brier and log
   loss, acceptable calibration, executable net PnL after exact decision
   ladders/fees, and a positive market-level bootstrap lower bound. Calibration
   uses one fixed row per market/horizon; policy replay separately scores every
   out-of-sample tick and commits on production's first strong read. Generated
   artifacts remain `live_approved=false`.
4. Continue shadow mode and inspect fresh performance, missingness, event drops,
   horizon metrics, and feature PSI drift:

   ```bash
   python model_monitor.py
   ```

5. Only when that report says `promotion_ready=true`, explicitly promote both
   outcome and execution artifacts:

   ```bash
   python model_monitor.py --promote-live --confirm <model_run_id-from-report>
   ```

6. Set `QPX_MODEL_MODE=VALIDATED`. `BOT_MODE=LIVE_TRADING` and
   `QPX_ALLOW_LIVE=1` remain separate capital-risk keys. Stale, missing,
   unvalidated, drifted, or unpromoted artifacts fail closed. The rolling
   official-outcome accuracy guard also forces an automatic abstention when
   recent Brier, calibration, or synchronized-sample coverage breaches its cap.

No software test or model report guarantees profit. Until enough real data
exists, this upgrade improves collection and prevents unsupported predictions
from becoming live orders; it does not manufacture an edge.

## Global BTC taker flow

`global_flow.py` combines public aggressor trades from Binance, Coinbase, OKX,
Bybit, Kraken, Bitfinex, and Bitstamp. Binance USD-M and Deribit
BTC-PERPETUAL are kept in a separate derivatives aggregate. Spot quantities are
already BTC; Deribit's inverse USD amount is converted to BTC-equivalent size.

The signal is not a raw sum. Every venue first produces its own buy/sell
imbalance, then receives bounded static-reliability, freshness, latency, and
activity weights. High reported volume is capped at the cross-venue median for
signal weighting, so one venue cannot buy unlimited influence. Duplicate trade
IDs, malformed timestamps, delayed/future events, stale venues, negotiated block
trades, and cross-venue price outliers are rejected. Subscription ACKs do not
count as live data. The default spot signal remains neutral until at least three
venues and 35% of configured weight remain after freshness, latency, and
activity quality adjustments.

This is a broad real-time public-venue proxy, not literal worldwide flow. It
cannot include private OTC transactions, internalized retail flow, dark pools,
or licensed CME data that the process has not actually received. Missing venues
stay missing; they are never synthesized.

## Continuous settlement mode

The trading loop never blocks on settlement. Every BTC 5-minute market runs an
independent lifecycle persisted in the `markets` table:

```
DISCOVERED → ANALYZED → TRADED → AWAITING_SETTLEMENT → SETTLED
```

`scheduler.py` discovers, analyzes, and trades each market, then at expiry
captures the final price, moves the market to AWAITING_SETTLEMENT, and rotates
to the next market **immediately** — it does not wait for the official result.
A separate background task, `SettlementChecker` (in `settlement_department.py`),
polls for AWAITING_SETTLEMENT markets whose result is available, resolves
win/loss + PnL, and updates the portfolio and model accuracy. A delayed
settlement therefore never stops future trades. Duplicate trades on the same
market_id are blocked both in memory and durably in the DB
(`markets.market_already_traded`), including unresolved live order intents.
`closed=true` is not treated as resolution proof; settlement requires an explicit
resolved/finalized status or winning outcome. Explicit 50/50 resolutions pay
half a dollar per share and fees are included in PnL.

Settlement-checker knobs (env): `QPX_SETTLE_POLL` (poll seconds, default 3),
`QPX_SETTLE_LAG` (simulated settlement delay in sim mode, default 4).

## Going live: connectivity & VPS retest checklist

External market data could not be validated in the build/audit sandbox because
its **egress proxy blocks** the configured exchange/Polymarket domains.
That is an **environment restriction, not a bot defect** — DNS/TCP/TLS all
succeed and the URLs are correct. Re-validate on a host/VPS with open egress:

1. `sudo bash deploy/install_vps.sh` — creates the dedicated `qpx` service user,
   creates `.venv`, installs requirements, and runs local readiness checks.
2. `python -B vps_preflight.py --network` — every endpoint must show `SOURCE: OK`
   in the embedded network diagnostics. If any show `PROXY`/`NETWORK`, fix egress
   (firewall, security group, proxy allowlist) before proceeding.
3. `python -B connectivity_check.py` — confirms feeds reachable AND that the safety
   lock raises `RealOrderBlocked` while `QPX_ALLOW_LIVE=0`.
4. Run all regression suites — all tests must pass:

   ```bash
   PYTHONDONTWRITEBYTECODE=1 python -B test_quantum_prime_x.py
   PYTHONDONTWRITEBYTECODE=1 python -B test_model_v2.py
   PYTHONDONTWRITEBYTECODE=1 python -B test_global_flow.py
   PYTHONDONTWRITEBYTECODE=1 python -B test_release_hardening.py
   PYTHONDONTWRITEBYTECODE=1 python -B test_sync_hardening.py
   PYTHONDONTWRITEBYTECODE=1 python -B test_v14_bugfixes.py
   PYTHONDONTWRITEBYTECODE=1 python -B test_v15_accuracy.py
   ```
5. `QPX_FORCE_DRY_RUN=1 python -B main.py --headless` — live data, simulated
   execution, no terminal dashboard spam; confirm discovery, prediction, and
   settlement logs continue.
6. Install `deploy/qpx.service` under systemd and monitor with `journalctl -u qpx -f`.
7. Only after the V4 validation + shadow promotion above, for a single supervised
   trade: set `QPX_MODEL_MODE=VALIDATED`, `BOT_MODE=LIVE_TRADING`, and
   `QPX_ALLOW_LIVE=1` with funded credentials in `.env`.

Safety default: real orders are **hard-blocked** unless `QPX_ALLOW_LIVE=1` is
explicitly set, independent of `BOT_MODE`. With the default model locks, both
outcome and execution artifacts must also be validated, fresh, and promoted.
Pre-issued `POLYMARKET_API_*` credentials can perform read-only calls without a
wallet signature. Deriving those credentials requires the separate
`QPX_ALLOW_WALLET_AUTH=1` key (or the live-trading key).
See `deploy/README_VPS.md` for the server checklist and systemd commands.

## Files

| File | Role |
|------|------|
| `main.py` | Orchestrator + graceful shutdown |
| `config.py` | ET time, modes, cycle windows, feeds, risk/quant params |
| `event_bus.py` | Async pub/sub and normalized data-capture events |
| `event_recorder.py` | Non-blocking Parquet shards + authenticated read-only user stream |
| `dataset_builder.py` | Shared live/offline point-in-time feature construction |
| `decision_snapshot.py` | Atomic ladders + oracle/flow/book sample-quality contract |
| `state_manager.py` | Single source of truth + trade/stale/settlement guards |
| `scheduler.py` | Continuous trading loop (non-blocking; never waits on settlement) |
| `data_department.py` | Primary/global venue WebSockets + `MarketData` + synthetic feed |
| `global_flow.py` | Multi-venue BTC trade normalization, validation, weighting, and health |
| `leadlag_probe.py` | Import-safe, read-only offline BTC/Polymarket lead-lag diagnostic |
| `market_discovery_department.py` | Auto BTC-5m market detection (no manual IDs) |
| `quant_department.py` | Features, 6-engine ensemble, Brownian-bridge calibration, EV |
| `probability_model.py` | Market-relative logistic + boosted residual horizon models |
| `execution_model_v2.py` | Independently trained fill/slippage probability model |
| `walkforward_v2.py` | Purged future-block validation + bootstrap promotion gate |
| `shadow_runner.py` | Records candidate decisions without sending orders |
| `model_monitor.py` | Shadow metrics, missingness/drift, explicit artifact promotion |
| `live_accuracy_guard.py` | Rolling official-outcome calibration circuit breaker |
| `risk_department.py` | Kelly sizing + hard risk limits |
| `trade_guard.py` | Pre-order PTB/time/liquidity/kill-switch guard |
| `execution_department.py` | DRY_RUN / PAPER / LIVE order execution |
| `trading_costs.py` | Shared ask/VWAP/taker-fee/net-edge math |
| `portfolio_check.py` | Read-only balance, positions, orders, redemption readiness |
| `vps_preflight.py` | Read-only VPS/service readiness checks |
| `settlement_department.py` | Independent `SettlementChecker` (background resolution) |
| `portfolio_department.py` | Bankroll, win rate, PnL, ROI, drawdown |
| `analytics_department.py` | Sharpe, profit factor, attribution, Brier calibration |
| `research_department.py` | Backtester + walk-forward validation |
| `monitoring_department.py` | Health, latency, staleness, recovery, alerts |
| `dashboard_department.py` | Live terminal dashboard (rich) |
| `model_registry.py` | Model / calibration / feature versioning |
| `database.py` | SQLite persistence |
| `logger.py` | system / error / trade / settlement / websocket logs |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # DRY_RUN needs no credentials
```

## Run

```bash
python main.py                                   # DRY_RUN + retro quant dashboard against live feeds
python main.py --headless                        # service/VPS mode, no dashboard
QPX_SIMULATE=1 python main.py                    # DRY_RUN against synthetic feed (no network)
QPX_SIMULATE=1 QPX_MARKET_SECONDS=8 QPX_TRADE_OPEN=6 QPX_TRADE_CLOSE=2 QPX_LOCK=1 QPX_GRACE=1 python main.py  # fast demo
```

### Dashboard view modes

```bash
python main.py --dashboard quant     # cream-paper quant ledger inspired by classic terminals (default)
python main.py --dashboard full      # three-column neon command center + infra footer
python main.py --dashboard compact   # one-screen essentials
python main.py --dashboard focus      # decision-only view
python main.py --dashboard debug      # raw telemetry (feeds, events, latency pctiles)
python main.py --dashboard none       # headless service mode
```

`quant`, `full`, and `debug` run in alt-screen mode. The video-inspired `quant`
view is best at **~46 rows × 140 cols** and automatically collapses at smaller
sizes; `compact` and `focus` remain available for very small terminals.
The dashboard is strictly display-only — it consumes the StateManager snapshot and
EventBus telemetry and never computes trading logic.

The quant view includes synchronized 8 Hz UI motion: packets move through the
decision graph, a scanner crosses the observed-tick signal field, the seven
spot venues form a freshness orbit, and the header/footer core pulses. Motion
is cosmetic and explicitly labelled; red/green traces and venue states still
come only from observed data. Set `QPX_DASH_REFRESH_HZ` from 2-12 to tune the
terminal (default 8). For reduced motion or a slow SSH link:

```bash
QPX_DASH_ANIMATIONS=0 QPX_HEADLESS=0 QPX_DASHBOARD=quant python main.py
```

The safe VPS `.env.example` intentionally starts headless. To open the terminal
dashboard when that file is active, use:

```bash
QPX_HEADLESS=0 QPX_DASHBOARD=quant python main.py
```

The dashboard shows global-flow venue count, coverage, and normalized BUY/SELL
pressure. `python connectivity_check.py` probes every configured spot/perpetual
endpoint read-only. Backtest / validate only when real stored observations exist:

```bash
python research_department.py
```

For a labelled random-data smoke demo only (not evidence of edge):

```bash
python research_department.py --synthetic
```

## Modes

- **DRY_RUN** (default) — simulates fills, no orders, no network needed in `QPX_SIMULATE=1`.
  Strict abstention is the default. `QPX_DRY_RUN_FORCE_TRADE=1` is an explicit
  research-only opt-in for one small `FORCED_DRY_RUN` observation after a normal
  strategy rejection; degraded live feeds still block it at execution.
- **PAPER_TRADING** — simulates against the live book, tracks paper PnL.
- **LIVE_TRADING** — real FOK orders by default via the Polymarket CLOB; requires
  credentials plus both live safety keys and promoted outcome/execution artifacts.
  The process may still run collection/shadow mode while the model lock blocks orders.

## EV convention

The bot computes expected value using the **corrected** formula:

```
EV_UP   = P_UP   − executable_UP_ask   − taker_fee
EV_DOWN = P_DOWN − executable_DOWN_ask − taker_fee
```

The final guard recomputes that edge at visible-book VWAP and caps the live limit
so a worst-price fill still clears the configured net-edge floor. The ordered
side is always the directional prediction (`UP` if `P_UP >= P_DOWN`,
otherwise `DOWN`). Opposite-side EV is display-only and never flips an UP
prediction into a DOWN trade or vice versa. The dashboard `EXPECTED_VALUE` is the
EV for the predicted side that will actually be traded.

(The earlier `market_prob = 1 − up_price` inversion is not used.)

## Notes / next steps

- The Brownian-bridge calibration estimates per-second realized volatility from the
  tick stream; tune `QuantConfig.vol_window` and the logit tilt `k` against the
  research harness before going live.
- Live market discovery selects the active BTC-5m market from the Gamma API by
  question text + soonest end date; confirm the exact `price_to_beat`/strike field
  on the markets you trade, as Polymarket's schema for recurring markets evolves.
- Risk hard-limits, model uncertainty, insufficient conservative edge, execution
  probability, missing features, and drift can all produce an explicit abstention.
- The public multi-venue flow is still not all worldwide BTC volume; private,
  internalized, OTC, and unlicensed feeds are intentionally absent.
- The bot does not automatically sign redemption transactions. In LIVE mode it
  performs a read-only redemption check every five minutes and logs a warning;
  `python portfolio_check.py` lists redeemable positions for manual redemption.

This software trades real money in LIVE mode. Test thoroughly in DRY_RUN /
PAPER_TRADING first. Nothing here is financial advice.
