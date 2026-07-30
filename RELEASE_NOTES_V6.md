# QUANTUM PRIME X V6 — Motion Terminal

V6 turns the V5 quant ledger into a synchronized live signal field while
leaving the V4 trading, recovery, and capital-safety core unchanged.

## New visual system

- Fixed-width data packets move through feed, market, signal, global-flow,
  model, cost-edge, risk, order, and settlement rails.
- A seven-venue spot orbit scans Binance, Coinbase, OKX, Bybit, Kraken,
  Bitfinex, and Bitstamp. Filled nodes mean fresh observed venue flow; hollow
  nodes mean no fresh contribution to the five-second snapshot.
- A multi-row BTC signal field is drawn from finite observed ticks. Local
  red/green direction comes from adjacent tick values, while a gold UI scanner
  crosses the trace without changing any value.
- The terminal core, current execution stage, mini chart activity rail, and
  footer pulse on the existing four-frame-per-second display clock.
- Medium-width labels shorten automatically, and the two-column compact view
  keeps a small live activity rail.

## Honesty and safety boundary

Animation is presentation only. A moving packet does not mean an order was
approved or submitted. Node labels, colors, prices, edge, PnL, and venue status
continue to come from existing state snapshots. The dashboard does not write
to the database or call execution paths.

For reduced motion or a slow SSH connection:

```bash
QPX_DASH_ANIMATIONS=0 QPX_HEADLESS=0 QPX_DASHBOARD=quant python main.py
```

Normal animated mode:

```bash
QPX_HEADLESS=0 QPX_DASHBOARD=quant python main.py
```

This release improves observability and visual feedback. It does not improve
the predictive model or guarantee a profitable outcome.

## Dashboard feed-state correction

- Core feeds now show `STARTING` while sockets/market discovery are warming up,
  `OFFLINE` when all core transports are down, and `PASS` only at 3/3 LIVE.
- Before a prediction selects UP or DOWN, PM BOOK readiness accepts either fresh
  outcome book instead of incorrectly checking UP only.
- PM BOOK now distinguishes `STARTING`, `WAIT`, and genuine stale `BLOCK` states.
- Trading and execution safety gates are unchanged and still require the selected
  side's book to be fresh before an order can be submitted.
