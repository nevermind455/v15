# QUANTUM PRIME X V5 — Quant Terminal Dashboard

V5 adds a responsive, light-paper terminal view inspired by dense professional
quant dashboards while retaining the V4 execution, recovery, and capital-safety
core unchanged.

## What changed

- `quant` is the default interactive dashboard mode.
- A three-row command header exposes operating mode, official PnL, model mode,
  global-flow venue coverage, current signal, BTC/PTB distance, and latency.
- Real buffered BTC ticks are aggregated into contiguous OHLC-style candles.
- The execution rail shows scan, detection, validation, sizing, fill, and
  settlement state.
- The central decision tree traces feed health, upstream signal, global flow,
  deployed model mode, conservative cost edge, risk, order state, probability
  chain, and the strongest observed drivers.
- Bottom panels show live quality gates, official equity/PnL, the distribution of
  recorded official settlement PnL, and the Binance/Coinbase public trade tape.
- Terminals below 132 columns or 42 rows use a two-column quant view; very small
  terminals fall back to the original compact dashboard.
- Existing `full`, `compact`, `focus`, and `debug` modes remain available.

## Data-integrity boundary

The terminal is a renderer, not a strategy component. It reads existing
snapshots and records and performs no signal, risk, execution, or settlement
decision. It does not invent performance or robustness statistics: no fake PnL,
backtest, Monte Carlo path, or unobserved order flow is displayed. Missing data
is shown as warming, waiting, stale, or unavailable.

## Run it

Install dependencies, then start the interactive view:

```bash
pip install -r requirements.txt
QPX_HEADLESS=0 QPX_DASHBOARD=quant python main.py
```

The safe `.env.example` remains headless by default for systemd/VPS deployment.
For a network-free visual smoke test, add `QPX_SIMULATE=1`; synthetic activity is
still marked and remains unsuitable as evidence of trading edge.

## Important

This release improves observability only. A polished dashboard cannot predict an
outcome or establish profitability. Live trading remains separately locked by
the existing model-validation, execution-validation, credential, and explicit
`QPX_ALLOW_LIVE=1` gates.
