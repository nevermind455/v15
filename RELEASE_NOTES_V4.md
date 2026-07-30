# QUANTUM PRIME X V4 — Final Hardening Release

Release date: 2026-07-14

V4 is a capital-safety, crash-recovery, feed-quality, and model-evidence update.
It does not promise profit or predict a market outcome with certainty.

## Most important corrections

- Every live V2 signed order now has its canonical EIP-712 order ID persisted
  before `post_order`. A lost HTTP response can therefore be queried after a
  restart; a missing hash capability prevents submission entirely.
- The order journal distinguishes confirmed rejection, confirmed no-fill,
  ambiguous submission, exchange-confirmed fill awaiting local ledger, and final
  fill. Ambiguous FAK partial fills are never silently counted as full fills.
- Filled orders, scale-ins, and settlements recover idempotently after process
  failure. Settlement and fill-row closure use one SQLite transaction.
- Global BTC aggressor flow uses seven public spot venues plus a separate
  Binance/Deribit perpetual aggregate. It requires a fresh quality-weighted
  quorum and rejects duplicates, stale/future trades, blocks, outliers, and
  malformed frames. This is broad public flow, not unknowable private/OTC flow.
- The live guard uses fresh Polymarket depth, executable VWAP, fees, probability
  bounds, execution probability, latency, wallet balance, and paired promoted
  model artifacts. Missing evidence produces `ABSTAIN`.
- Polymarket wallet modes 0/1/2/3 are supported. The exact audited CLOB client is
  pinned to `py-clob-client-v2==1.1.0`, and VPS preflight checks its order-hash
  and reconciliation API before startup.
- Chainlink fallback state, explicit outcome-token mapping, malformed exchange
  payloads, non-finite values, shutdown task cleanup, and the offline synthetic
  lifecycle now have dedicated regressions.
- The offline lead/lag diagnostic is import-safe, opens databases read-only,
  handles missing or malformed samples cleanly, and no longer reports a bogus
  correlation when there is too little data.
- The VPS installer and systemd unit use the same locked-down `qpx` account and
  fail early on package/config/API mismatches.

## Required deployment sequence

1. Extract to `/opt/quant` and run `sudo bash deploy/install_vps.sh`.
2. Run `python -B vps_preflight.py --network` and
   `python -B connectivity_check.py` on the actual VPS.
3. Leave `BOT_MODE=DRY_RUN`, `QPX_ALLOW_LIVE=0`, and
   `QPX_MODEL_MODE=SHADOW` while collecting real event/order-book data.
4. Build the dataset, run purged walk-forward validation, and complete fresh
   shadow monitoring. Promote outcome and execution artifacts as one pair only
   when the monitor reports promotion readiness.
5. If you later unlock live trading, begin with one supervised minimum-size FOK
   attempt. Confirm the CLOB response, order journal, wallet, and official
   settlement agree before increasing exposure.

## Validation scope

The release suite covers unit, adversarial, parser, global-flow, model,
end-to-end lifecycle, process shutdown, and restart recovery paths. A
credentialed real order was deliberately not submitted during packaging. Public
API availability, wallet configuration, and model edge must therefore be
verified on your VPS; passing software tests is not evidence of profitability.
