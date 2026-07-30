# QUANTUM PRIME X WebSocket and Execution Upgrade Report

Date: 2026-07-20  
Source: `btcv2-main-patched.zip`  
Source SHA-256: `e2389f1f9f028ea4bb8383fc514b948777df6f4b809e63171c3eaf53f9c21c7d`

## Executive verdict

The upgrade materially improves fail-closed WebSocket handling, per-venue
recovery, bounded-resource behavior, observability, and the final live-order
safety boundary. The patched tree passes all 150 tests and the isolated
DRY_RUN lifecycle. No real credential, wallet signature, order, cancellation,
or exchange connection was used.

This build is **not declared production-ready**. The measured parser callbacks
are still fast in absolute terms (roughly 18–40 microseconds median), but the
additional validation and telemetry make the patched synthetic workload 27.88%
slower overall than the baseline. It has not been run on Windows hardware, on a
real VPS against all venues, through an explicit proxy, for 24 hours, or with a
real wallet. Those omissions prevent approval for unattended live trading.

## Architecture and bottlenecks

Each venue now owns its connection state, endpoint selection, exponential
backoff, health deadline, heartbeat policy, task, and failure boundary. A frame
passes through these stages:

1. bounded WebSocket receive and optional replaceable-snapshot coalescing;
2. strict UTF-8 and 1 MiB frame validation;
3. strict JSON decoding that rejects `NaN` and infinities;
4. shape, finite-number, timestamp, identity, duplicate, and sequence checks;
5. normalization and a monotonic receipt timestamp;
6. shared-state mutation only after validation;
7. feature calculation and decision telemetry.

Trade, fill, order, settlement, and lifecycle streams are never intentionally
coalesced. Only replaceable snapshots may be drained to the newest buffered
state. Binance, Coinbase, and Binance Futures trade IDs expose sequence gaps and
estimated loss. Venues without a reliable sequence cannot prove transport loss;
that limitation is visible in runtime metrics rather than silently reported as
zero.

The principal hot-path costs found by profiling were strict timestamp/shape
validation, book validation, and per-frame latency histograms. Strict JSON uses
a reusable decoder, and the telemetry context was reduced to one task-local
record. No validation was removed to improve a benchmark.

The live execution path performs immutable metadata prewarming outside the
signing boundary, then obtains fresh balance and allowance. Immediately before
the fake/real signer can run, the network-free final boundary rechecks:

- active market, event, outcome token, and expiration identity;
- time remaining and corroborated clock state;
- monotonic book freshness, bid, ask, spread, safe limit, and visible depth;
- fee-inclusive balance and allowance;
- fresh risk approval, side, size budget, model/guard approval, liquidity,
  state transition, and kill switch;
- `QPX_FORCE_DRY_RUN` and `QPX_ALLOW_LIVE` again, including after slow calls;
- the same mutable safety inputs again after signing and before HTTP submission.

Durable order intent and deterministic order ID are persisted before submission.
Only explicit no-fill/rejection outcomes may retry. A timeout, connection loss,
5xx, partial-fill ambiguity, or non-final response becomes `UNKNOWN`/`PENDING`,
blocks the market, and is reconciled without a duplicate submission. Authenticated
user-stream events only schedule faster reconciliation; REST remains authoritative.

## Exact changed-file inventory

### Added

| File | Purpose |
|---|---|
| `DEPLOYMENT_PERFORMANCE.md` | Windows/Linux profiles, proxy/TLS policy, host recommendations, and soak commands |
| `benchmarks/benchmark_ws.py` | deterministic identical-input callback benchmark |
| `benchmarks/fault_injection.py` | bounded burst, malformed, future, duplicate, resync, lag, and backoff benchmark |
| `latency_metrics.py` | bounded monotonic stage histograms, counters, gauges, and loop-lag monitor |
| `soak_runner.py` | cross-platform bounded non-live soak launcher |
| `test_ws_execution_upgrade.py` | 36 new WebSocket/execution/platform regressions |
| `ws_runtime.py` | per-feed runtime state, bounded backoff, frame validation, and sequence tracker |

### Modified

| File | Main change |
|---|---|
| `.env.example` | documented bounded WebSocket, DNS, HTTP pool, proxy, clock, and shutdown controls |
| `VPS_CHECKLIST.md` | added performance and soak guidance |
| `config.py` | strict ranges/endpoints, explicit proxy policy, bounded queues/frame/timeouts, and secure pre-load `.env` check |
| `connectivity_check.py` | pooled explicit-proxy connections and monotonic timing |
| `data_department.py` | isolated venue loops, strict decode/validation, monotonic freshness, sequence gaps, PM snapshot/delta resync, and metrics |
| `database.py` | strict finite JSON persistence and related hardening |
| `dataset_builder.py` | monotonic live feature windows while preserving explicit wall-time replay behavior |
| `deploy/README_VPS.md` | revised service/install/verification instructions |
| `deploy/install_vps.sh` | dedicated service account and expanded regression checks |
| `deploy/qpx.service` | bounded restart/shutdown/resources and systemd sandbox hardening |
| `event_bus.py` | user order-update event support |
| `event_recorder.py` | bounded buffers/tasks, strict user-stream validation, rotation isolation, and reconciliation hints |
| `execution_department.py` | off-loop SDK calls, prewarming, final signing boundary, intent/reconciliation telemetry, and user-stream hint worker |
| `global_flow.py` | monotonic receipts/windows and stronger duplicate/time validation |
| `http_client.py` | shared pools, DNS cache/fallback, endpoint iteration, explicit proxy handling, and TLS SNI preservation |
| `live_balance.py` | reusable locked read-only CLOB client |
| `main.py` | fail-closed startup order, uvloop fallback, bounded shutdown, and runtime metrics artifact |
| `market_discovery_department.py` | corroborated bounded clock adjustment and pooled HTTP |
| `quant_department.py` | feature/decision monotonic latency stages |
| `requirements.txt` | pins `websockets==15.0.1` and `aiohttp==3.14.1`; uvloop remains conditional |
| `scheduler.py` | execution prewarming and monotonic decision timing integration |
| `test_global_flow.py` | monotonic freshness regression adjustment |
| `test_quantum_prime_x.py` | safe temporary files and monotonic test state |
| `test_release_hardening.py` | monotonic stale-state regression adjustment |
| `trade_guard.py` | monotonic freshness integration |

## WebSocket behavior after patch

| Control | Conservative default | Enforced bound/behavior |
|---|---:|---|
| frame size | 1,048,576 bytes | minimum 16 KiB; maximum 1 MiB |
| snapshot queue | 1 | 1–4,096; replaceable snapshots only |
| trade queue | 256 | 1–4,096; no intentional coalescing/drop |
| critical/user queue | 256 | 1–4,096; no intentional coalescing/drop |
| compression | off | remains off unless explicitly configured |
| reconnect | 1–30 seconds | exponential, cryptographic-system jitter, capped |
| recovery reset | 3 valid messages | ACK/pong/handshake does not reset backoff |
| generic keepalive | disabled | venue/application heartbeat plus valid-data deadline |
| proxy | disabled | explicit URL supported; automatic proxy rejected in LIVE |
| HTTP pool | 64 total / 16 per host | bounded shared keepalive pool |
| DNS cache | 300 seconds | bounded, safe OS fallback, endpoint IP rotation |
| shutdown | 12 seconds per network component | cancellation plus bounded cleanup |

TLS verification is not disabled. Pre-resolved IP connections retain the
original hostname for SNI and certificate verification. Python asyncio already
sets `TCP_NODELAY`; a loopback regression confirms it, so no unsupported socket
mutation was added.

## Before/after benchmark

Method: five alternating baseline/patched pairs on the same Linux container,
Python 3.12.13, 5,000 deterministic messages per case, fresh process per run.
The table reports the median of the five run summaries. All inputs were local;
this measures callback CPU cost, not Internet/exchange latency.

| Case | Baseline p50 / p95 / p99 / max (us) | Patched p50 / p95 / p99 / max (us) | Patched p50 change |
|---|---:|---:|---:|
| Binance trade | 20.916 / 47.894 / 71.854 / 2,062.494 | 29.291 / 61.312 / 86.336 / 2,053.324 | +40.04% |
| Binance depth snapshot | 31.885 / 65.351 / 87.198 / 207.344 | 39.986 / 74.817 / 103.413 / 773.093 | +25.41% |
| Polymarket delta | 10.257 / 17.600 / 35.303 / 1,057.077 | 17.903 / 39.141 / 56.705 / 528.647 | +74.54% |
| event-loop lag sample | 184.873 / 210.547 / 213.181 / 213.840 | 201.475 / 221.280 / 227.165 / 228.636 | +8.98% |

Total time for all three 5,000-message cases was 564.688 ms baseline and
722.117 ms patched: **+27.88%**. This is a reliability/observability upgrade,
not a raw parser-speed win. The patched run accepted 5,000/5,000 trades,
5,000/5,000 depth snapshots, and 5,000/5,000 PM deltas with zero rejected valid
trades. The baseline callbacks do not return an acceptance result, so equivalent
baseline acceptance is not directly observable. The 4,000-entry tape size in
both builds is the intentional rolling deque capacity, not an ingress-loss count.

Patched stage telemetry, median of the five runs:

| Instrumented stage | count/run | p50 us | p95 us | p99 us | median run-max us |
|---|---:|---:|---:|---:|---:|
| socket receive -> JSON decoded | 15,201 | 3.975 | 7.672 | 12.194 | 308.199 |
| decoded -> normalized | 15,201 | 4.102 | 6.811 | 24.850 | 863.994 |
| normalized -> shared state | 15,201 | 13.926 | 34.375 | 56.444 | 2,021.435 |

The remaining requested stages are instrumented in production code:
state-to-features, feature calculation, features-to-decision,
decision-to-final-risk, final-validation-to-sign, signed-to-submit,
submit-to-ack, and ambiguous-to-reconciliation. The isolated lifecycle measured
feature calculation at 1,545.514 us median and feature-to-decision at 2,454.656
us median. Signing/submission stage counts remained zero because the verification
intentionally did not perform a wallet signature or submit an order. Fake-SDK
regressions exercise those branches for correctness, but they are not presented
as exchange latency measurements.

The fault benchmark accepted 2,000/2,000 sequential trades, rejected eight exact
duplicates and eight future-dated frames, rejected one oversized frame, coalesced
499 replaceable snapshots to the newest one, refused a PM delta without a base
snapshot, and reset reconnect backoff only after three valid messages. Its trade
processing p50/p95/p99/max was 24.770/53.859/82.318/1,628.686 us.

## Platform results

### Linux container / VPS logic

- Linux 6.12.47 x86_64, Python 3.12.13.
- `websockets` 15.0.1, `aiohttp` 3.14.1, `uvloop` 0.22.1.
- The lifecycle selected uvloop and cleanly fell back by design when unavailable.
- `bash -n deploy/install_vps.sh`: pass.
- `systemd-analyze security --offline=yes deploy/qpx.service`: 2.8, `OK`.
- `systemd-analyze verify` parsed the unit; its only diagnostic was the expected
  missing `/opt/quant/.venv/bin/python` path inside this container. The service
  was not installed or started as root.
- Small single-core stability was covered by bounded queues/tasks and synthetic
  load, but not by an actual one-vCPU VPS soak.

### Windows logic

No Windows machine was available, so there is no honest Windows latency number.
Regression tests cover native asyncio selection, paths containing spaces,
database permissions, bounded termination callbacks, and absence of Linux-only
startup assumptions. These are cross-platform logic tests run on Linux, not a
substitute for a Windows PC soak. The code does not select uvloop on Windows and
uses Ctrl+Break-compatible shutdown in the soak runner.

## Verification summary

| Check | Result |
|---|---|
| original baseline suite | 114 passed in 26.67 s |
| complete patched suite | 150 passed in 28.83 s |
| new focused WS/execution suite | 36 passed in 1.40 s |
| `compileall` | pass |
| `pyflakes` undefined/import/name scan | pass, no output |
| shell syntax | pass |
| dependency consistency (`pip check`) | pass, no broken requirements |
| Bandit baseline | 0 high, 4 medium, 67 low |
| Bandit patched | 0 high, 0 medium, 65 low |
| systemd offline security score | 2.8 `OK` |
| deterministic burst benchmark | pass |
| fault-injection benchmark | pass |
| isolated compressed DRY_RUN lifecycle | 4 markets, 3 simulated trades, 3 settled |
| SQLite `PRAGMA quick_check` | `ok` |
| durable live order intents in lifecycle | 0 total, 0 unresolved |
| real credentials/signatures/orders/cancels | none |

Bandit's remaining findings are low-severity test assertions, intentionally
non-cryptographic simulation/model randomness, defensive exception suppression,
fixed local subprocess launch in the soak runner, and false-positive synthetic
token strings. `pip-audit`, Ruff, Semgrep, and an external dependency advisory
database were not available in the isolated environment; this is listed as an
unresolved verification gap rather than treated as a pass.

The regressions cover oversized/fragmented frames, bounded bursts, trade
preservation, snapshot coalescing, malformed/wrong-shape/non-finite data,
duplicate/out-of-order/stale/future messages, ACK-only sockets, silent sockets,
heartbeat failure, DNS fallback, endpoint failover, explicit proxy policy,
reconnect storms, token rotation, book sequence resync, TLS SNI, graceful
SIGTERM/Ctrl+C logic, event-loop starvation, slow balance plus moved book, time
expiration during preparation, final operator kill recheck, ambiguous submission
without retry, and user-stream disconnect/REST reconciliation fallback.

## Recommended profiles

### Windows PC and conservative Linux VPS

```dotenv
QPX_PROXY_MODE=DISABLED
QPX_WS_MAX_FRAME_BYTES=1048576
QPX_WS_SNAPSHOT_QUEUE=1
QPX_WS_TRADE_QUEUE=256
QPX_WS_CRITICAL_QUEUE=256
QPX_WS_COMPRESSION=0
QPX_WS_RECONNECT_BASE=1
QPX_WS_RECONNECT_MAX=30
QPX_WS_RECONNECT_JITTER=0.25
QPX_WS_RECOVERY_MESSAGES=3
QPX_WS_DRAIN_MS=2
QPX_EVENT_LOOP_LAG_INTERVAL=0.05
```

### Stronger Linux VPS, only after queue-pressure evidence

```dotenv
QPX_WS_MAX_FRAME_BYTES=1048576
QPX_WS_SNAPSHOT_QUEUE=1
QPX_WS_TRADE_QUEUE=1024
QPX_WS_CRITICAL_QUEUE=512
QPX_EVENT_LOOP_LAG_INTERVAL=0.02
QPX_WS_COMPRESSION=0
```

Do not increase the frame cap. Larger trade queues trade memory and staleness for
burst tolerance and should be justified by measured saturation. Optional CPU
governor, affinity, host buffers, and ulimit guidance is documented but no root,
registry, firewall, power-plan, or global network change is automated.

## 24-hour soak commands

Windows PowerShell:

```powershell
python -B .\soak_runner.py --hours 24 --mode PAPER_TRADING `
  --db-path "C:\QPX Soak\paper.db" `
  --log-dir "C:\QPX Soak\logs" `
  --event-dir "C:\QPX Soak\events"
```

Linux/VPS:

```bash
python -B soak_runner.py --hours 24 --mode PAPER_TRADING \
  --db-path /var/lib/qpx-soak/paper.db \
  --log-dir /var/lib/qpx-soak/logs \
  --event-dir /var/lib/qpx-soak/events
```

Append `--simulate` for a completely offline lifecycle. The runner refuses LIVE,
sets `QPX_ALLOW_LIVE=0`, and sets `QPX_ALLOW_WALLET_AUTH=0`.

## Remaining risks and untested items

1. No real exchange WebSocket, REST, DNS failover, explicit proxy, or user-stream
   session was opened; venue schema/heartbeat changes remain an operational risk.
2. No actual Windows PC/VPS latency test or 24-hour real-feed soak was run.
3. No cryptographic wallet signature or exchange submission was permitted, so
   real SDK signer/acknowledgement latency is unknown.
4. Trade loss is only exactly observable where a venue supplies a reliable
   sequence. Other venues expose rejection/queue/reconnect health but cannot
   prove zero upstream or transport loss.
5. The authenticated user stream is acceleration telemetry only. REST remains
   authoritative, so a REST outage still delays ambiguous-order resolution.
6. The patched parser is measurably slower than baseline due to safety checks and
   telemetry. Absolute times are small, but a low-power VPS must be soaked under
   the intended feed count before queue sizes are changed.
7. systemd was statically analyzed, not installed under `/opt/quant` in a booted
   production host.
8. Dependency vulnerability lookup and an independent security review remain
   outstanding.

## Readiness verdicts

| Mode | Verdict | Conditions |
|---|---|---|
| DRY_RUN | **PASS** | Suitable for continued isolated testing |
| PAPER_TRADING | **CONDITIONAL PASS** | Supervised first; complete 24-hour Windows/VPS real-feed soak and inspect metrics/DB |
| supervised tiny-wallet LIVE | **NOT APPROVED YET** | Requires independent audit, host-specific soak, dependency audit, operator runbook, and explicit acceptance of remaining risks |
| unattended LIVE_TRADING | **NO** | Evidence is insufficient; do not enable |

## Reproduction commands

```bash
python -m pytest -q
python -m compileall -q .
python -m pyflakes .
python -m bandit -r .
python -B benchmarks/benchmark_ws.py . --count 5000
python -B benchmarks/fault_injection.py
python -B soak_runner.py --seconds 30 --mode DRY_RUN --simulate
```

The full unified diff and raw benchmark JSON are delivered separately. The
original uploaded archive was never modified.
