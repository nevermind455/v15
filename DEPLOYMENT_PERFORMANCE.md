# QPX WebSocket and Execution Deployment Guide

These profiles keep the same trading, model, risk, stale-feed, time-window,
liquidity, wallet-authentication, and `QPX_ALLOW_LIVE` gates. They tune bounded
transport buffers and observability only. Start with the conservative profile;
change one variable at a time and compare p95/p99 and event-loop lag.

## Conservative defaults (all platforms)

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

`max_queue` is a websockets flow-control high-water mark. Snapshot feeds may
coalesce already-buffered replaceable state; trade, fill, order, settlement, and
lifecycle events are never intentionally coalesced or discarded. Queue pressure,
snapshot coalescing, and sequence-derived estimated trade loss are reported.
Loss on venues without sequence numbers cannot be proven from the client alone.

The implementation leaves per-message compression off. Small market frames do
not justify decompression CPU until a workload-specific benchmark says otherwise.
Python asyncio/websockets already enables `TCP_NODELAY`; the application does not
apply unsupported socket mutations.

## Windows PC

Use 64-bit Python 3.12 and the native asyncio event loop. `uvloop` is neither
installed nor selected on Windows. Keep the conservative queue profile above; on
a busy workstation, the best latency improvement is to close CPU-heavy software
and prevent sleep while the bot is running.

Optional operator actions (not performed by QPX):

- Keep Windows Time synchronized and verify it before a session.
- Put the project, database, logs, and event directory on a local SSD rather than
  a synchronized OneDrive/Dropbox folder.
- Restrict `.env` to the bot account. From an elevated PowerShell, inspect with
  `icacls .env`; remove inherited broad access according to your account policy.
- Quote paths containing spaces. The regression suite includes a database path
  with spaces.

Do not change the registry, firewall, global TCP settings, or power plan merely
to chase a benchmark. Measure first.

## Small Linux VPS (one vCPU, 1–2 GiB)

Use the conservative defaults. `uvloop` is selected only when installed and
falls back cleanly to native asyncio. Keep `QPX_EVENT_LOOP_LAG_INTERVAL=0.05` and
do not raise trade queues until monitoring shows sustained pressure. The bundled
systemd unit caps tasks, raises only the process file-descriptor limit, blocks
core dumps, and gives shutdown 45 seconds.

```bash
sudo systemd-analyze verify /etc/systemd/system/qpx.service
sudo systemctl show qpx -p User -p Group -p LimitNOFILE -p TasksMax -p TimeoutStopUSec
```

## Stronger Linux VPS (two or more dedicated vCPUs)

Only after a baseline indicates queue pressure, test:

```dotenv
QPX_WS_TRADE_QUEUE=1024
QPX_WS_CRITICAL_QUEUE=512
QPX_EVENT_LOOP_LAG_INTERVAL=0.02
```

The frame limit remains 1 MiB and snapshot queue remains one. Larger queues trade
memory and older data for burst tolerance; they do not make network transit
faster.

Optional measured host tuning (never run by the installer):

- CPU governor: inspect `cpupower frequency-info`; test `performance` only on a
  dedicated host where power/thermal policy permits it.
- CPU affinity: use a systemd drop-in such as `CPUAffinity=1` only after comparing
  event-loop p99 with and without it. Do not pin QPX onto an oversubscribed vCPU.
- Network buffers: inspect `sysctl net.core.rmem_max net.core.wmem_max` and socket
  queue pressure first. Raising host-wide maxima rarely helps small WebSocket
  frames and requires root plus a rollback plan.
- File descriptors: the unit's `LimitNOFILE=8192` is sufficient for this fixed
  feed set; a larger global `ulimit` is unnecessary.

## Proxy and TLS

`QPX_PROXY_MODE=DISABLED` is the default and prevents inherited desktop/systemd
proxy variables from entering WebSocket, aiohttp, or the CLOB SDK pools. Use
`EXPLICIT` plus a validated `QPX_PROXY_URL` only when intentionally required.
`AUTO` is rejected in LIVE mode. TLS certificate and hostname verification are
never disabled. When DNS caching supplies a pre-resolved IP, the original host is
retained for TLS SNI and certificate validation. DNS pre-resolution is bypassed
when a proxy owns routing.

## 24-hour non-live soak commands

Windows PowerShell, from the project directory:

```powershell
python -B .\soak_runner.py --hours 24 --mode PAPER_TRADING
```

Linux PC or VPS:

```bash
python -B soak_runner.py --hours 24 --mode PAPER_TRADING
```

For a completely offline lifecycle soak, append `--simulate`. The runner forces
`QPX_ALLOW_LIVE=0`, refuses LIVE mode, and requests graceful Ctrl+Break/SIGTERM at
the deadline. Use explicit `--db-path`, `--log-dir`, and `--event-dir` values to
isolate a test run.

After a soak:

```bash
python - <<'PY'
import os, sqlite3
path = os.environ.get("QPX_DB_PATH", "quantum_prime_x.db")
con = sqlite3.connect(path)
print(con.execute("PRAGMA quick_check").fetchone()[0])
con.close()
PY
```

Review reconnect storms, event-loop p99/max, queue pressure, malformed/stale
frames, snapshot coalescing, estimated trade loss, unresolved order intents, and
shutdown duration—not only average latency.
