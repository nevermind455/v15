# QUANTUM PRIME X VPS Deployment

These files run the bot as a headless service. They do not enable real orders by
themselves. Real orders require `BOT_MODE=LIVE_TRADING`, `QPX_ALLOW_LIVE=1`,
`QPX_MODEL_MODE=VALIDATED`, and fresh explicitly promoted outcome/execution
artifacts. Until then the service can collect events and score shadow decisions.

## First Server Setup

```bash
cd /opt/quant
sudo bash deploy/install_vps.sh
python -B vps_preflight.py --network
python -B test_quantum_prime_x.py
python -B test_model_v2.py
python -B test_global_flow.py
python -B test_release_hardening.py
python -B test_sync_hardening.py
python -B test_ws_execution_upgrade.py
python -B connectivity_check.py
```

The installer creates the locked-down `qpx` system account when needed, assigns
the project to it, and builds the virtual environment as that unprivileged user.
This matches `deploy/qpx.service` and prevents root-owned DB/log permission
failures after systemd starts the process.

The installer creates `.env` from `.env.example` when it is absent. Edit that
file in place; keep mode `600` and ownership with the service user. Match
`POLYMARKET_SIGNATURE_TYPE` to the actual wallet:
`0` EOA, `1` Magic proxy, `2` browser proxy/Safe, or `3` POLY_1271 deposit
wallet. Types 1-3 require the matching `POLYMARKET_FUNDER_ADDRESS`.
Read-only calls use pre-issued `POLYMARKET_API_*` credentials without signing.
If they must be derived, temporarily set `QPX_ALLOW_WALLET_AUTH=1`; this does
not unlock orders. Keep it `0` after credentials have been generated.

## Dry Run Smoke Test

```bash
QPX_FORCE_DRY_RUN=1 python -B main.py --headless
```

Stop with `Ctrl+C` after you see markets discover, predictions log, and
settlements continue. Confirm the dashboard reports global flow `TRUSTED` with
at least three fresh spot venues before considering any live unlock.

## systemd

Install the unit after adjusting paths/user if needed:

```bash
sudo cp deploy/qpx.service /etc/systemd/system/qpx.service
sudo systemctl daemon-reload
sudo systemctl enable qpx
sudo systemctl start qpx
journalctl -u qpx -f
```

The unit expects:

- project path: `/opt/quant`
- virtualenv: `/opt/quant/.venv`
- service user/group: `qpx`
- env file: `/opt/quant/.env`

It also sets `LimitNOFILE=8192`, `TasksMax=256`, a 45-second bounded shutdown,
and a strict read-only filesystem except `/opt/quant` and private temporary
storage. Verify the installed unit with `systemd-analyze verify` before starting.

Permanent configuration/preflight errors exit with status 2 and are excluded
from automatic restart. Unexpected runtime failures restart after 10 seconds.

## Live Unlock

Only after network checks, tests, and a dry-run burn-in pass:

```bash
BOT_MODE=LIVE_TRADING
QPX_ALLOW_LIVE=1
QPX_MODEL_MODE=VALIDATED
```

Then restart:

```bash
sudo systemctl restart qpx
journalctl -u qpx -f
```

The bot logs to `logs/live/` in live mode and uses `quantum_prime_x_live.db`.

See `DEPLOYMENT_PERFORMANCE.md` for conservative WebSocket profiles, optional
operator-side CPU/network checks, and the 24-hour non-live soak command. None of
those recommendations enables orders or makes system-wide changes automatically.
