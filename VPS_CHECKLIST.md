# VPS Deployment Checklist — QPX 3000-Market Run

Goal: collect 3000 official settled markets (~11 days at 24/7 uptime), then run
`python walkforward_v2.py` for the model verdict. Everything below stays in
DRY_RUN — no real orders are possible without four separate live flags.

## 1. Pick the VPS
- [ ] Location: **EU or US** (not your home region — Deribit is blocked/DNS-poisoned
      from your current ISP; this run needs it reachable so perp features record).
- [ ] Specs: 2 vCPU / 2 GB RAM / 20 GB disk is plenty. Ubuntu 22.04+.

## 2. Upload the project
- [ ] Copy the project to `/opt/quant` (scp/rsync/git). EXCLUDE from copy:
      `__pycache__`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `logs/`,
      `data/events/`, `*.db*` (start the VPS with a fresh database).

## 3. Install (repo's own installer)
```bash
cd /opt/quant
sudo bash deploy/install_vps.sh
# The installer creates .env (mode 600) if absent; edit it in place afterward.
```

## 4. Verify BEFORE starting the service
```bash
source .venv/bin/activate
python -B vps_preflight.py --network       # must end failures=0
python -m pytest -q                        # must pass the complete packaged suite
python -B test_ws_execution_upgrade.py     # loopback WS + execution fault injection
python -B connectivity_check.py            # ALL feeds green — Deribit especially!
timedatectl                                # confirm clock is NTP-synced
```
**Deribit is the one to watch** — it never connected from the home PC. If it
connects here, all 5 perp features start recording and data quality jumps.

## 5. Start the service (auto-restart + boot persistence)
```bash
sudo cp deploy/qpx.service /etc/systemd/system/qpx.service
sudo systemctl daemon-reload && sudo systemctl enable --now qpx
journalctl -u qpx -f                       # watch first market cycle settle
```

## 6. Daily check (from your PC)
- [ ] Edit `check-bot.bat` on your desktop: set `VPS_IP`. Double-click daily.
      Healthy = market count climbing ~288/day, recent settlement timestamp,
      no repeated LastError.
- [ ] Day 1: `python edge_research.py` (first signal-vs-market evidence at ~100 markets)
- [ ] Day 4+: `python maker_sim.py` (maker-vs-taker at meaningful sample size)

## 7. At 3000 markets (~day 11-14)
```bash
python -B dataset_builder.py               # check "model-usable" count
python -B walkforward_v2.py                # the verdict — validated true/false
```
Either result is a win: validated -> shadow promotion path begins;
not validated -> the market's answer, learned for $0.

## Session findings already fixed (nothing to do, listed for context)
- ret_1/velocity_1 features dead at Chainlink tick cadence — FIXED
- feature_coverage falsely recorded as 0.0 — FIXED
- Polymarket 429 handled before JSON parse — FIXED
- Dashboard now shows expiry countdown + entry share price
- OneDrive file-lock errors: not applicable on VPS (was PC-only)
