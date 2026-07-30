#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The bundled systemd unit runs as the dedicated qpx account.  A root-owned
# virtualenv/database is a common source of restart loops, so root setup creates
# the account, hands this project to it, and re-executes the install unprivileged.
if [[ "${EUID}" -eq 0 ]]; then
  if ! getent group qpx >/dev/null; then
    groupadd --system qpx
  fi
  if ! id -u qpx >/dev/null 2>&1; then
    useradd --system --gid qpx --home-dir "${PROJECT_ROOT}" \
      --shell /usr/sbin/nologin qpx
  fi
  chown -R qpx:qpx "${PROJECT_ROOT}"
  exec runuser -u qpx -- env HOME="${PROJECT_ROOT}" \
    bash "${PROJECT_ROOT}/deploy/install_vps.sh"
fi

if [[ "$(id -un)" != "qpx" ]]; then
  echo "Run this VPS installer as root; it will create and switch to the qpx service user." >&2
  exit 1
fi

cd "${PROJECT_ROOT}"

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example; edit it before live trading."
fi
chmod 600 .env

PYTHONDONTWRITEBYTECODE=1 python -B vps_preflight.py --strict
PYTHONDONTWRITEBYTECODE=1 python -B test_quantum_prime_x.py
PYTHONDONTWRITEBYTECODE=1 python -B test_model_v2.py
PYTHONDONTWRITEBYTECODE=1 python -B test_global_flow.py
PYTHONDONTWRITEBYTECODE=1 python -B test_release_hardening.py
PYTHONDONTWRITEBYTECODE=1 python -B test_sync_hardening.py
PYTHONDONTWRITEBYTECODE=1 python -B test_ws_execution_upgrade.py

cat <<'MSG'

Local VPS install is ready under the dedicated qpx service account.

Next checks on the server:
  . .venv/bin/activate
  python -B vps_preflight.py --network
  python -B test_quantum_prime_x.py
  python -B test_model_v2.py
  python -B test_global_flow.py
  python -B test_release_hardening.py
  python -B test_sync_hardening.py
  python -B test_ws_execution_upgrade.py
  QPX_FORCE_DRY_RUN=1 python -B main.py --headless

For systemd:
  sudo cp deploy/qpx.service /etc/systemd/system/qpx.service
  sudo systemctl daemon-reload
  sudo systemctl enable qpx
  sudo systemctl start qpx
  journalctl -u qpx -f
MSG
