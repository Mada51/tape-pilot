#!/usr/bin/env bash
# =============================================================================
# tape-pilot AWS Lightsail (Ubuntu 24.04 LTS, ap-northeast-2) Initial Setup
# Usage: bash deploy/setup_lightsail.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "[1/5] Setting server timezone to Asia/Seoul..."
sudo timedatectl set-timezone Asia/Seoul
timedatectl status | grep -E "Time zone|Local time" || true

echo "[2/5] Installing system packages (python3, python3-venv, python3-pip, git, sqlite3)..."
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  python3 \
  python3-venv \
  python3-pip \
  git \
  sqlite3

echo "[3/5] Creating Python virtualenv and installing tape-pilot dependencies..."
cd "${PROJECT_DIR}"
if [[ ! -d "${PROJECT_DIR}/.venv" ]]; then
  python3 -m venv "${PROJECT_DIR}/.venv"
fi
"${PROJECT_DIR}/.venv/bin/pip" install --upgrade pip
"${PROJECT_DIR}/.venv/bin/pip" install -e ".[dev]"

echo "[4/5] Ensuring .env exists with restricted permissions (chmod 600)..."
if [[ ! -f "${PROJECT_DIR}/.env" ]]; then
  cp "${PROJECT_DIR}/.env.example" "${PROJECT_DIR}/.env"
  echo "  -> Created .env from .env.example (fill in KIWOOM / LLM credentials before starting)."
else
  echo "  -> Existing .env preserved."
fi
chmod 600 "${PROJECT_DIR}/.env"

echo "[5/5] Creating runtime directories (data/, logs/, exports/)..."
mkdir -p "${PROJECT_DIR}/data" "${PROJECT_DIR}/logs" "${PROJECT_DIR}/exports"

echo ""
echo "============================================================================="
echo "  tape-pilot Lightsail setup complete!"
echo "============================================================================="
echo "  Next steps:"
echo "    1) Edit secrets:    nano ${PROJECT_DIR}/.env"
echo "    2) Smoke-test APIs: .venv/bin/python scripts/probe_kiwoom_paper.py --symbol 005930"
echo "                        .venv/bin/python scripts/probe_llm.py --thinking-level low"
echo "    3) Install systemd units & KST 08:45/15:25 timers (see docs/DEPLOY_LIGHTSAIL.md)"
echo "============================================================================="
