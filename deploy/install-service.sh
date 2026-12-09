#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_ROOT="/home/azureuser/app/agentic-infrastructure-incident-investigation"
SERVICE_NAME="agentic-investigator.service"

if [[ "$(id -un)" != "azureuser" ]]; then
    echo "Run this script as azureuser so the app copy has the correct owner." >&2
    exit 1
fi
if [[ ! -f "${PROJECT_ROOT}/.env" ]]; then
    echo "Missing ${PROJECT_ROOT}/.env. Configure the application first." >&2
    exit 1
fi
if [[ ! -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    echo "Missing the project's .venv Python environment." >&2
    exit 1
fi
if [[ -e "${APP_ROOT}/.venv" && ! -d "${APP_ROOT}/.venv" && ! -L "${APP_ROOT}/.venv" ]]; then
    echo "${APP_ROOT}/.venv exists and is not a directory; refusing to replace it." >&2
    exit 1
fi

install -d -m 0755 /home/azureuser/app "${APP_ROOT}"
PRESERVE_DB=()
if [[ -d "${APP_ROOT}/src/rag/db" ]]; then
    PRESERVE_DB=(--exclude='/src/rag/db/')
fi
rsync -a \
    "${PRESERVE_DB[@]}" \
    --exclude='/.git/' \
    --exclude='/.venv/' \
    --exclude='/.env' \
    --exclude='/.pytest_cache/' \
    --exclude='__pycache__/' \
    "${PROJECT_ROOT}/" "${APP_ROOT}/"
if [[ -L "${APP_ROOT}/.venv" ]]; then
    rm "${APP_ROOT}/.venv"
fi
install -d -m 0755 "${APP_ROOT}/.venv"
rsync -a --delete "${PROJECT_ROOT}/.venv/" "${APP_ROOT}/.venv/"
if [[ ! -f "${APP_ROOT}/.env" ]]; then
    install -m 0600 "${PROJECT_ROOT}/.env" "${APP_ROOT}/.env"
fi
chmod 0600 "${APP_ROOT}/.env"

sudo install -m 0644 \
    "${PROJECT_ROOT}/deploy/${SERVICE_NAME}" \
    "/etc/systemd/system/${SERVICE_NAME}"
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}"
if sudo systemctl is-active --quiet "${SERVICE_NAME}"; then
    sudo systemctl restart "${SERVICE_NAME}"
else
    sudo systemctl start "${SERVICE_NAME}"
fi
sudo systemctl --no-pager --full status "${SERVICE_NAME}"
