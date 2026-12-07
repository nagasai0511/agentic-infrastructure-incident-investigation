#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT="/home/azureuser/subash/agentic-infrastructure-incident-investigation"
APP_ROOT="/home/azureuser/app/agentic-infrastructure-incident-investigation"

if [[ ! -d "${SOURCE_ROOT}/src" || ! -d "${APP_ROOT}" ]]; then
    echo "Source checkout or dedicated app directory is missing." >&2
    exit 1
fi

exec /usr/bin/rsync -a --delete \
    --exclude='/.git/' \
    --exclude='/.venv/' \
    --exclude='/.env' \
    --exclude='/.pytest_cache/' \
    --exclude='__pycache__/' \
    "${SOURCE_ROOT}/" "${APP_ROOT}/"
