#!/usr/bin/env bash
# Run train_flash.py with the Python that has runpod-flash (pipx venv).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ -n "${FLASH_PYTHON:-}" ]] && "$FLASH_PYTHON" -c "import runpod_flash" 2>/dev/null; then
  PY="$FLASH_PYTHON"
elif command -v flash >/dev/null 2>&1; then
  FLASH_BIN="$(command -v flash)"
  CANDIDATE="$(cd "$(dirname "$FLASH_BIN")/.." && pwd)/pipx/venvs/runpod-flash/bin/python"
  if [[ -x "$CANDIDATE" ]]; then
    PY="$CANDIDATE"
  fi
fi

if [[ -z "${PY:-}" ]]; then
  CANDIDATE="$HOME/.local/pipx/venvs/runpod-flash/bin/python"
  if [[ -x "$CANDIDATE" ]]; then
    PY="$CANDIDATE"
  fi
fi

if [[ -z "${PY:-}" ]] || ! "$PY" -c "import runpod_flash" 2>/dev/null; then
  echo "ERROR: runpod_flash not found."
  echo "Install Flash: pipx install runpod-flash"
  echo "Or set FLASH_PYTHON to a Python with runpod-flash installed."
  exit 1
fi

# Training + pip install + downloads can take hours; default Flash client timeout is 90s.
export FLASH_SENTINEL_TIMEOUT="${FLASH_SENTINEL_TIMEOUT:-14400}"

echo "Client timeout: ${FLASH_SENTINEL_TIMEOUT}s (set FLASH_SENTINEL_TIMEOUT to override)"
echo "Live training logs: RunPod console → Endpoints → fabric-yolo-compare → Logs"
echo "Job still runs on RunPod if this terminal disconnects — check RunPod endpoint logs."

exec "$PY" "$REPO_DIR/train_flash.py" "$@"
