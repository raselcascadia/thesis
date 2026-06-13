#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
[[ -f .env ]] && { set -a; source .env; set +a; }
export DOWNLOAD_V8_DATASET="${DOWNLOAD_V8_DATASET:-1}"
export ROBOFLOW_FORMAT="${ROBOFLOW_FORMAT:-yolov5}"
export ROBOFLOW_FORMAT_V8="${ROBOFLOW_FORMAT_V8:-yolov8}"
[[ -f yolov5.tgz ]] || bash scripts/pack_yolov5.sh
exec bash scripts/run_flash_train.sh "$@"
