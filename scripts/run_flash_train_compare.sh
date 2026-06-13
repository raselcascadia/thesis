#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
[[ -f .env ]] && { set -a; source .env; set +a; }
export DOWNLOAD_V8_DATASET="${DOWNLOAD_V8_DATASET:-1}"
export ROBOFLOW_FORMAT="${ROBOFLOW_FORMAT:-yolov5}"
export ROBOFLOW_FORMAT_V8="${ROBOFLOW_FORMAT_V8:-yolov8}"

EXPECTED_BUILD="$(bash "$REPO_DIR/scripts/flash_build_tag.sh")"
echo "Expected in RunPod logs: train_flash build ${EXPECTED_BUILD}"
if [[ -f .flash/flash_manifest.json ]]; then
  DEPLOYED_AT="$(python3 - <<'PY'
import json
from pathlib import Path
m = json.loads(Path(".flash/flash_manifest.json").read_text())
print(m.get("generated_at", "unknown"))
PY
)"
  echo "Last flash deploy: ${DEPLOYED_AT}"
fi
echo "If RunPod shows an older build, cancel the job → flash_deploy.sh → wait 90s → retry."
echo ""

[[ -f yolov5.tgz ]] || bash scripts/pack_yolov5.sh
exec bash scripts/run_flash_train.sh "$@"
