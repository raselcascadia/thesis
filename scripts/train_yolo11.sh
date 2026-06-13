#!/usr/bin/env bash
# Train YOLO11 (Ultralytics) on merged dFab-7 + baseline normals — same dataset as train.sh
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/fabric-yolo-train}"
DFAB_DIR="${DFAB_DIR:-/workspace/data/dfab-v7}"

cd "$REPO_DIR"

if [[ -f "$REPO_DIR/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$REPO_DIR/.env"
  set +a
fi

export REPO_DIR DFAB_DIR

echo "==> install ultralytics (YOLO11)"
python3 -m pip install -q "ultralytics>=8.3.0"

echo "==> train YOLO11"
python3 "$REPO_DIR/scripts/train_yolo11.py"
