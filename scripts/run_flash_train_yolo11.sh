#!/usr/bin/env bash
# Flash train: YOLO11 on same dFab-7 + baseline dataset as YOLOv5 runs.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

export TRAIN_BACKEND="${TRAIN_BACKEND:-ultralytics}"
export YOLO_MODEL="${YOLO_MODEL:-yolo11n}"
export RUN_NAME="${RUN_NAME:-fabric_yolo11n_320_runpod}"
export FINETUNE="${FINETUNE:-0}"
export WEIGHTS="${WEIGHTS:-yolo11n.pt}"

echo "TRAIN_BACKEND=$TRAIN_BACKEND YOLO_MODEL=$YOLO_MODEL RUN_NAME=$RUN_NAME"
echo "Note: YOLOv5 models/best.pt cannot finetune YOLO11 — using $WEIGHTS"

exec bash "$REPO_DIR/scripts/run_flash_train.sh" "$@"
