#!/usr/bin/env bash
# Train YOLOv5n, YOLOv5s, YOLOv8n on Roboflow-only dataset (architecture comparison).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
[[ -f "$REPO_DIR/.env" ]] && { set -a; source "$REPO_DIR/.env"; set +a; }

IMG_SIZE="${IMG_SIZE:-320}"
EPOCHS="${EPOCHS:-120}"
PATIENCE="${PATIENCE:-50}"
BATCH_SIZE="${BATCH_SIZE:--1}"
WORKERS="${WORKERS:-4}"
CACHE="${CACHE:-ram}"
DEVICE="${DEVICE:-0}"
DFAB_DIR="${DFAB_DIR:-/workspace/data/dfab-v5}"
DFAB_V8_DIR="${DFAB_V8_DIR:-/workspace/data/dfab-v8}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$REPO_DIR/models" "$REPO_DIR/runs/compare"
SUMMARY="$REPO_DIR/runs/compare/all_models_summary.json"
echo "[]" > "$SUMMARY"

bash "$REPO_DIR/scripts/ensure_yolo_fonts.sh"

append_summary() {
  "$PYTHON" - "$SUMMARY" "$1" "$2" "$3" "$4" <<'PY'
import json, sys
path, backend, model, run_name, best = sys.argv[1:6]
rows = json.loads(open(path).read()) if open(path).read().strip() else []
rows.append({"backend": backend, "model": model, "run_name": run_name, "best_pt": best})
open(path, "w").write(json.dumps(rows, indent=2))
PY
}

train_yolov5() {
  local model="$1" run_name="$2"
  echo "========== YOLOv5 $model =========="
  TRAIN_BACKEND=yolov5 YOLO_MODEL="$model" WEIGHTS="yolov5/${model}.pt" FINETUNE=0 \
    BALANCE_CLASSES="${BALANCE_CLASSES:-1}" IMAGE_WEIGHTS="${IMAGE_WEIGHTS:-1}" \
    CLOSE_MOSAIC="${CLOSE_MOSAIC:-15}" HYP_FILE="${HYP_FILE:-data/hyps/hyp.fabric-balanced.yaml}" \
    RUN_NAME="$run_name" IMG_SIZE="$IMG_SIZE" EPOCHS="$EPOCHS" PATIENCE="$PATIENCE" \
    BATCH_SIZE="$BATCH_SIZE" WORKERS="$WORKERS" CACHE="$CACHE" DEVICE="$DEVICE" DFAB_DIR="$DFAB_DIR" \
    bash "$REPO_DIR/scripts/train.sh"
  local best="$REPO_DIR/yolov5/runs/train/$run_name/weights/best.pt"
  cp "$best" "$REPO_DIR/models/${model}_best.pt"
  append_summary "$SUMMARY" yolov5 "$model" "$run_name" "$best"
}

train_yolov8() {
  local model="${1:-yolov8n}" run_name="${2:-fabric_yolov8n_${IMG_SIZE}_compare}"
  echo "========== Ultralytics $model =========="
  YOLO_MODEL="$model" WEIGHTS="${model}.pt" RUN_NAME="$run_name" \
    BALANCE_CLASSES="${BALANCE_CLASSES:-1}" CLS_PW="${CLS_PW:-0.5}" \
    COPY_PASTE="${COPY_PASTE:-0.25}" MOSAIC="${MOSAIC:-0.85}" CLOSE_MOSAIC="${CLOSE_MOSAIC:-15}" \
    IMG_SIZE="$IMG_SIZE" EPOCHS="$EPOCHS" PATIENCE="$PATIENCE" \
    BATCH_SIZE="$BATCH_SIZE" WORKERS="$WORKERS" CACHE="$CACHE" DEVICE="$DEVICE" \
    DFAB_DIR="$DFAB_V8_DIR" REPO_DIR="$REPO_DIR" PYTHON="$PYTHON" \
    "$PYTHON" "$REPO_DIR/scripts/train_ultralytics.py"
  local best="$REPO_DIR/runs/yolov8/$run_name/weights/best.pt"
  append_summary "$SUMMARY" ultralytics "$model" "$run_name" "$best"
}

train_yolov5 yolov5n "fabric_yolov5n_${IMG_SIZE}_compare"
train_yolov5 yolov5s "fabric_yolov5s_${IMG_SIZE}_compare"
train_yolov8 yolov8n "fabric_yolov8n_${IMG_SIZE}_compare"

echo "Done. Summary: $SUMMARY"
ls -la "$REPO_DIR/models/"*_best.pt 2>/dev/null || true
