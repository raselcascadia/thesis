#!/usr/bin/env bash
# Setup: Roboflow-only dataset (no baseline merge). Optional YOLOv8-format download.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/fabric-yolo-compare}"
DATA_ROOT="${DATA_ROOT:-/workspace/data}"
export DATA_ROOT
export DFAB_DIR="${DFAB_DIR:-$DATA_ROOT/dfab-v5}"
export DFAB_V8_DIR="${DFAB_V8_DIR:-$DATA_ROOT/dfab-v8}"

cd "$REPO_DIR"
[[ -f "$REPO_DIR/.env" ]] && { set -a; source "$REPO_DIR/.env"; set +a; }

ROBOFLOW_FORMAT="${ROBOFLOW_FORMAT:-yolov5}"
ROBOFLOW_FORMAT_V8="${ROBOFLOW_FORMAT_V8:-yolov8}"
DOWNLOAD_V8_DATASET="${DOWNLOAD_V8_DATASET:-1}"
PYTHON="${PYTHON:-python3}"

if [[ "${FLASH_WORKER:-0}" == "1" ]]; then
  echo "==> skip pip (FLASH_WORKER=1; train_flash.py already installed deps)"
else
  echo "==> pip install"
  "$PYTHON" -m pip install -U pip
  "$PYTHON" -m pip install -r "$REPO_DIR/requirements-runpod.txt"
  "$PYTHON" -m pip install -q "ultralytics>=8.3.0"
fi

bash "$REPO_DIR/scripts/ensure_yolo_fonts.sh"

if [[ -n "${DFAB_GDRIVE_FILE_ID:-}" ]]; then
  "$PYTHON" "$REPO_DIR/scripts/download_dfab_gdrive.py"
elif [[ -n "${ROBOFLOW_API_KEY:-}" ]]; then
  echo "==> Roboflow download (format=$ROBOFLOW_FORMAT) -> $DFAB_DIR"
  ROBOFLOW_FORMAT="$ROBOFLOW_FORMAT" DFAB_DIR="$DFAB_DIR" \
    "$PYTHON" "$REPO_DIR/scripts/download_dfab_roboflow.py" --format "$ROBOFLOW_FORMAT" --dest "$DFAB_DIR"
  if [[ "$DOWNLOAD_V8_DATASET" == "1" ]]; then
    echo "==> Roboflow download (format=$ROBOFLOW_FORMAT_V8) -> $DFAB_V8_DIR"
    ROBOFLOW_FORMAT="$ROBOFLOW_FORMAT_V8" DFAB_DIR="$DFAB_V8_DIR" \
      "$PYTHON" "$REPO_DIR/scripts/download_dfab_roboflow.py" --format "$ROBOFLOW_FORMAT_V8" --dest "$DFAB_V8_DIR"
  fi
else
  echo "ERROR: set ROBOFLOW_API_KEY or DFAB_GDRIVE_FILE_ID"; exit 1
fi

echo "==> YOLOv5 pretrained weights"
for model in yolov5n yolov5s; do
  W="$REPO_DIR/yolov5/${model}.pt"
  [[ -f "$W" ]] || "$PYTHON" -c "import torch; torch.hub.download_url_to_file('https://github.com/ultralytics/yolov5/releases/download/v6.2/${model}.pt', '$W')"
done

echo "Setup done. dfab-v5=$DFAB_DIR  dfab-v8=$DFAB_V8_DIR"
echo "Next: bash scripts/train_all_compare.sh"
