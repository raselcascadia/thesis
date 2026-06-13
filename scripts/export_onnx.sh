#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/fabric-yolo-train}"
RUN_NAME="${RUN_NAME:-fabric_yolov5n_320_runpod}"
WEIGHTS="${WEIGHTS:-$REPO_DIR/yolov5/runs/train/$RUN_NAME/weights/best.pt}"
IMG_SIZE="${IMG_SIZE:-320}"

cd "$REPO_DIR/yolov5"
python3 export.py --weights "$WEIGHTS" --include onnx --imgsz "$IMG_SIZE" --simplify

OUT="${WEIGHTS%.pt}.onnx"
echo "ONNX: $OUT"
mkdir -p /workspace/data/exports
cp "$OUT" /workspace/data/exports/
echo "Copied to /workspace/data/exports/"
