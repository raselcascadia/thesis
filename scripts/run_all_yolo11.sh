#!/usr/bin/env bash
# Full pipeline: setup (same data as YOLOv5) + YOLO11 train + ONNX export
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/setup.sh"
bash "$SCRIPT_DIR/train_yolo11.sh"
