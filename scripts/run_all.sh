#!/usr/bin/env bash
# Full pipeline: setup + train + ONNX export
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/setup.sh"
bash "$SCRIPT_DIR/train.sh"
bash "$SCRIPT_DIR/export_onnx.sh"
