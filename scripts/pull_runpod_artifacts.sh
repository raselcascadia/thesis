#!/usr/bin/env bash
# Copy trained weights from a RunPod worker into models/ (run on your Mac).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$REPO_DIR/models"
RUN_NAME="${RUN_NAME:-fabric_yolov5n_320_runpod}"

usage() {
  cat <<EOF
Usage:
  $0 --from-tar /path/to/fabric-yolo-artifacts.tgz
  $0 --scp user@host:/app/yolov5/runs/train/$RUN_NAME/weights/best.pt

On the RunPod worker, create the tarball first:
  RUN_NAME=$RUN_NAME
  tar czf /tmp/fabric-yolo-artifacts.tgz \\
    /app/yolov5/runs/train/\$RUN_NAME/weights/best.pt \\
    /tmp/fabric-data/exports/best.onnx
EOF
}

mkdir -p "$MODELS_DIR"

if [[ "${1:-}" == "--from-tar" && -n "${2:-}" ]]; then
  TAR="$2"
  STAGING="$(mktemp -d)"
  trap 'rm -rf "$STAGING"' EXIT
  tar xzf "$TAR" -C "$STAGING"
  BEST="$(find "$STAGING" -name best.pt -path '*/weights/*' | head -1)"
  ONNX="$(find "$STAGING" -name best.onnx | head -1)"
  [[ -n "$BEST" ]] || { echo "ERROR: best.pt not found in $TAR"; exit 1; }
  cp "$BEST" "$MODELS_DIR/best.pt"
  if [[ -n "$ONNX" ]]; then
    cp "$ONNX" "$MODELS_DIR/best.onnx"
  fi
  ls -lh "$MODELS_DIR"/best.*
  echo "Done. Commit with: git add models/ && git commit && git push"
  exit 0
fi

if [[ "${1:-}" == "--scp" && -n "${2:-}" ]]; then
  scp "$2" "$MODELS_DIR/best.pt"
  ls -lh "$MODELS_DIR/best.pt"
  exit 0
fi

usage
exit 1
