#!/usr/bin/env bash
# Deploy to RunPod Flash without bundling heavy Linux wheels on your Mac.
# Excluded packages are installed on the GPU worker at job start (see train_flash.py).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ ! -f yolov5.tgz ]] || [[ yolov5/train.py -nt yolov5.tgz ]]; then
  echo "==> packing yolov5.tgz (first time or yolov5/ changed)"
  bash "$REPO_DIR/scripts/pack_yolov5.sh"
fi

if [[ ! -f .env ]]; then
  echo "ERROR: copy env.example to .env and set ROBOFLOW_API_KEY or DFAB_GDRIVE_FILE_ID"
  exit 1
fi

TRAIN_FLASH_BUILD="$(bash "$REPO_DIR/scripts/flash_build_tag.sh")"

# Keep Mac build fast: skip bundling large wheels (worker pip-installs these).
EXCLUDE=(
  gdown
  roboflow
  pyyaml
  opencv-python-headless
  pandas
  matplotlib
  seaborn
  scipy
  tqdm
  tensorboard
  thop
  protobuf
  ipython
  pillow
  onnx
  onnx-simplifier
  numpy
)

echo "==> undeploy old workers (forces fresh code; ignore error if first deploy)"
flash undeploy fabric-yolo-compare 2>/dev/null || true
sleep 15

echo "==> local build tag: ${TRAIN_FLASH_BUILD} (must match RunPod log line)"

echo "==> flash deploy (deps install on GPU worker, not bundled locally)"
flash deploy --exclude "$(IFS=,; echo "${EXCLUDE[*]}")"

echo ""
echo "Deployed. Expected RunPod log line:"
echo "  train_flash build ${TRAIN_FLASH_BUILD}"
echo ""
echo "IMPORTANT — avoid stale workers:"
echo "  1. RunPod console → Endpoints → fabric-yolo-compare → cancel any IN_QUEUE/RUNNING jobs"
echo "  2. Wait 90s after this deploy (not 10s)"
echo "  3. Then: bash scripts/run_flash_train_compare.sh"
echo ""
echo "If logs show an OLDER build tag, the job started before deploy finished."
