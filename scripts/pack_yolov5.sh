#!/usr/bin/env bash
# Pack patched yolov5/ for Flash deploy (yolov5/ is excluded from flash build scan).
# Output is yolov5.tgz — Flash auto-ignores *.tar.gz but not *.tgz.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ ! -d yolov5 ]] || [[ ! -f yolov5/train.py ]]; then
  echo "ERROR: yolov5/train.py not found under $REPO_DIR"
  exit 1
fi

for old in yolov5.tgz yolov5.tar.gz; do
  if [[ -f "$old" ]]; then
    echo "==> removing existing archive: $old"
    rm -f "$old"
  fi
done

echo "==> packing yolov5/ -> yolov5.tgz"
tar czf yolov5.tgz \
  --exclude='yolov5/runs' \
  --exclude='yolov5/*.pt' \
  --exclude='yolov5/**/*.cache' \
  --exclude='yolov5/.git' \
  yolov5

echo "Created $(du -h yolov5.tgz | awk '{print $1}') yolov5.tgz"
