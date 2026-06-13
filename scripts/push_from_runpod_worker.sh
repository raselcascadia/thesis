#!/usr/bin/env bash
# Push training outputs from a RunPod worker into github.com/raselcascadia/thesiscode
#
# On the worker (after training finished):
#   export GITHUB_TOKEN=ghp_xxxx   # fine-grained or classic PAT with repo write
#   export RUN_NAME=fabric_yolov5n_320_runpod
#   bash /app/scripts/push_from_runpod_worker.sh
#
# If artifacts/train/$RUN_NAME already exists in the repo, the script uses
# artifacts/train/${RUN_NAME}_v2, _v3, ... automatically. Override with:
#   export ARTIFACTS_NAME=fabric_yolov5n_320_v2
#
# Or clone first if /app has no git:
#   git clone https://github.com/raselcascadia/thesiscode.git /tmp/thesiscode
#   GITHUB_TOKEN=ghp_xxx bash /tmp/thesiscode/scripts/push_from_runpod_worker.sh
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/raselcascadia/thesiscode.git}"
RUN_NAME="${RUN_NAME:-fabric_yolov5n_320_runpod}"
TRAIN_SRC="${TRAIN_SRC:-/app/yolov5/runs/train/$RUN_NAME}"
WORK_DIR="${WORK_DIR:-/tmp/thesiscode-push}"

if [[ -z "${GITHUB_TOKEN:-}" ]]; then
  echo "ERROR: export GITHUB_TOKEN=ghp_... (GitHub → Settings → Developer settings → PAT)"
  exit 1
fi

if [[ ! -d "$TRAIN_SRC" ]]; then
  echo "ERROR: training folder not found: $TRAIN_SRC"
  echo "  ls /app/yolov5/runs/train/"
  exit 1
fi

# Remove accidental nested git repo (git init inside runs/)
rm -rf /app/yolov5/runs/.git 2>/dev/null || true

AUTH_URL="https://${GITHUB_TOKEN}@github.com/raselcascadia/thesiscode.git"
rm -rf "$WORK_DIR"
git clone "$AUTH_URL" "$WORK_DIR"
cd "$WORK_DIR"

git config user.email "${GIT_AUTHOR_EMAIL:-runpod-worker@local}"
git config user.name "${GIT_AUTHOR_NAME:-RunPod Worker}"

# Use a new folder if this run name already exists in the repo (keep prior runs).
resolve_artifacts_dir() {
  local base="artifacts/train"
  if [[ -n "${ARTIFACTS_NAME:-}" ]]; then
    echo "$base/$ARTIFACTS_NAME"
    return
  fi
  if [[ ! -d "$base/$RUN_NAME" ]]; then
    echo "$base/$RUN_NAME"
    return
  fi
  local n=2
  while [[ -d "$base/${RUN_NAME}_v${n}" ]]; do
    n=$((n + 1))
  done
  echo "$base/${RUN_NAME}_v${n}"
}

ARTIFACTS_DIR="$(resolve_artifacts_dir)"
DEST_NAME="${ARTIFACTS_DIR#artifacts/train/}"
if [[ "$DEST_NAME" != "$RUN_NAME" ]]; then
  echo "==> artifacts/train/$RUN_NAME already exists — using artifacts/train/$DEST_NAME"
fi

mkdir -p "models" "$ARTIFACTS_DIR/weights"

echo "==> Copy training run: $TRAIN_SRC -> $ARTIFACTS_DIR"
rsync -a \
  --exclude='*.cache' \
  "$TRAIN_SRC/" "$ARTIFACTS_DIR/"

# Convenience copies at repo root
cp -f "$ARTIFACTS_DIR/weights/best.pt" models/best.pt
if [[ -f "$ARTIFACTS_DIR/weights/best.onnx" ]]; then
  cp -f "$ARTIFACTS_DIR/weights/best.onnx" models/best.onnx
fi
if [[ -f /tmp/fabric-data/exports/best.onnx ]]; then
  cp -f /tmp/fabric-data/exports/best.onnx models/best.onnx
fi
if [[ -f /tmp/fabric-data/exports/best.pt ]]; then
  cp -f /tmp/fabric-data/exports/best.pt models/best.pt
fi

du -sh models "$ARTIFACTS_DIR"

git add models/ "$ARTIFACTS_DIR/"
git status

if git diff --staged --quiet; then
  echo "Nothing new to commit."
  exit 0
fi

git commit -m "Add RunPod training run $DEST_NAME (weights + results)"
git push origin main

echo ""
echo "Pushed to $REPO_URL"
echo "  models/best.pt"
echo "  models/best.onnx (if exported)"
echo "  $ARTIFACTS_DIR/  (full run folder: plots, results.csv, weights, ...)"
