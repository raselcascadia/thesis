#!/usr/bin/env bash
# Pull compare results from GitHub after push_compare_results.sh (run on Mac).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RESULTS_DIR="$REPO_ROOT/runpod/fabric-yolo-compare/results/latest"
MODELS_DIR="$REPO_ROOT/runpod/fabric-yolo-compare/models"

cd "$REPO_ROOT"
git pull origin "${GIT_BRANCH:-main}"

if [[ ! -d "$RESULTS_DIR" ]]; then
  echo "No results/latest/ yet. Run push_compare_results.sh on the RunPod worker first."
  exit 1
fi

mkdir -p "$MODELS_DIR"
for f in yolov5n_best.pt yolov5s_best.pt yolov8n_best.pt; do
  if [[ -f "$RESULTS_DIR/$f" ]]; then
    cp -f "$RESULTS_DIR/$f" "$MODELS_DIR/$f"
    echo "  $MODELS_DIR/$f"
  fi
done

echo ""
echo "Results: $RESULTS_DIR"
ls -lh "$RESULTS_DIR"/*.{pt,json} 2>/dev/null || ls -lh "$RESULTS_DIR"
