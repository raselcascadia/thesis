#!/usr/bin/env bash
# Push fabric-yolo-compare results to GitHub using a PAT.
# Works with partial runs (e.g. YOLOv5n + YOLOv5s done, YOLOv8 failed).
#
# Run ON the RunPod worker after training (Flash web terminal):
#
#   export GITHUB_TOKEN=github_pat_xxxx
#   export REPO_URL=https://github.com/raselcascadia/thesis.git
#   export GIT_BRANCH=main
#   bash /app/scripts/push_compare_results.sh
#
# Then on your Mac (inside runpod/fabric-yolo-compare):
#   git pull
#   ls results/latest/
#
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/raselcascadia/thesis.git}"
GIT_BRANCH="${GIT_BRANCH:-main}"
APP_DIR="${APP_DIR:-/app}"
WORK_DIR="${WORK_DIR:-/tmp/compare-push}"
STAMP="${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"
DEST_NAME="${DEST_NAME:-compare_${STAMP}}"

if [[ -z "${GITHUB_TOKEN:-}" ]]; then
  echo "ERROR: export GITHUB_TOKEN=github_pat_... or ghp_..."
  echo "  GitHub → Settings → Developer settings → Personal access tokens"
  echo "  Needs: repo (read/write) for classic PAT, or Contents read/write for fine-grained"
  exit 1
fi

if [[ "$REPO_URL" =~ github\.com[:/]([^/]+)/([^/.]+) ]]; then
  GH_OWNER="${BASH_REMATCH[1]}"
  GH_REPO="${BASH_REMATCH[2]}"
else
  echo "ERROR: REPO_URL must be https://github.com/owner/repo.git"
  exit 1
fi

AUTH_URL="https://${GITHUB_TOKEN}@github.com/${GH_OWNER}/${GH_REPO}.git"

resolve_results_subdir() {
  local root="$1"
  if [[ -n "${RESULTS_SUBDIR:-}" ]]; then
    echo "$RESULTS_SUBDIR"
  elif [[ -f "$root/train_flash.py" ]]; then
    echo "results"
  elif [[ -f "$root/runpod/fabric-yolo-compare/train_flash.py" ]]; then
    echo "runpod/fabric-yolo-compare/results"
  elif [[ -d "$root/runpod/fabric-yolo-compare" ]]; then
    echo "runpod/fabric-yolo-compare/results"
  else
    echo "results"
  fi
}

collect_src() {
  local label="$1"
  local path="$2"
  if [[ -e "$path" ]]; then
    echo "  found $label: $path" >&2
    printf '%s\n' "$path"
  fi
}

echo "==> Collecting artifacts under $APP_DIR"

mapfile -t CANDIDATES < <(
  {
    collect_src "summary" "$APP_DIR/runs/compare/all_models_summary.json"
    collect_src "yolov5n" "$APP_DIR/models/yolov5n_best.pt"
    collect_src "yolov5s" "$APP_DIR/models/yolov5s_best.pt"
    collect_src "yolov8n" "$APP_DIR/models/yolov8n_best.pt"
    collect_src "exports" "/runpod-volume/fabric-yolo-data/exports/compare_summary.json"
    collect_src "exports" "/tmp/fabric-data/exports/compare_summary.json"
    for run in \
      "$APP_DIR/yolov5/runs/train/fabric_yolov5n_"* \
      "$APP_DIR/yolov5/runs/train/fabric_yolov5s_"* \
      "$APP_DIR/runs/yolov8/fabric_yolov8n_"*; do
      [[ -d "$run" ]] && printf '%s\n' "$run"
    done
  } | sort -u
)

if [[ ${#CANDIDATES[@]} -eq 0 ]]; then
  echo "ERROR: no artifacts found. Try:"
  echo "  ls -la $APP_DIR/models/"
  echo "  ls -la $APP_DIR/yolov5/runs/train/"
  echo "  ls -la $APP_DIR/runs/yolov8/"
  exit 1
fi

HAS_V5N=0 HAS_V5S=0 HAS_V8=0
[[ -f "$APP_DIR/models/yolov5n_best.pt" ]] && HAS_V5N=1
[[ -f "$APP_DIR/models/yolov5s_best.pt" ]] && HAS_V5S=1
[[ -f "$APP_DIR/models/yolov8n_best.pt" ]] && HAS_V8=1
MODELS_FOUND=$((HAS_V5N + HAS_V5S + HAS_V8))
echo "==> models found: yolov5n=$HAS_V5N yolov5s=$HAS_V5S yolov8n=$HAS_V8"

rm -rf "$WORK_DIR"
git clone --depth 1 -b "$GIT_BRANCH" "$AUTH_URL" "$WORK_DIR" 2>/dev/null || {
  git clone --depth 1 "$AUTH_URL" "$WORK_DIR"
  cd "$WORK_DIR" && git checkout -b "$GIT_BRANCH" 2>/dev/null || git checkout "$GIT_BRANCH"
  cd - >/dev/null
}

RESULTS_SUBDIR="$(resolve_results_subdir "$WORK_DIR")"
DEST="$WORK_DIR/$RESULTS_SUBDIR/$DEST_NAME"
LATEST="$WORK_DIR/$RESULTS_SUBDIR/latest"
mkdir -p "$DEST"

echo "==> Copy into $RESULTS_SUBDIR/$DEST_NAME"
for src in "${CANDIDATES[@]}"; do
  [[ -n "$src" && -e "$src" ]] || { echo "  skip missing: $src" >&2; continue; }
  base="$(basename "$src")"
  if [[ -d "$src" ]]; then
    rsync -a --exclude='*.cache' "$src/" "$DEST/$base/"
  else
    cp -f "$src" "$DEST/$base"
  fi
done

python3 - <<PY
import json
from pathlib import Path
dest = Path("$DEST")
sources = """${CANDIDATES[*]}""".split()
manifest = {
    "stamp": "$STAMP",
    "models": {
        "yolov5n": bool($HAS_V5N),
        "yolov5s": bool($HAS_V5S),
        "yolov8n": bool($HAS_V8),
    },
    "partial": $MODELS_FOUND < 3,
    "sources": sources,
    "files": sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()),
}
(dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
PY

rm -rf "$LATEST"
cp -R "$DEST" "$LATEST"

cd "$WORK_DIR"
git config user.email "${GIT_AUTHOR_EMAIL:-runpod-worker@local}"
git config user.name "${GIT_AUTHOR_NAME:-RunPod Worker}"

git add "$RESULTS_SUBDIR/"
git status

if git diff --staged --quiet; then
  echo "Nothing new to commit."
  exit 0
fi

if [[ "$MODELS_FOUND" -lt 3 ]]; then
  COMMIT_MSG="Add fabric-yolo-compare partial results ($DEST_NAME: ${MODELS_FOUND}/3 models)"
else
  COMMIT_MSG="Add fabric-yolo-compare results ($DEST_NAME)"
fi

git commit -m "$COMMIT_MSG"
git push origin "$GIT_BRANCH"

echo ""
echo "Pushed to https://github.com/${GH_OWNER}/${GH_REPO}"
echo "  $RESULTS_SUBDIR/$DEST_NAME/"
echo "  $RESULTS_SUBDIR/latest/"
echo ""
echo "On your Mac:"
echo "  cd runpod/fabric-yolo-compare"
echo "  git pull origin $GIT_BRANCH"
echo "  ls $RESULTS_SUBDIR/latest/"
