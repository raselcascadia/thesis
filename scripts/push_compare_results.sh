#!/usr/bin/env bash
# Push fabric-yolo-compare results (3 models) to GitHub using a PAT.
#
# Run ON the RunPod worker after training (Flash web terminal or SSH pod):
#
#   export GITHUB_TOKEN=github_pat_xxxx   # classic PAT or fine-grained with repo write
#   export REPO_URL=https://github.com/YOUR_USER/fabric-defect.git
#   export GIT_BRANCH=main
#   bash /app/scripts/push_compare_results.sh
#
# Then on your Mac:
#   git pull
#   ls runpod/fabric-yolo-compare/results/latest/
#
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/raselcascadia/thesiscode.git}"
GIT_BRANCH="${GIT_BRANCH:-main}"
APP_DIR="${APP_DIR:-/app}"
WORK_DIR="${WORK_DIR:-/tmp/compare-push}"
RESULTS_SUBDIR="${RESULTS_SUBDIR:-runpod/fabric-yolo-compare/results}"
STAMP="${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"
DEST_NAME="${DEST_NAME:-compare_${STAMP}}"

if [[ -z "${GITHUB_TOKEN:-}" ]]; then
  echo "ERROR: export GITHUB_TOKEN=github_pat_... or ghp_..."
  echo "  GitHub → Settings → Developer settings → Personal access tokens"
  echo "  Needs: repo (read/write) for classic PAT, or Contents read/write for fine-grained"
  exit 1
fi

# Parse github.com/owner/repo from REPO_URL
if [[ "$REPO_URL" =~ github\.com[:/]([^/]+)/([^/.]+) ]]; then
  GH_OWNER="${BASH_REMATCH[1]}"
  GH_REPO="${BASH_REMATCH[2]}"
else
  echo "ERROR: REPO_URL must be https://github.com/owner/repo.git"
  exit 1
fi

AUTH_URL="https://${GITHUB_TOKEN}@github.com/${GH_OWNER}/${GH_REPO}.git"

collect_src() {
  local label="$1"
  local path="$2"
  if [[ -e "$path" ]]; then
    echo "  found $label: $path"
    echo "$path"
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
      [[ -d "$run" ]] && echo "$run"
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

rm -rf "$WORK_DIR"
git clone --depth 1 -b "$GIT_BRANCH" "$AUTH_URL" "$WORK_DIR" 2>/dev/null || {
  git clone --depth 1 "$AUTH_URL" "$WORK_DIR"
  cd "$WORK_DIR" && git checkout -b "$GIT_BRANCH" 2>/dev/null || git checkout "$GIT_BRANCH"
  cd - >/dev/null
}

DEST="$WORK_DIR/$RESULTS_SUBDIR/$DEST_NAME"
LATEST="$WORK_DIR/$RESULTS_SUBDIR/latest"
mkdir -p "$DEST"

echo "==> Copy into $RESULTS_SUBDIR/$DEST_NAME"
for src in "${CANDIDATES[@]}"; do
  base="$(basename "$src")"
  if [[ -d "$src" ]]; then
    rsync -a --exclude='*.cache' "$src/" "$DEST/$base/"
  else
    cp -f "$src" "$DEST/$base"
  fi
done

# Write manifest
python3 - <<PY
import json
from pathlib import Path
dest = Path("$DEST")
sources = """${CANDIDATES[*]}""".split()
manifest = {
    "stamp": "$STAMP",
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

git commit -m "Add fabric-yolo-compare results ($DEST_NAME)"
git push origin "$GIT_BRANCH"

echo ""
echo "Pushed to https://github.com/${GH_OWNER}/${GH_REPO}"
echo "  $RESULTS_SUBDIR/$DEST_NAME/"
echo "  $RESULTS_SUBDIR/latest/   (copy for easy pull)"
echo ""
echo "On your Mac:"
echo "  cd /path/to/${GH_REPO}"
echo "  git pull origin $GIT_BRANCH"
echo "  ls $RESULTS_SUBDIR/latest/"
