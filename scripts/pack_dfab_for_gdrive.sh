#!/usr/bin/env bash
# Run ON YOUR MAC to zip dfab-v7 for Google Drive upload (Method B on RunPod).
# Usage:
#   bash scripts/pack_dfab_for_gdrive.sh /path/to/two_stage/roboflow_downloads/dfab-v7
set -euo pipefail

SRC="${1:-}"
if [[ -z "$SRC" || ! -d "$SRC/train/images" ]]; then
  echo "Usage: $0 /path/to/dfab-v7"
  exit 1
fi

OUT="${2:-dfab-v7-for-runpod.zip}"
cd "$(dirname "$SRC")"
zip -r "$OUT" "$(basename "$SRC")" -x "*.cache" -x "*/__pycache__/*"
echo "Created $OUT — upload to Google Drive and set DFAB_GDRIVE_FILE_ID in .env"
