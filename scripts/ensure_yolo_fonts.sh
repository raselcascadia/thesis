#!/usr/bin/env bash
# Pre-fetch YOLOv5 plot fonts (RunPod workers may block ultralytics.com mid-train).
set -euo pipefail

CONFIG_DIR="${YOLO_CONFIG_DIR:-${HOME}/.config/Ultralytics}"
mkdir -p "$CONFIG_DIR"

for font in Arial.ttf Arial.Unicode.ttf; do
  dest="$CONFIG_DIR/$font"
  if [[ -f "$dest" ]]; then
    echo "  OK: $dest"
    continue
  fi
  url="https://ultralytics.com/assets/$font"
  echo "==> fetch $url"
  if curl -fsSL --connect-timeout 20 --max-time 120 "$url" -o "$dest"; then
    echo "  saved $dest"
  elif python3 - <<PY
import torch
torch.hub.download_url_to_file("$url", "$dest")
PY
  then
    echo "  saved $dest (torch hub)"
  else
    echo "  WARNING: could not download $font (training still runs; plots may use default font)"
    rm -f "$dest"
  fi
done
