#!/usr/bin/env bash
# Single source of truth: TRAIN_FLASH_BUILD in train_flash.py
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
grep -E '^TRAIN_FLASH_BUILD = ' "$REPO_DIR/train_flash.py" \
  | sed -E 's/^TRAIN_FLASH_BUILD = "([^"]+)".*/\1/'
