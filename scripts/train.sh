#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/fabric-yolo-compare}"
DFAB_DIR="${DFAB_DIR:-/workspace/data/dfab-v5}"
DATA_YAML="${DATA_YAML:-$REPO_DIR/data/data.yaml}"

cd "$REPO_DIR"

if [[ -f "$REPO_DIR/.env" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "$REPO_DIR/.env"
  set +a
fi

# Prevent yolov5/train.py from pip-upgrading torch to an incompatible CUDA build.
export YOLOv5_AUTOINSTALL="${YOLOv5_AUTOINSTALL:-false}"

IMG_SIZE="${IMG_SIZE:-320}"
BATCH_SIZE="${BATCH_SIZE:--1}"
EPOCHS="${EPOCHS:-120}"
PATIENCE="${PATIENCE:-50}"
RUN_NAME="${RUN_NAME:-fabric_yolov5n_320_runpod}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-4}"
CACHE="${CACHE:-ram}"
FAST_TRAIN="${FAST_TRAIN:-0}"
YOLO_MODEL="${YOLO_MODEL:-yolov5n}"
MERGE_VAL_FRACTION="${MERGE_VAL_FRACTION:-0.10}"
COS_LR="${COS_LR:-0}"
BALANCE_CLASSES="${BALANCE_CLASSES:-1}"
IMAGE_WEIGHTS="${IMAGE_WEIGHTS:-0}"
CLOSE_MOSAIC="${CLOSE_MOSAIC:-15}"
FINETUNE="${FINETUNE:-0}"

resolve_weights() {
  local candidate
  if [[ -n "${WEIGHTS:-}" ]]; then
    if [[ -f "$WEIGHTS" ]]; then
      echo "$WEIGHTS"
      return
    fi
    if [[ -f "$REPO_DIR/$WEIGHTS" ]]; then
      echo "$REPO_DIR/$WEIGHTS"
      return
    fi
  fi
  for candidate in \
    "$REPO_DIR/models/best.pt" \
    "${FABRIC_WEIGHTS:-/workspace/data/weights/best.pt}"; do
    if [[ -f "$candidate" ]]; then
      echo "$candidate"
      return
    fi
  done
  echo "$REPO_DIR/yolov5/${YOLO_MODEL%.pt}.pt"
}

resolve_hyp() {
  if [[ -n "${HYP_FILE:-}" ]]; then
    if [[ -f "$REPO_DIR/$HYP_FILE" ]]; then
      echo "$REPO_DIR/$HYP_FILE"
      return
    fi
    if [[ -f "$HYP_FILE" ]]; then
      echo "$(cd "$(dirname "$HYP_FILE")" && pwd)/$(basename "$HYP_FILE")"
      return
    fi
    echo "WARN: HYP_FILE not found ($HYP_FILE); using default hyp" >&2
  fi
  local weights
  weights="$(resolve_weights)"
  if [[ "$FINETUNE" == "1" || "$weights" == *"/best.pt" || "$weights" == *"/last.pt" ]]; then
    echo "$REPO_DIR/data/hyps/hyp.fabric-finetune.yaml"
  elif [[ "$BALANCE_CLASSES" == "1" ]]; then
    echo "$REPO_DIR/data/hyps/hyp.fabric-balanced.yaml"
  else
    echo "$REPO_DIR/data/hyps/hyp.fabric-scratch.yaml"
  fi
}

WEIGHTS="$(resolve_weights)"
HYP_PATH="$(resolve_hyp)"

export DFAB_DIR MERGE_VAL_FRACTION
mkdir -p "$(dirname "$DATA_YAML")"
cat > "$DATA_YAML" <<EOF
path: $DFAB_DIR
train: train/images
val: valid/images
nc: 4
names:
  - Fly Yarn
  - hole
  - oil spot
  - thread error
EOF

if [[ "$FAST_TRAIN" == "1" ]]; then
  BATCH_SIZE="${BATCH_SIZE:--1}"
  WORKERS="${WORKERS:-4}"
fi
if [[ "$BALANCE_CLASSES" == "1" ]]; then
  IMAGE_WEIGHTS=1
fi

echo "weights=$WEIGHTS"
echo "hyp=$HYP_PATH"
echo "BALANCE_CLASSES=$BALANCE_CLASSES IMAGE_WEIGHTS=$IMAGE_WEIGHTS CLOSE_MOSAIC=$CLOSE_MOSAIC"
echo "batch=$BATCH_SIZE workers=$WORKERS cache=$CACHE image_weights=$IMAGE_WEIGHTS"

cd "$REPO_DIR/yolov5"

PYTHON="${PYTHON:-python3}"

"$PYTHON" - <<'PY'
import torch
print(f"pre-train torch={torch.__version__} cuda={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA not available before yolov5 train — aborting")
PY

TRAIN_ARGS=(
  --img "$IMG_SIZE"
  --batch "$BATCH_SIZE"
  --epochs "$EPOCHS"
  --data "$DATA_YAML"
  --weights "$WEIGHTS"
  --hyp "$HYP_PATH"
  --device "$DEVICE"
  --project "$REPO_DIR/yolov5/runs/train"
  --name "$RUN_NAME"
  --patience "$PATIENCE"
  --workers "$WORKERS"
)
if [[ -n "$CACHE" && "$CACHE" != "none" && "$CACHE" != "0" ]]; then
  TRAIN_ARGS+=(--cache "$CACHE")
fi
if [[ "$COS_LR" == "1" ]]; then
  TRAIN_ARGS+=(--cos-lr)
fi
if [[ "$IMAGE_WEIGHTS" == "1" ]]; then
  TRAIN_ARGS+=(--image-weights)
fi
if [[ -n "${CLOSE_MOSAIC:-}" && "$CLOSE_MOSAIC" -gt 0 ]]; then
  TRAIN_ARGS+=(--close-mosaic "$CLOSE_MOSAIC")
fi

"$PYTHON" train.py "${TRAIN_ARGS[@]}"

echo ""
echo "Training finished. Best weights:"
echo "  $REPO_DIR/yolov5/runs/train/$RUN_NAME/weights/best.pt"
