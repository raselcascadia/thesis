# Fabric YOLO model comparison (Roboflow-only)

Separate package from `fabric-yolo-train/`. **Does not merge** `baseline_dataset/train_normal`.

Trains three detectors on the same Roboflow project (`dfinaldataset`):

| Model | Backend | Roboflow format |
|-------|---------|-----------------|
| YOLOv5n | vendored `yolov5/` | `yolov5` |
| YOLOv5s | vendored `yolov5/` | `yolov5` |
| YOLOv8n | Ultralytics pip | `yolov8` |

Dataset is downloaded twice (v5 + v8 export formats) because Roboflow labels differ slightly between export types.

---

## Quick start (RunPod pod)

```bash
cd fabric-yolo-compare
cp env.example .env   # ROBOFLOW_API_KEY, project, version
bash scripts/run_all_compare.sh
```

Outputs:

- `models/yolov5n_best.pt`, `yolov5s_best.pt`, `yolov8n_best.pt`
- `runs/compare/all_models_summary.json`

---

## Flash (from Mac)

```bash
cd runpod/fabric-yolo-compare
cp env.example .env
bash scripts/pack_yolov5.sh
bash scripts/flash_deploy.sh          # endpoint: fabric-yolo-compare
bash scripts/run_flash_train_compare.sh
```

---

## Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `ROBOFLOW_PROJECT` | `dfinaldataset` | Roboflow project (merged dataset on Roboflow) |
| `ROBOFLOW_VERSION` | `1` | Dataset version |
| `ROBOFLOW_FORMAT` | `yolov5` | Export for YOLOv5 training |
| `ROBOFLOW_FORMAT_V8` | `yolov8` | Export for YOLOv8 training |
| `DFAB_DIR` | `/workspace/data/dfab-v5` | YOLOv5 training data path |
| `DFAB_V8_DIR` | `/workspace/data/dfab-v8` | YOLOv8 training data path |
| `IMG_SIZE` | `320` | Input size (all models) |
| `EPOCHS` | `120` | Training epochs |

---

## vs `fabric-yolo-train/`

| | `fabric-yolo-train` | `fabric-yolo-compare` (this folder) |
|--|---------------------|-------------------------------------|
| Baseline merge | yes (optional) | **no** |
| Models | single YOLOv5n | YOLOv5n + YOLOv5s + YOLOv8n |
| Data source | dfab + train_normal | **Roboflow only** |
| Flash endpoint | `fabric-yolo-train` | `fabric-yolo-compare` |

Keep using `fabric-yolo-train/` for the paper cascade (RunPod YOLO + KD). Use this folder for clean architecture comparison on the Roboflow merged dataset.

---

## Download results (after training)

Training writes to the **worker filesystem** (`/app/...`). Flash workers shut down when idle — push or download **before** the worker scales away, or use a Network Volume.

### Option A — GitHub PAT push (recommended)

**On RunPod** (Flash worker web terminal, or SSH into a pod):

```bash
export GITHUB_TOKEN=github_pat_xxxxxxxx   # or ghp_xxxx
export REPO_URL=https://github.com/YOUR_USER/fabric-defect.git
export GIT_BRANCH=main
bash /app/scripts/push_compare_results.sh
```

**On your Mac:**

```bash
cd /Users/raselhossen/Documents/projects/fabric-defect
bash runpod/fabric-yolo-compare/scripts/pull_compare_results.sh
```

Files land in:

```
runpod/fabric-yolo-compare/results/latest/
  yolov5n_best.pt
  yolov5s_best.pt
  yolov8n_best.pt
  all_models_summary.json
  fabric_yolov5n_320_compare/   # full run (plots, results.csv, weights/)
  ...
```

**PAT permissions:** classic token with `repo` scope, or fine-grained with **Contents: Read and write** on the target repo.

### Option B — Tarball + SCP (if you have pod SSH)

On worker:

```bash
tar czf /tmp/compare-results.tgz \
  /app/models/*_best.pt \
  /app/runs/compare/all_models_summary.json \
  /app/yolov5/runs/train/fabric_yolov5n_* \
  /app/yolov5/runs/train/fabric_yolov5s_* \
  /app/runs/yolov8/fabric_yolov8n_*
```

Download `/tmp/compare-results.tgz` from RunPod file browser, or:

```bash
scp root@POD_IP:/tmp/compare-results.tgz ~/Downloads/
mkdir -p runpod/fabric-yolo-compare/results/manual
tar xzf ~/Downloads/compare-results.tgz -C runpod/fabric-yolo-compare/results/manual
```

### Option C — RunPod Network Volume

If `train_flash` used `/runpod-volume/fabric-yolo-data/`, check:

```
/runpod-volume/fabric-yolo-data/exports/compare_summary.json
```

Attach the volume to a new pod and copy files out.
