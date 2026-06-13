# Trained weights

YOLOv5n fabric defect model (320×320, dFab-7 + baseline normals).

| File | Description |
|------|-------------|
| `best.pt` | PyTorch checkpoint for inference / resume |
| `best.onnx` | ONNX export for deployment |

Copy from a finished RunPod worker:

```bash
# On the worker (adjust RUN_NAME if you changed it in .env)
RUN_NAME=fabric_yolov5n_320_runpod
tar czf /tmp/fabric-yolo-artifacts.tgz \
  /app/yolov5/runs/train/$RUN_NAME/weights/best.pt \
  /tmp/fabric-data/exports/best.onnx 2>/dev/null || \
tar czf /tmp/fabric-yolo-artifacts.tgz \
  /app/yolov5/runs/train/$RUN_NAME/weights/best.pt
```

Download `/tmp/fabric-yolo-artifacts.tgz` from the RunPod console, then on your Mac:

```bash
cd runpod/fabric-yolo-train
tar xzf ~/Downloads/fabric-yolo-artifacts.tgz -C /tmp
cp /tmp/app/yolov5/runs/train/*/weights/best.pt models/best.pt
cp /tmp/fabric-data/exports/best.onnx models/best.onnx 2>/dev/null || true
git add models/best.pt models/best.onnx
git commit -m "Add trained fabric YOLOv5n weights"
git push
```

Or use `bash scripts/pull_runpod_artifacts.sh` on your Mac, or **`bash scripts/push_from_runpod_worker.sh`** directly on the RunPod worker (see below).

### Push from RunPod worker (git on pod)

Do **not** run `git init` inside `/app/yolov5/runs` — clone the existing repo instead:

```bash
# Remove mistaken nested repo if you already ran git init there
rm -rf /app/yolov5/runs/.git

export GITHUB_TOKEN=ghp_your_token_here   # repo write access
export RUN_NAME=fabric_yolov5n_320_runpod

git clone https://github.com/raselcascadia/thesiscode.git /tmp/thesiscode
cd /tmp/thesiscode
bash scripts/push_from_runpod_worker.sh
```

This copies the **whole** `runs/train/<RUN_NAME>/` folder to `artifacts/train/<RUN_NAME>/` and `models/best.pt` + `best.onnx`.
