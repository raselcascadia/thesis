# Compare run exports

Pushed from the RunPod Flash worker via `scripts/push_compare_results.sh`.

After `git pull`:

```bash
ls results/latest/
# yolov5n_best.pt  yolov5s_best.pt  [yolov8n_best.pt]
# fabric_yolov5n_320_compare/  fabric_yolov5s_320_compare/  ...
```

Copy weights into `models/`:

```bash
bash scripts/pull_compare_results.sh
```

Partial runs (YOLOv8 failed) still push YOLOv5n + YOLOv5s — see `manifest.json` → `"partial": true`.
