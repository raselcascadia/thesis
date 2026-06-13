#!/usr/bin/env python3
"""Ultralytics YOLOv8 training on Roboflow YOLO dataset."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path


def _env_bool(key: str, default: bool = False) -> bool:
    v = os.environ.get(key, "").strip().lower()
    return v in ("1", "true", "yes", "on") if v else default


def write_data_yaml(dfab_dir: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        f"""path: {dfab_dir}
train: train/images
val: valid/images
nc: 4
names:
  - Fly Yarn
  - hole
  - oil spot
  - thread error
""",
        encoding="utf-8",
    )


def main() -> None:
    repo = Path(os.environ.get("REPO_DIR", Path(__file__).resolve().parent.parent))
    dfab = Path(os.environ.get("DFAB_DIR", "/workspace/data/dfab-v8"))
    if not dfab.is_dir():
        raise FileNotFoundError(f"DFAB_DIR missing: {dfab}")

    from ultralytics import YOLO

    img_size = int(os.environ.get("IMG_SIZE", "320"))
    raw_batch = os.environ.get("BATCH_SIZE", "32")
    batch = int(raw_batch) if raw_batch not in ("", "-1") else -1
    epochs = int(os.environ.get("EPOCHS", "120"))
    patience = int(os.environ.get("PATIENCE", "50"))
    run_name = os.environ.get("RUN_NAME", "fabric_yolov8n_320_compare")
    device = os.environ.get("DEVICE", "0")
    workers = int(os.environ.get("WORKERS", "8"))
    yolo_model = os.environ.get("YOLO_MODEL", "yolov8n").strip()
    weights = os.environ.get("WEIGHTS", f"{yolo_model}.pt")
    cos_lr = _env_bool("COS_LR", True)

    yaml_path = repo / "data" / "data.yaml"
    write_data_yaml(dfab, yaml_path)

    project = repo / "runs" / "yolov8"
    project.mkdir(parents=True, exist_ok=True)

    print(f"Ultralytics: {yolo_model} data={dfab} imgsz={img_size} run={run_name}")
    model = YOLO(weights)
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        patience=patience,
        device=device,
        project=str(project),
        name=run_name,
        workers=workers,
        cache=os.environ.get("CACHE", "ram"),
        cos_lr=cos_lr,
        exist_ok=True,
        verbose=True,
    )

    best_pt = project / run_name / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(best_pt)

    alias = repo / "models" / f"{yolo_model}_best.pt"
    alias.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, alias)

    exports = os.environ.get("DATA_ROOT", "")
    if exports:
        exp = Path(exports) / "exports"
        exp.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, exp / f"{run_name}_best.pt")

    summary = {
        "backend": "ultralytics",
        "yolo_model": yolo_model,
        "run_name": run_name,
        "best_pt": str(best_pt),
        "dfab_dir": str(dfab),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
