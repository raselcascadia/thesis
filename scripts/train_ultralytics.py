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


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key, "").strip()
    return float(raw) if raw else default


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key, "").strip()
    return int(raw) if raw else default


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

    img_size = _env_int("IMG_SIZE", 320)
    raw_batch = os.environ.get("BATCH_SIZE", "32")
    batch = int(raw_batch) if raw_batch not in ("", "-1") else -1
    epochs = _env_int("EPOCHS", 120)
    patience = _env_int("PATIENCE", 50)
    run_name = os.environ.get("RUN_NAME", "fabric_yolov8n_320_compare")
    device = os.environ.get("DEVICE", "0")
    workers = _env_int("WORKERS", 8)
    yolo_model = os.environ.get("YOLO_MODEL", "yolov8n").strip()
    weights = os.environ.get("WEIGHTS", f"{yolo_model}.pt")
    cos_lr = _env_bool("COS_LR", True)
    balance = _env_bool("BALANCE_CLASSES", True)

    # Class imbalance: Ultralytics cls_pw (0=off, 1=full inverse-frequency weighting).
    cls_pw = _env_float("CLS_PW", 0.5 if balance else 0.0)
    mosaic = _env_float("MOSAIC", 0.85 if balance else 1.0)
    mixup = _env_float("MIXUP", 0.05 if balance else 0.0)
    copy_paste = _env_float("COPY_PASTE", 0.25 if balance else 0.0)
    close_mosaic = _env_int("CLOSE_MOSAIC", 15 if balance else 10)
    hsv_h = _env_float("HSV_H", 0.015)
    hsv_s = _env_float("HSV_S", 0.6)
    hsv_v = _env_float("HSV_V", 0.5)
    degrees = _env_float("DEGREES", 5.0)
    translate = _env_float("TRANSLATE", 0.15)
    scale = _env_float("SCALE", 0.7)
    fl_gamma = _env_float("FL_GAMMA", 0.0)

    yaml_path = repo / "data" / "data.yaml"
    write_data_yaml(dfab, yaml_path)

    project = repo / "runs" / "yolov8"
    project.mkdir(parents=True, exist_ok=True)

    train_kwargs = dict(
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
        cls_pw=cls_pw,
        mosaic=mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        close_mosaic=close_mosaic,
        hsv_h=hsv_h,
        hsv_s=hsv_s,
        hsv_v=hsv_v,
        degrees=degrees,
        translate=translate,
        scale=scale,
    )
    if fl_gamma > 0:
        train_kwargs["fl_gamma"] = fl_gamma

    print(
        f"Ultralytics: {yolo_model} data={dfab} imgsz={img_size} run={run_name} "
        f"cls_pw={cls_pw} mosaic={mosaic} copy_paste={copy_paste} close_mosaic={close_mosaic}",
        flush=True,
    )
    model = YOLO(weights)
    model.train(**train_kwargs)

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
        "cls_pw": cls_pw,
        "copy_paste": copy_paste,
        "mosaic": mosaic,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
