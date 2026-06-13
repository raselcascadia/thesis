#!/usr/bin/env python3
"""Train YOLO11 (Ultralytics) on dFab-7 + merged baseline normals.

Same dataset layout as scripts/train.sh (YOLOv5):
  DFAB_DIR/train/images, valid/images, labels/

Environment (see env.example):
  DFAB_DIR, REPO_DIR, IMG_SIZE, BATCH_SIZE, EPOCHS, PATIENCE, RUN_NAME,
  DEVICE, WORKERS, CACHE, YOLO_MODEL (yolo11n, yolo11s, ...), WEIGHTS, FINETUNE

Note: YOLOv5 checkpoints (models/best.pt) are NOT compatible with YOLO11.
      Use WEIGHTS=yolo11n.pt (default) or a previous YOLO11 best.pt.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path


def _env_bool(key: str, default: bool = False) -> bool:
    value = os.environ.get(key, "").strip().lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


def _repo_dir() -> Path:
    return Path(os.environ.get("REPO_DIR", Path(__file__).resolve().parent.parent))


def write_data_yaml(dfab_dir: Path, out_path: Path) -> Path:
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
    return out_path


def resolve_weights(repo: Path, yolo_model: str, finetune: bool) -> str:
    """Return weight path or model name for Ultralytics YOLO()."""
    explicit = os.environ.get("WEIGHTS", "").strip()
    if explicit:
        for candidate in (Path(explicit), repo / explicit):
            if candidate.is_file():
                name = candidate.name.lower()
                if name.startswith("yolov5") or "yolov5" in str(candidate):
                    print(
                        f"WARNING: {candidate} looks like YOLOv5 — YOLO11 cannot finetune it. "
                        f"Using {yolo_model} pretrained instead.",
                        file=sys.stderr,
                    )
                    break
                return str(candidate.resolve())

    if finetune:
        for candidate in (repo / "models" / "yolo11_best.pt", repo / "models" / "best_yolo11.pt"):
            if candidate.is_file():
                return str(candidate.resolve())

    model = yolo_model if yolo_model.endswith(".pt") else f"{yolo_model}.pt"
    local = repo / "models" / model
    if local.is_file():
        return str(local.resolve())
    return model  # Ultralytics auto-downloads yolo11n.pt etc.


def train_and_export(
    *,
    dfab_dir: Path,
    repo_dir: Path,
    data_yaml: Path | None = None,
    img_size: int | None = None,
    batch_size: int | None = None,
    epochs: int | None = None,
    patience: int | None = None,
    run_name: str | None = None,
    device: str | None = None,
    workers: int | None = None,
    cache: str | None = None,
    yolo_model: str | None = None,
    cos_lr: bool | None = None,
    exports_dir: Path | None = None,
    skip_onnx: bool = False,
) -> dict:
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import ultralytics (often numpy/matplotlib mismatch): {exc}"
        ) from exc

    img_size = int(img_size or os.environ.get("IMG_SIZE", "320"))
    raw_batch = batch_size if batch_size is not None else os.environ.get("BATCH_SIZE", "32")
    batch = int(raw_batch) if str(raw_batch) not in ("", "-1") else -1
    epochs = int(epochs or os.environ.get("EPOCHS", "120"))
    patience = int(patience or os.environ.get("PATIENCE", "50"))
    run_name = str(run_name or os.environ.get("RUN_NAME", "fabric_yolo11n_320_runpod"))
    device = str(device or os.environ.get("DEVICE", "0"))
    workers = int(workers or os.environ.get("WORKERS", "8"))
    yolo_model = str(yolo_model or os.environ.get("YOLO_MODEL", "yolo11n")).strip()
    cos_lr = _env_bool("COS_LR") if cos_lr is None else cos_lr
    finetune = _env_bool("FINETUNE")

    cache_raw = (cache or os.environ.get("CACHE", "ram")).strip().lower()
    if cache_raw in ("", "none", "0", "false", "off"):
        cache_arg: bool | str = False
    elif cache_raw in ("ram", "disk"):
        cache_arg = cache_raw
    else:
        cache_arg = True

    yaml_path = data_yaml or (repo_dir / "data" / "data.yaml")
    write_data_yaml(dfab_dir, yaml_path)

    weights = resolve_weights(repo_dir, yolo_model, finetune)
    project = repo_dir / "runs" / "yolo11"
    project.mkdir(parents=True, exist_ok=True)

    print(f"YOLO11 train: weights={weights} data={yaml_path} imgsz={img_size} batch={batch}")
    print(f"  epochs={epochs} patience={patience} run={run_name} device={device}")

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
        cache=cache_arg,
        cos_lr=cos_lr,
        exist_ok=True,
        verbose=True,
    )

    train_out = project / run_name
    best_pt = train_out / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Training finished but missing: {best_pt}")

    best_onnx: Path | None = None
    if not skip_onnx:
        print(f"==> export ONNX from {best_pt}")
        export_model = YOLO(str(best_pt))
        export_model.export(format="onnx", imgsz=img_size, simplify=True)
        best_onnx = best_pt.with_suffix(".onnx")
        if not best_onnx.is_file():
            alt = Path.cwd() / f"{best_pt.stem}.onnx"
            if alt.is_file():
                shutil.copy2(alt, best_onnx)
    else:
        print("skip_onnx=True — keeping best.pt only", flush=True)

    models_dir = repo_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, models_dir / "yolo11_best.pt")
    if best_onnx is not None and best_onnx.is_file():
        shutil.copy2(best_onnx, models_dir / "yolo11_best.onnx")

    if exports_dir is not None:
        exports_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, exports_dir / "best.pt")
        if best_onnx is not None and best_onnx.is_file():
            shutil.copy2(best_onnx, exports_dir / "best.onnx")

    summary = {
        "backend": "ultralytics_yolo11",
        "run_name": run_name,
        "best_pt": str(best_pt),
        "best_onnx": str(best_onnx) if best_onnx is not None and best_onnx.is_file() else None,
        "models_yolo11_best_pt": str(models_dir / "yolo11_best.pt"),
        "img_size": img_size,
        "batch_size": batch,
        "epochs": epochs,
        "weights_start": weights,
        "data_yaml": str(yaml_path),
    }
    if exports_dir is not None:
        (exports_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
    return summary


def main() -> None:
    repo = _repo_dir()
    dfab = Path(os.environ.get("DFAB_DIR", repo.parent / "data" / "dfab-v7"))
    if not dfab.is_dir():
        raise FileNotFoundError(
            f"DFAB_DIR not found: {dfab}. Run bash scripts/setup.sh first."
        )

    exports = os.environ.get("DATA_ROOT", "")
    exports_dir = Path(exports) / "exports" if exports else None

    summary = train_and_export(
        dfab_dir=dfab,
        repo_dir=repo,
        exports_dir=exports_dir,
        skip_onnx=_env_bool("SKIP_ONNX", default=True),
    )
    print(json.dumps(summary, indent=2))
    print("\nDone.")
    print(f"  best.pt  -> {summary['best_pt']}")
    if summary.get("best_onnx"):
        print(f"  best.onnx -> {summary['best_onnx']}")


if __name__ == "__main__":
    main()
