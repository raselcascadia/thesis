#!/usr/bin/env python3
"""Download Roboflow dataset into DFAB_DIR (YOLOv5 or YOLOv8 export format)."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("DFAB_DIR", "/workspace/data/dfab-v5")),
    )
    parser.add_argument(
        "--format",
        choices=("yolov5", "yolov8", "yolov11"),
        default=os.environ.get("ROBOFLOW_FORMAT", "yolov5"),
    )
    parser.add_argument(
        "--workspace",
        default=os.environ.get("ROBOFLOW_WORKSPACE", "personal-lczvh"),
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("ROBOFLOW_PROJECT", "dfinaldataset"),
    )
    parser.add_argument(
        "--version",
        type=int,
        default=int(os.environ.get("ROBOFLOW_VERSION", "1")),
    )
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY")

    import importlib.util

    layout_path = Path(__file__).resolve().parent / "roboflow_yolo_layout.py"
    spec = importlib.util.spec_from_file_location("roboflow_yolo_layout", layout_path)
    layout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layout)

    staging = args.dest.parent / f"roboflow-staging-{args.format}"
    location = layout.download_roboflow_yolo(
        api_key=api_key,
        workspace=args.workspace,
        project=args.project,
        version=args.version,
        staging=staging,
        model_format=args.format,
    )
    root = layout.resolve_yolo_dataset_root(location, extra_roots=[staging.parent, Path.cwd()])
    layout.normalize_yolo_splits(root)

    if args.dest.exists():
        shutil.rmtree(args.dest)
    shutil.copytree(root, args.dest)
    layout.normalize_yolo_splits(args.dest)

    counts = layout.count_split_images(args.dest)
    if counts.get("train", 0) == 0:
        raise FileNotFoundError(f"No train images under {args.dest}")
    print(
        f"Dataset ready: {args.dest}  format={args.format}  "
        f"train={counts['train']} valid={counts.get('valid', 0)}"
    )


if __name__ == "__main__":
    main()
