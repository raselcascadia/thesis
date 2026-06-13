#!/usr/bin/env python3
"""Report YOLO label class balance and suggest training knobs."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

CLASS_NAMES = ["Fly Yarn", "hole", "oil spot", "thread error"]


def analyze_dataset(root: Path) -> dict:
    root = root.resolve()
    report: dict = {"dataset": str(root), "splits": {}, "suggested": {}}

    all_counts: Counter[int] = Counter()
    for split in ("train", "valid", "test"):
        label_dir = root / split / "labels"
        if not label_dir.is_dir():
            continue
        counts: Counter[int] = Counter()
        imgs_with: Counter[int] = Counter()
        n_imgs = 0
        for lf in sorted(label_dir.glob("*.txt")):
            n_imgs += 1
            seen: set[int] = set()
            for line in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                cls = int(line.split()[0])
                counts[cls] += 1
                seen.add(cls)
            for cls in seen:
                imgs_with[cls] += 1

        total = sum(counts.values()) or 1
        rows = []
        for i, name in enumerate(CLASS_NAMES):
            rows.append(
                {
                    "id": i,
                    "name": name,
                    "instances": counts[i],
                    "pct_instances": round(100 * counts[i] / total, 2),
                    "images_with_class": imgs_with[i],
                    "pct_images": round(100 * imgs_with[i] / max(n_imgs, 1), 2),
                }
            )
        report["splits"][split] = {"images": n_imgs, "classes": rows}
        all_counts.update(counts)

    train_counts = Counter(
        {int(r["id"]): int(r["instances"]) for r in report["splits"].get("train", {}).get("classes", [])}
    )
    if train_counts:
        max_c = max(train_counts.values()) or 1
        inv_weights = [round(max_c / max(train_counts.get(i, 1), 1), 3) for i in range(len(CLASS_NAMES))]
        report["suggested"] = {
            "cls_pw_yolov5": 1.0,
            "cls_pw_ultralytics": 0.5,
            "image_weights_yolov5": True,
            "copy_paste": 0.25,
            "mosaic": 0.85,
            "close_mosaic_epochs": 15,
            "fl_gamma": 2.0,
            "inverse_freq_weights": dict(zip(CLASS_NAMES, inv_weights)),
            "notes": [
                "oil spot dominates instance counts — boost rare classes (Fly Yarn, hole)",
                "enable IMAGE_WEIGHTS=1 for YOLOv5 (FAST_TRAIN must not disable it)",
                "Ultralytics: set cls_pw=0.5–1.0; YOLOv8 run had cls_pw=0 (no balancing)",
            ],
        }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(os.environ.get("DFAB_DIR", "data/dfab-v5")),
        help="YOLO dataset root (train/valid/images + labels)",
    )
    parser.add_argument("--json", type=Path, help="Write JSON report")
    args = parser.parse_args()

    if not args.dataset.is_dir():
        raise SystemExit(f"Dataset not found: {args.dataset}")

    report = analyze_dataset(args.dataset)
    print(json.dumps(report, indent=2))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.json}", flush=True)


if __name__ == "__main__":
    main()
