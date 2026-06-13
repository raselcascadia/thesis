#!/usr/bin/env python3
"""Merge baseline_dataset/train_normal into dfab-v7 (empty YOLO labels)."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(
        [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )


def existing_stems(image_dirs: List[Path]) -> Set[str]:
    stems: Set[str] = set()
    for d in image_dirs:
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                stems.add(p.stem.lower())
    return stems


def unique_dest_name(stem: str, ext: str, taken: Set[str]) -> str:
    base = f"baseline_normal_{stem}"
    name = f"{base}{ext}"
    if name.lower() not in taken:
        taken.add(name.lower())
        return name
    for i in range(1, 10_000):
        name = f"{base}_{i}{ext}"
        if name.lower() not in taken:
            taken.add(name.lower())
            return name
    raise RuntimeError(f"Could not allocate unique name for stem {stem}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ.get("BASELINE_DIR", "/workspace/data/baseline_dataset"))
        / "train_normal",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ.get("DFAB_DIR", "/workspace/data/dfab-v7")),
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=float(os.environ.get("MERGE_VAL_FRACTION", "0.10")),
        help="Fraction of new baseline normals added to valid (0 = paper-like 202 val only)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    root = args.dataset_root.resolve()
    train_img = root / "train" / "images"
    train_lbl = root / "train" / "labels"
    valid_img = root / "valid" / "images"
    valid_lbl = root / "valid" / "labels"

    sources = collect_images(source)
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
    train_img = root / "train" / "images"
    train_lbl = root / "train" / "labels"
    valid_img = root / "valid" / "images"
    valid_lbl = root / "valid" / "labels"

    if not any(train_img.iterdir()) and not any(valid_img.iterdir()):
        raise FileNotFoundError(
            f"dfab-v7 has no images under {train_img} or {valid_img}. "
            "Re-download from Roboflow or use DFAB_GDRIVE_FILE_ID."
        )

    known_stems = existing_stems([train_img, valid_img])
    taken_names = {p.name.lower() for p in train_img.iterdir() if p.is_file()}
    taken_names |= {p.name.lower() for p in valid_img.iterdir() if p.is_file()}

    eligible: List[Path] = []
    skipped = 0
    for src in sources:
        if src.stem.lower() in known_stems:
            skipped += 1
            continue
        eligible.append(src)

    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    n_val = int(round(len(eligible) * args.val_fraction))
    val_set = set(eligible[:n_val])
    train_set = [p for p in eligible if p not in val_set]

    added_train = added_valid = 0

    def process_batch(batch: List[Path], img_dir: Path, lbl_dir: Path) -> int:
        nonlocal taken_names
        n = 0
        for src in batch:
            dest_name = unique_dest_name(src.stem, src.suffix.lower(), taken_names)
            dest_img = img_dir / dest_name
            dest_lbl = lbl_dir / f"{Path(dest_name).stem}.txt"
            if not args.dry_run:
                dest_img.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest_img)
                lbl_dir.mkdir(parents=True, exist_ok=True)
                dest_lbl.write_text("", encoding="utf-8")
            n += 1
        return n

    added_train = process_batch(train_set, train_img, train_lbl)
    added_valid = process_batch(list(val_set), valid_img, valid_lbl)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": args.dry_run,
        "source": str(source),
        "dataset_root": str(root),
        "scanned": len(sources),
        "skipped_duplicates": skipped,
        "added_train": added_train,
        "added_valid": added_valid,
    }
    print(json.dumps(summary, indent=2))
    if not args.dry_run:
        (root / "baseline_train_normal_merge_runpod.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
