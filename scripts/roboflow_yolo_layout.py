"""Find and normalize Roboflow YOLO export folders (v5 / v8 / ultralytics)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ROBOFLOW_FORMATS = ("yolov5", "yolov8", "yolov11")


def download_roboflow_yolo(
    *,
    api_key: str,
    workspace: str,
    project: str,
    version: int,
    staging: Path,
    model_format: str = "yolov5",
) -> Path:
    fmt = model_format.strip().lower()
    if fmt not in ROBOFLOW_FORMATS:
        raise ValueError(f"model_format must be one of {ROBOFLOW_FORMATS}, got {model_format!r}")

    from roboflow import Roboflow

    staging = staging.resolve()
    if staging.exists():
        shutil.rmtree(staging)

    print(
        f"Roboflow download {workspace}/{project} v{version} format={fmt} -> {staging}",
        flush=True,
    )
    rf = Roboflow(api_key=api_key)
    dataset = (
        rf.workspace(workspace)
        .project(project)
        .version(version)
        .download(model_format=fmt, location=str(staging), overwrite=True)
    )
    location = Path(dataset.location).resolve()
    if not location.is_dir() or not any(location.iterdir()):
        raise FileNotFoundError(f"Roboflow download empty: {location}")
    return location


def download_roboflow_yolov5(**kwargs) -> Path:
    return download_roboflow_yolo(**kwargs, model_format="yolov5")


def resolve_yolo_dataset_root(base: Path, *, extra_roots: Iterable[Path] = ()) -> Path:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            candidates.append(resolved)

    add(base)
    for extra in extra_roots:
        add(extra)

    for candidate in list(candidates):
        if candidate.is_dir():
            for child in candidate.iterdir():
                if child.is_dir():
                    add(child)

    for root in candidates:
        if (root / "train" / "images").is_dir():
            return root

    for root in candidates:
        for yaml_path in sorted(root.rglob("data.yaml")):
            dataset_root = yaml_path.parent
            if (dataset_root / "train" / "images").is_dir():
                return dataset_root

    for root in candidates:
        if (root / "images" / "train").is_dir():
            _promote_images_train_layout(root)
            return root

    listings = {
        str(root): [p.name for p in root.iterdir()] if root.is_dir() else ["<missing>"]
        for root in candidates[:8]
    }
    raise FileNotFoundError(f"Could not find YOLO train/images. Searched: {listings}")


def _promote_images_train_layout(root: Path) -> None:
    for split in ("train", "valid", "val"):
        src = root / "images" / split
        if not src.is_dir():
            continue
        dst_img = root / ("valid" if split == "val" else split) / "images"
        dst_lbl = root / ("valid" if split == "val" else split) / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            target = dst_img / item.name
            if not target.exists():
                shutil.move(str(item), str(target))
        lbl_src = root / "labels" / split
        if lbl_src.is_dir():
            for item in lbl_src.iterdir():
                target = dst_lbl / item.name
                if not target.exists():
                    shutil.move(str(item), str(target))


def normalize_yolo_splits(root: Path) -> None:
    root = root.resolve()
    val_dir = root / "val"
    valid_dir = root / "valid"
    if val_dir.is_dir() and not valid_dir.exists():
        val_dir.rename(valid_dir)

    for split in ("train", "valid"):
        split_dir = root / split
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        if img_dir.is_dir():
            lbl_dir.mkdir(parents=True, exist_ok=True)
            continue
        if not split_dir.is_dir():
            continue
        loose_imgs = [
            p for p in split_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if loose_imgs:
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for img in loose_imgs:
                shutil.move(str(img), str(img_dir / img.name))
                lbl = split_dir / f"{img.stem}.txt"
                if lbl.is_file():
                    shutil.move(str(lbl), str(lbl_dir / lbl.name))

    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)


def count_split_images(root: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for split in ("train", "valid"):
        img_dir = root / split / "images"
        out[split] = len([p for p in img_dir.iterdir() if p.is_file()]) if img_dir.is_dir() else 0
    return out
