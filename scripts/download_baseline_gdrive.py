#!/usr/bin/env python3
"""Download and extract baseline_dataset from Google Drive (gdown)."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".zip" or zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(dest)
        return
    raise ValueError(f"Unsupported archive (expected .zip): {archive}")


def find_baseline_root(extracted: Path) -> Path:
    """Return folder that contains train_normal/ (or eval_defect/)."""
    if (extracted / "train_normal").is_dir() or (extracted / "eval_defect").is_dir():
        return extracted
    for child in extracted.iterdir():
        if child.is_dir() and (
            (child / "train_normal").is_dir() or (child / "eval_defect").is_dir()
        ):
            return child
    raise FileNotFoundError(
        f"Could not find baseline_dataset layout under {extracted}. "
        "Expected train_normal/ and/or eval_defect/."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file-id",
        default=os.environ.get("BASELINE_GDRIVE_FILE_ID", "1OggqpKzpdB6xQDRY3Uhq4nNQ8MMzWy9l"),
        help="Google Drive file ID (default: project baseline_dataset upload).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("BASELINE_DIR", "/workspace/data/baseline_dataset")),
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(os.environ.get("DATA_ROOT", "/workspace/data")) / "downloads",
    )
    args = parser.parse_args()

    try:
        import gdown
    except ImportError as e:
        raise SystemExit("Install gdown: pip install gdown") from e

    args.download_dir.mkdir(parents=True, exist_ok=True)
    archive = args.download_dir / "baseline_dataset.zip"
    url = f"https://drive.google.com/uc?id={args.file_id}"

    print(f"Downloading {url}")
    print(f"  -> {archive}")
    try:
        gdown.download(url, output=str(archive), quiet=False, fuzzy=True)
    except TypeError:
        gdown.download(url, output=str(archive), quiet=False)

    staging = args.download_dir / "baseline_extract"
    if staging.exists():
        import shutil

        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    print(f"Extracting to {staging}")
    extract_archive(archive, staging)

    root = find_baseline_root(staging)
    args.dest.mkdir(parents=True, exist_ok=True)
    # Copy tree into dest (merge if partial)
    import shutil

    for item in root.iterdir():
        target = args.dest / item.name
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    print(f"baseline_dataset ready at: {args.dest}")
    for name in ("train_normal", "eval_normal", "eval_defect"):
        p = args.dest / name
        if p.is_dir():
            n = sum(1 for _ in p.rglob("*") if _.suffix.lower() in {".jpg", ".jpeg", ".png"})
            print(f"  {name}/: ~{n} image files")


if __name__ == "__main__":
    main()
