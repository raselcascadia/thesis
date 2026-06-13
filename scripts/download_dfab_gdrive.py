#!/usr/bin/env python3
"""Download pre-built dfab-v7/ folder from Google Drive (zip)."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path


def find_dfab_root(extracted: Path) -> Path:
    if (extracted / "train" / "images").is_dir():
        return extracted
    for child in extracted.iterdir():
        if child.is_dir() and (child / "train" / "images").is_dir():
            return child
    raise FileNotFoundError(f"Could not find YOLO train/images under {extracted}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file-id",
        default=os.environ.get("DFAB_GDRIVE_FILE_ID", "").strip(),
        required=False,
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("DFAB_DIR", "/workspace/data/dfab-v7")),
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(os.environ.get("DATA_ROOT", "/workspace/data")) / "downloads",
    )
    args = parser.parse_args()

    if not args.file_id:
        raise SystemExit(
            "Set DFAB_GDRIVE_FILE_ID to your dfab-v7 zip on Google Drive, "
            "or use download_dfab_roboflow.py with ROBOFLOW_API_KEY."
        )

    try:
        import gdown
    except ImportError as e:
        raise SystemExit("pip install gdown") from e

    args.download_dir.mkdir(parents=True, exist_ok=True)
    archive = args.download_dir / "dfab-v7.zip"
    url = f"https://drive.google.com/uc?id={args.file_id}"
    print(f"Downloading {url}")
    try:
        gdown.download(url, output=str(archive), quiet=False, fuzzy=True)
    except TypeError:
        gdown.download(url, output=str(archive), quiet=False)

    staging = args.download_dir / "dfab_extract"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(staging)

    root = find_dfab_root(staging)
    if args.dest.exists():
        shutil.rmtree(args.dest)
    shutil.copytree(root, args.dest)

    repo_data_yaml = Path(__file__).resolve().parents[1] / "data" / "data.yaml"
    if repo_data_yaml.is_file():
        shutil.copy2(repo_data_yaml, args.dest / "data.yaml")

    print(f"dFab-7 ready at: {args.dest}")


if __name__ == "__main__":
    main()
