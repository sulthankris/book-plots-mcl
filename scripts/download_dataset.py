"""Download and extract the CMU Book Summary Dataset."""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path


DATASET_URL = "https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the CMU Book Summary Dataset")
    parser.add_argument("--url", default=DATASET_URL)
    parser.add_argument("--output-dir", default="data/raw")
    parser.add_argument("--archive-name", default="booksummaries.tar.gz")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def download_dataset(url: str = DATASET_URL, output_dir: str | Path = "data/raw", force: bool = False) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / "booksummaries.tar.gz"

    if force or not archive_path.exists():
        print(f"Downloading {url} -> {archive_path}")
        urllib.request.urlretrieve(url, archive_path)
    else:
        print(f"Archive already exists: {archive_path}")

    print(f"Extracting {archive_path} -> {output}")
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(output)

    return output / "booksummaries.txt"


def main() -> None:
    args = _parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / args.archive_name

    if args.force or not archive_path.exists():
        print(f"Downloading {args.url} -> {archive_path}")
        urllib.request.urlretrieve(args.url, archive_path)
    else:
        print(f"Archive already exists: {archive_path}")

    print(f"Extracting {archive_path} -> {output}")
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(output)


if __name__ == "__main__":
    main()
