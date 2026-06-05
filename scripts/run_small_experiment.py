"""Run the recommended small serial CPU MCL experiment."""

from __future__ import annotations

import subprocess
import sys


def main() -> None:
    command = [
        sys.executable,
        "-m",
        "src.run_pipeline",
        "--data-path",
        "data/raw/booksummaries.txt",
        "--sample-size",
        "500",
        "--k",
        "20",
        "--inflation",
        "2.0",
        "--max-iter",
        "20",
        "--output-dir",
        "results/",
    ]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
