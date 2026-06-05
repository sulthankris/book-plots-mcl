"""Benchmark NumPy CPU MCL against PyTorch CPU/CUDA on a dense matrix."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mcl_serial import mcl, normalize_rows
from src.mcl_torch import mcl_torch, resolve_torch_device


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark MCL CPU and PyTorch backends")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--density", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--inflation", type=float, default=1.6)
    parser.add_argument("--prune-threshold", type=float, default=1e-5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="results/timings/mcl_backend_benchmark.json")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _random_transition(size: int, density: float, random_state: int) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    matrix = rng.random((size, size), dtype=np.float32)
    matrix[matrix > density] = 0.0
    np.fill_diagonal(matrix, 1.0)
    return normalize_rows(matrix)


def run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    matrix = _random_transition(args.size, args.density, args.random_state)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    cpu_final, cpu_diag = mcl(
        matrix,
        inflation_power=args.inflation,
        prune_threshold=args.prune_threshold,
        max_iter=args.max_iter,
        convergence_tol=0.0,
        verbose=False,
    )
    cpu_wall = time.perf_counter() - start

    device = resolve_torch_device(args.device)
    start = time.perf_counter()
    torch_final, torch_diag = mcl_torch(
        matrix,
        inflation_power=args.inflation,
        prune_threshold=args.prune_threshold,
        max_iter=args.max_iter,
        convergence_tol=0.0,
        verbose=False,
        device=str(device),
    )
    torch_wall = time.perf_counter() - start

    max_abs_diff = float(np.max(np.abs(cpu_final - torch_final)))
    payload = {
        "size": args.size,
        "density": args.density,
        "max_iter": args.max_iter,
        "torch_device": str(device),
        "cpu_wall_seconds": cpu_wall,
        "torch_wall_seconds": torch_wall,
        "cpu_iteration_seconds": float(sum(record["total_iteration_time"] for record in cpu_diag)),
        "torch_iteration_seconds": float(sum(record["total_iteration_time"] for record in torch_diag)),
        "speedup_wall": float(cpu_wall / torch_wall) if torch_wall > 0 else None,
        "max_abs_diff": max_abs_diff,
        "cpu_nonzeros": int(np.count_nonzero(cpu_final)),
        "torch_nonzeros": int(np.count_nonzero(torch_final)),
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    run_benchmark(_parse_args())


if __name__ == "__main__":
    main()
