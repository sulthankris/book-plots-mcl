"""PyTorch dense backend for Markov Clustering.

This backend mirrors `mcl_serial.py` but executes dense matrix operations with
PyTorch tensors. If a CUDA device is available, expansion, inflation, pruning,
normalization, and convergence checks can run on the GPU.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for the torch MCL backend") from exc
    return torch


def resolve_torch_device(device: str | None = None):
    """Resolve an explicit or automatic PyTorch device."""

    torch = _torch()
    if device and device != "auto":
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device, but torch.cuda.is_available() is False")
        return resolved
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync_if_needed(device) -> None:
    torch = _torch()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _as_torch_dense(M, device, dtype=None):
    torch = _torch()
    dtype = dtype or torch.float32
    if sparse.issparse(M):
        M = M.toarray()
    array = np.asarray(M, dtype=np.float32)
    return torch.as_tensor(array, dtype=dtype, device=device).clone()


def normalize_rows_torch(M):
    """Normalize rows of a dense PyTorch transition matrix."""

    torch = _torch()
    normalized = M.clone()
    row_sums = normalized.sum(dim=1, keepdim=True)
    zero_rows = row_sums.squeeze(1) <= 0
    if bool(zero_rows.any().item()):
        indices = torch.nonzero(zero_rows, as_tuple=False).flatten()
        normalized[indices, :] = 0.0
        normalized[indices, indices] = 1.0
        row_sums = normalized.sum(dim=1, keepdim=True)

    return torch.where(row_sums > 0, normalized / row_sums, torch.zeros_like(normalized))


def expand_torch(M, expansion_power: int = 2):
    """Apply MCL expansion with dense PyTorch matrix multiplication."""

    if expansion_power < 1:
        raise ValueError("expansion_power must be at least 1")
    result = M.clone()
    for _ in range(expansion_power - 1):
        result = result @ M
    return result


def inflate_torch(M, inflation_power: float = 2.0):
    """Apply element-wise MCL inflation with PyTorch."""

    if inflation_power <= 0:
        raise ValueError("inflation_power must be positive")
    return M.pow(inflation_power)


def prune_torch(M, threshold: float = 1e-4):
    """Set tiny tensor entries to zero."""

    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    torch = _torch()
    return torch.where(M < threshold, torch.zeros_like(M), M)


def matrix_delta_torch(previous, current) -> float:
    """Return Frobenius norm between two PyTorch tensors."""

    return float((current - previous).norm().detach().cpu().item())


def _nonzero_count_torch(M) -> int:
    torch = _torch()
    return int(torch.count_nonzero(M).detach().cpu().item())


def _assert_finite_torch(M) -> None:
    torch = _torch()
    if not bool(torch.isfinite(M).all().detach().cpu().item()):
        raise FloatingPointError("MCL matrix contains NaN or Inf values")


def mcl_torch(
    M,
    expansion_power: int = 2,
    inflation_power: float = 2.0,
    prune_threshold: float = 1e-4,
    max_iter: int = 50,
    convergence_tol: float = 1e-5,
    verbose: bool = True,
    device: str | None = "auto",
    return_torch: bool = False,
):
    """Run dense MCL with PyTorch on CPU or CUDA.

    Returns a NumPy matrix by default so downstream cluster extraction and
    reporting can remain backend-independent.
    """

    torch = _torch()
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    resolved_device = resolve_torch_device(device)
    diagnostics: list[dict[str, Any]] = []

    with torch.no_grad():
        current = normalize_rows_torch(_as_torch_dense(M, resolved_device))
        _sync_if_needed(resolved_device)

        for iteration in range(1, max_iter + 1):
            previous = current.clone()
            iteration_start = time.perf_counter()

            _sync_if_needed(resolved_device)
            start = time.perf_counter()
            current = expand_torch(current, expansion_power=expansion_power)
            _sync_if_needed(resolved_device)
            expansion_time = time.perf_counter() - start

            start = time.perf_counter()
            current = inflate_torch(current, inflation_power=inflation_power)
            _sync_if_needed(resolved_device)
            inflation_time = time.perf_counter() - start

            start = time.perf_counter()
            current = prune_torch(current, threshold=prune_threshold)
            _sync_if_needed(resolved_device)
            pruning_time = time.perf_counter() - start

            start = time.perf_counter()
            current = normalize_rows_torch(current)
            _sync_if_needed(resolved_device)
            normalization_time = time.perf_counter() - start

            _assert_finite_torch(current)
            delta = matrix_delta_torch(previous, current)
            _sync_if_needed(resolved_device)
            total_iteration_time = time.perf_counter() - iteration_start
            nonzero_count = _nonzero_count_torch(current)

            record = {
                "iteration": iteration,
                "backend": "torch",
                "device": str(resolved_device),
                "expansion_time": expansion_time,
                "inflation_time": inflation_time,
                "pruning_time": pruning_time,
                "normalization_time": normalization_time,
                "total_iteration_time": total_iteration_time,
                "delta": delta,
                "nonzero_count": nonzero_count,
            }
            diagnostics.append(record)

            if verbose:
                print(
                    f"iteration={iteration} backend=torch device={resolved_device} "
                    f"delta={delta:.6g} nonzeros={nonzero_count} "
                    f"time={total_iteration_time:.3f}s"
                )

            if delta < convergence_tol:
                break

        if return_torch:
            return current, diagnostics
        return current.detach().cpu().numpy().astype(np.float32, copy=False), diagnostics
