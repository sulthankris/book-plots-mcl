"""Serial CPU implementation of Markov Clustering."""

from __future__ import annotations

import time
from typing import Any

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg


def _as_float32_matrix(M):
    if sparse.issparse(M):
        return M.tocsr().astype(np.float32)
    return np.asarray(M, dtype=np.float32).copy()


def expand(M, expansion_power: int = 2):
    """Apply MCL expansion by matrix multiplication."""

    if expansion_power < 1:
        raise ValueError("expansion_power must be at least 1")
    result = M.copy()
    for _ in range(expansion_power - 1):
        result = result @ M
    if sparse.issparse(result):
        return result.tocsr().astype(np.float32)
    return np.asarray(result, dtype=np.float32)


def inflate(M, inflation_power: float = 2.0):
    """Apply element-wise MCL inflation."""

    if inflation_power <= 0:
        raise ValueError("inflation_power must be positive")
    if sparse.issparse(M):
        inflated = M.copy().tocsr().astype(np.float32)
        inflated.data = np.power(inflated.data, inflation_power, dtype=np.float32)
        return inflated
    return np.power(M, inflation_power, dtype=np.float32)


def prune(M, threshold: float = 1e-4):
    """Set tiny entries to zero."""

    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    if sparse.issparse(M):
        pruned = M.copy().tocsr().astype(np.float32)
        pruned.data[pruned.data < threshold] = 0.0
        pruned.eliminate_zeros()
        return pruned
    pruned = np.asarray(M, dtype=np.float32).copy()
    pruned[pruned < threshold] = 0.0
    return pruned


def normalize_rows(M):
    """Normalize a matrix so every non-empty row sums to one.

    If pruning creates a zero row, a self-loop is inserted for that row so the
    transition matrix remains row-stochastic.
    """

    if sparse.issparse(M):
        normalized = M.tocsr().astype(np.float32)
        n = normalized.shape[0]
        row_sums = np.asarray(normalized.sum(axis=1)).ravel()
        zero_rows = np.flatnonzero(row_sums <= 0)
        if zero_rows.size:
            normalized = normalized.tolil()
            for row in zero_rows:
                normalized[row, row] = 1.0
            normalized = normalized.tocsr()
            row_sums = np.asarray(normalized.sum(axis=1)).ravel()

        inv = np.zeros(n, dtype=np.float32)
        nonzero_rows = row_sums > 0
        inv[nonzero_rows] = 1.0 / row_sums[nonzero_rows]
        return sparse.diags(inv, dtype=np.float32).dot(normalized).tocsr()

    normalized = np.asarray(M, dtype=np.float32).copy()
    row_sums = normalized.sum(axis=1, keepdims=True)
    zero_rows = np.flatnonzero(row_sums[:, 0] <= 0)
    if zero_rows.size:
        normalized[zero_rows, :] = 0.0
        normalized[zero_rows, zero_rows] = 1.0
        row_sums = normalized.sum(axis=1, keepdims=True)

    return np.divide(
        normalized,
        row_sums,
        out=np.zeros_like(normalized, dtype=np.float32),
        where=row_sums > 0,
    ).astype(np.float32, copy=False)


def matrix_delta(previous, current) -> float:
    """Return the Frobenius norm between two matrices."""

    diff = current - previous
    if sparse.issparse(diff):
        return float(sparse_linalg.norm(diff))
    return float(np.linalg.norm(diff))


def has_converged(previous, current, tol: float) -> bool:
    return matrix_delta(previous, current) < tol


def _nonzero_count(M) -> int:
    if sparse.issparse(M):
        return int(M.nnz)
    return int(np.count_nonzero(M))


def _assert_finite(M) -> None:
    values = M.data if sparse.issparse(M) else np.asarray(M)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("MCL matrix contains NaN or Inf values")


def mcl(
    M,
    expansion_power: int = 2,
    inflation_power: float = 2.0,
    prune_threshold: float = 1e-4,
    max_iter: int = 50,
    convergence_tol: float = 1e-5,
    verbose: bool = True,
):
    """Run serial Markov Clustering on a row-stochastic transition matrix."""

    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    current = normalize_rows(_as_float32_matrix(M))
    diagnostics: list[dict[str, Any]] = []

    for iteration in range(1, max_iter + 1):
        previous = current.copy()
        iteration_start = time.perf_counter()

        start = time.perf_counter()
        current = expand(current, expansion_power=expansion_power)
        expansion_time = time.perf_counter() - start

        start = time.perf_counter()
        current = inflate(current, inflation_power=inflation_power)
        inflation_time = time.perf_counter() - start

        start = time.perf_counter()
        current = prune(current, threshold=prune_threshold)
        pruning_time = time.perf_counter() - start

        start = time.perf_counter()
        current = normalize_rows(current)
        normalization_time = time.perf_counter() - start

        _assert_finite(current)
        delta = matrix_delta(previous, current)
        total_iteration_time = time.perf_counter() - iteration_start
        nonzero_count = _nonzero_count(current)

        record = {
            "iteration": iteration,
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
                f"iteration={iteration} delta={delta:.6g} "
                f"nonzeros={nonzero_count} time={total_iteration_time:.3f}s"
            )

        if delta < convergence_tol:
            break

    return current, diagnostics


def extract_clusters(M, threshold: float = 1e-3) -> list[list[int]]:
    """Extract clusters as connected components above a matrix threshold."""

    n = M.shape[0]
    graph = nx.Graph()
    graph.add_nodes_from(range(n))

    if sparse.issparse(M):
        coo = M.tocoo()
        for row, col, value in zip(coo.row, coo.col, coo.data):
            if row != col and value > threshold:
                graph.add_edge(int(row), int(col))
    else:
        dense = np.asarray(M)
        mask = (dense > threshold) | (dense.T > threshold)
        np.fill_diagonal(mask, False)
        rows, cols = np.where(np.triu(mask, k=1))
        graph.add_edges_from((int(row), int(col)) for row, col in zip(rows, cols))

    clusters = [sorted(component) for component in nx.connected_components(graph)]
    clusters.sort(key=lambda cluster: (cluster[0] if cluster else -1, len(cluster)))
    return clusters


def assign_cluster_labels(clusters: list[list[int]], n: int) -> list[int]:
    """Assign one integer cluster label to each item."""

    labels = [-1] * n
    next_label = 0
    for cluster in clusters:
        if not cluster:
            continue
        for index in cluster:
            if 0 <= index < n:
                labels[index] = next_label
        next_label += 1

    for index, label in enumerate(labels):
        if label == -1:
            labels[index] = next_label
            next_label += 1

    return labels
