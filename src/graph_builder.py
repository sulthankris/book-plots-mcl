"""Similarity graph construction for book TF-IDF vectors."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _normalize_rows_dense(M: np.ndarray) -> np.ndarray:
    row_sums = M.sum(axis=1, keepdims=True)
    nonzero_rows = row_sums[:, 0] > 0
    normalized = np.zeros_like(M, dtype=np.float32)
    normalized[nonzero_rows] = M[nonzero_rows] / row_sums[nonzero_rows]
    return normalized.astype(np.float32, copy=False)


def _normalize_rows_sparse(M: sparse.spmatrix) -> sparse.csr_matrix:
    M = M.tocsr().astype(np.float32)
    row_sums = np.asarray(M.sum(axis=1)).ravel()
    nonzero_rows = row_sums > 0
    inv = np.zeros_like(row_sums, dtype=np.float32)
    inv[nonzero_rows] = 1.0 / row_sums[nonzero_rows]
    return sparse.diags(inv, dtype=np.float32).dot(M).tocsr()


def _similarity_matrix(X) -> np.ndarray:
    S = X @ X.T
    if sparse.issparse(S):
        S = S.toarray()
    return np.asarray(S, dtype=np.float32)


def _build_dense_topk(
    X,
    k: int,
    min_similarity: float,
    add_self_loops: bool,
    self_loop_weight: float,
) -> np.ndarray:
    S = _similarity_matrix(X)
    n = S.shape[0]
    W = np.zeros((n, n), dtype=np.float32)

    if n == 0:
        return W

    neighbors_per_row = max(0, min(k, n - 1))
    for row in range(n):
        sims = S[row].copy()
        sims[row] = -np.inf
        valid = np.flatnonzero(sims >= min_similarity)
        if valid.size == 0 or neighbors_per_row == 0:
            continue

        if valid.size > neighbors_per_row:
            candidates = valid[np.argpartition(sims[valid], -neighbors_per_row)[-neighbors_per_row:]]
            candidates = candidates[np.argsort(sims[candidates])[::-1]]
        else:
            candidates = valid[np.argsort(sims[valid])[::-1]]

        W[row, candidates] = sims[candidates]

    W = np.maximum(W, W.T)
    if add_self_loops:
        np.fill_diagonal(W, self_loop_weight)

    return _normalize_rows_dense(W)


def _build_sparse_topk(
    X,
    k: int,
    min_similarity: float,
    add_self_loops: bool,
    self_loop_weight: float,
) -> sparse.csr_matrix:
    S = X @ X.T
    if not sparse.issparse(S):
        S = sparse.csr_matrix(S)
    S = S.tocsr().astype(np.float32)
    S.setdiag(0.0)
    S.eliminate_zeros()

    n = S.shape[0]
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    neighbors_per_row = max(0, min(k, max(0, n - 1)))

    if neighbors_per_row > 0:
        for row in range(n):
            start, end = S.indptr[row], S.indptr[row + 1]
            row_cols = S.indices[start:end]
            row_data = S.data[start:end]
            keep_mask = row_data >= min_similarity
            row_cols = row_cols[keep_mask]
            row_data = row_data[keep_mask]

            if row_data.size == 0:
                continue

            if row_data.size > neighbors_per_row:
                selected = np.argpartition(row_data, -neighbors_per_row)[-neighbors_per_row:]
                selected = selected[np.argsort(row_data[selected])[::-1]]
            else:
                selected = np.argsort(row_data)[::-1]

            rows.extend([row] * len(selected))
            cols.extend(row_cols[selected].tolist())
            data.extend(row_data[selected].astype(float).tolist())

    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)
    W = W.maximum(W.T).tocsr()
    if add_self_loops:
        W.setdiag(self_loop_weight)
        W.eliminate_zeros()

    return _normalize_rows_sparse(W)


def build_topk_similarity_graph(
    X,
    k: int = 20,
    min_similarity: float = 0.05,
    add_self_loops: bool = True,
    self_loop_weight: float = 1.0,
    mode: str = "dense",
):
    """Build a row-stochastic top-k cosine similarity transition matrix.

    `X` is expected to contain L2-normalized TF-IDF vectors, so cosine
    similarity is computed as a dot product.
    """

    if k < 0:
        raise ValueError("k must be non-negative")
    if self_loop_weight < 0:
        raise ValueError("self_loop_weight must be non-negative")
    if mode not in {"dense", "sparse"}:
        raise ValueError("mode must be either 'dense' or 'sparse'")

    if mode == "sparse":
        return _build_sparse_topk(X, k, min_similarity, add_self_loops, self_loop_weight)
    return _build_dense_topk(X, k, min_similarity, add_self_loops, self_loop_weight)
