"""Post-processing for merging tiny MCL clusters into thematic clusters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .evaluation import broad_genre, genre_list


@dataclass(frozen=True)
class MergeWeights:
    centroid: float = 0.65
    graph: float = 0.20
    genre: float = 0.15


def _normalize_dense_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix, dtype=np.float32), where=norms > 0)


def _cluster_centroid(X, cluster: list[int]) -> np.ndarray:
    if not cluster:
        return np.zeros((X.shape[1],), dtype=np.float32)
    centroid = X[cluster].mean(axis=0)
    if sparse.issparse(centroid):
        centroid = centroid.toarray()
    centroid = np.asarray(centroid, dtype=np.float32).reshape(1, -1)
    return _normalize_dense_rows(centroid)[0]


def _broad_genre_set(genres: list[Any], cluster: list[int]) -> set[str]:
    labels: set[str] = set()
    for index in cluster:
        if not 0 <= index < len(genres):
            continue
        for label in genre_list(genres[index]):
            family = broad_genre(label)
            if family != "Unknown":
                labels.add(family)
    return labels


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _graph_affinity(source: list[int], target: list[int], affinity_matrix, mode: str = "max") -> float:
    if not source or not target:
        return 0.0

    if sparse.issparse(affinity_matrix):
        forward = affinity_matrix[source, :][:, target].data
        backward = affinity_matrix[target, :][:, source].data
        values = np.concatenate([forward, backward]) if forward.size or backward.size else np.array([], dtype=np.float32)
    else:
        matrix = np.asarray(affinity_matrix)
        forward = matrix[np.ix_(source, target)].ravel()
        backward = matrix[np.ix_(target, source)].ravel()
        values = np.concatenate([forward, backward])

    values = values[values > 0]
    if values.size == 0:
        return 0.0
    if mode == "mean":
        return float(values.mean())
    if mode == "sum":
        return float(values.sum())
    if mode == "median":
        return float(np.median(values))
    return float(values.max())


def merge_small_clusters(
    clusters: list[list[int]],
    X,
    affinity_matrix,
    genres: list[Any] | None = None,
    min_cluster_size: int = 5,
    min_merge_score: float = 0.08,
    weights: MergeWeights | None = None,
    graph_affinity_mode: str = "max",
) -> tuple[list[list[int]], dict[str, Any]]:
    """Merge clusters smaller than `min_cluster_size` into larger clusters.

    The merge score combines semantic similarity from TF-IDF centroids, direct
    connectivity in the original similarity graph, and broad genre-family
    overlap when genre metadata is available.
    """

    if min_cluster_size <= 1:
        return [sorted(cluster) for cluster in clusters], {
            "merge_enabled": False,
            "reason": "min_cluster_size <= 1",
            "merged_cluster_count": len(clusters),
            "merged_small_cluster_count": 0,
            "unmerged_small_cluster_count": 0,
        }
    if min_merge_score < 0:
        raise ValueError("min_merge_score must be non-negative")
    if graph_affinity_mode not in {"max", "mean", "sum", "median"}:
        raise ValueError("graph_affinity_mode must be one of max, mean, sum, median")

    weights = weights or MergeWeights()
    genres = genres or [[] for _ in range(X.shape[0])]
    normalized_weight_sum = weights.centroid + weights.graph + weights.genre
    if normalized_weight_sum <= 0:
        raise ValueError("At least one merge weight must be positive")

    large_clusters = [sorted(cluster) for cluster in clusters if len(cluster) >= min_cluster_size]
    small_clusters = [sorted(cluster) for cluster in clusters if len(cluster) < min_cluster_size]

    if not large_clusters or not small_clusters:
        merged = [sorted(cluster) for cluster in clusters]
        merged.sort(key=lambda cluster: (cluster[0] if cluster else -1, len(cluster)))
        return merged, {
            "merge_enabled": True,
            "min_cluster_size": min_cluster_size,
            "min_merge_score": min_merge_score,
            "merged_cluster_count": len(merged),
            "merged_small_cluster_count": 0,
            "unmerged_small_cluster_count": len(small_clusters),
        }

    target_clusters = [list(cluster) for cluster in large_clusters]
    target_centroids = np.vstack([_cluster_centroid(X, cluster) for cluster in target_clusters]).astype(np.float32)
    target_genres = [_broad_genre_set(genres, cluster) for cluster in target_clusters]
    target_sizes = np.array([len(cluster) for cluster in target_clusters], dtype=np.float32)

    retained_small_clusters: list[list[int]] = []
    merge_records: list[dict[str, Any]] = []

    for source in sorted(small_clusters, key=lambda cluster: (-len(cluster), cluster[0] if cluster else -1)):
        source_centroid = _cluster_centroid(X, source)
        centroid_scores = target_centroids @ source_centroid
        source_genres = _broad_genre_set(genres, source)

        best_index = -1
        best_score = -1.0
        best_parts: dict[str, float] = {}
        for target_index, target in enumerate(target_clusters):
            centroid_score = float(max(0.0, centroid_scores[target_index]))
            graph_score = _graph_affinity(source, target, affinity_matrix, mode=graph_affinity_mode)
            genre_score = _jaccard(source_genres, target_genres[target_index])
            score = (
                weights.centroid * centroid_score
                + weights.graph * graph_score
                + weights.genre * genre_score
            ) / normalized_weight_sum

            if score > best_score:
                best_index = target_index
                best_score = score
                best_parts = {
                    "centroid_score": centroid_score,
                    "graph_score": graph_score,
                    "genre_score": genre_score,
                }

        if best_index >= 0 and best_score >= min_merge_score:
            target_clusters[best_index].extend(source)
            target_clusters[best_index].sort()
            merge_records.append(
                {
                    "source_size": len(source),
                    "target_index": best_index,
                    "score": float(best_score),
                    **best_parts,
                }
            )

            old_size = target_sizes[best_index]
            new_size = old_size + len(source)
            updated = (target_centroids[best_index] * old_size) + (source_centroid * len(source))
            target_centroids[best_index] = _normalize_dense_rows(updated.reshape(1, -1))[0]
            target_sizes[best_index] = new_size
            target_genres[best_index] |= source_genres
        else:
            retained_small_clusters.append(source)

    merged_clusters = [sorted(cluster) for cluster in target_clusters + retained_small_clusters]
    merged_clusters.sort(key=lambda cluster: (cluster[0] if cluster else -1, len(cluster)))
    metadata = {
        "merge_enabled": True,
        "min_cluster_size": min_cluster_size,
        "min_merge_score": min_merge_score,
        "merge_weights": {
            "centroid": weights.centroid,
            "graph": weights.graph,
            "genre": weights.genre,
        },
        "graph_affinity_mode": graph_affinity_mode,
        "original_cluster_count": len(clusters),
        "merged_cluster_count": len(merged_clusters),
        "candidate_small_cluster_count": len(small_clusters),
        "merged_small_cluster_count": len(merge_records),
        "unmerged_small_cluster_count": len(retained_small_clusters),
        "mean_merge_score": float(np.mean([record["score"] for record in merge_records])) if merge_records else 0.0,
    }
    return merged_clusters, metadata
