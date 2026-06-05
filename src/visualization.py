"""Matplotlib visualizations for clustering outputs and MCL diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD


def _ensure_parent(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _diagnostics_frame(diagnostics: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(diagnostics, pd.DataFrame):
        return diagnostics
    return pd.DataFrame(diagnostics)


def plot_cluster_size_distribution(clusters: list[list[int]], output_path: str | Path) -> Path:
    output = _ensure_parent(output_path)
    sizes = [len(cluster) for cluster in clusters]

    plt.figure(figsize=(8, 5))
    if sizes:
        bins = min(30, max(1, len(set(sizes))))
        plt.hist(sizes, bins=bins, color="#4c78a8", edgecolor="black")
    plt.xlabel("Cluster size")
    plt.ylabel("Number of clusters")
    plt.title("Cluster Size Distribution")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
    return output


def plot_runtime_per_iteration(
    diagnostics: list[dict[str, Any]] | pd.DataFrame,
    output_path: str | Path,
) -> Path:
    output = _ensure_parent(output_path)
    df = _diagnostics_frame(diagnostics)

    plt.figure(figsize=(8, 5))
    if not df.empty:
        plt.plot(df["iteration"], df["total_iteration_time"], marker="o", color="#f58518")
    plt.xlabel("Iteration")
    plt.ylabel("Seconds")
    plt.title("MCL Runtime per Iteration")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
    return output


def plot_nonzeros_per_iteration(
    diagnostics: list[dict[str, Any]] | pd.DataFrame,
    output_path: str | Path,
) -> Path:
    output = _ensure_parent(output_path)
    df = _diagnostics_frame(diagnostics)

    plt.figure(figsize=(8, 5))
    if not df.empty:
        plt.plot(df["iteration"], df["nonzero_count"], marker="o", color="#54a24b")
    plt.xlabel("Iteration")
    plt.ylabel("Nonzero entries")
    plt.title("MCL Matrix Nonzeros per Iteration")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
    return output


def plot_tfidf_2d(
    X,
    labels: list[int],
    output_path: str | Path,
    max_points: int = 2000,
) -> Path:
    output = _ensure_parent(output_path)
    n_samples = X.shape[0]
    n_points = min(n_samples, max_points)

    if n_points == 0:
        coords = np.empty((0, 2), dtype=np.float32)
    else:
        X_subset = X[:n_points]
        if X_subset.shape[1] >= 2 and n_points >= 2:
            coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(X_subset)
        else:
            coords = np.zeros((n_points, 2), dtype=np.float32)

    plt.figure(figsize=(8, 6))
    if coords.size:
        plt.scatter(coords[:, 0], coords[:, 1], c=labels[:n_points], cmap="tab20", s=12, alpha=0.8)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.title("TF-IDF 2D Projection")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
    return output


def save_default_plots(
    clusters: list[list[int]],
    diagnostics: list[dict[str, Any]] | pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    figures_dir = Path(output_dir) / "figures"
    return [
        plot_cluster_size_distribution(clusters, figures_dir / "cluster_sizes.png"),
        plot_runtime_per_iteration(diagnostics, figures_dir / "runtime_per_iteration.png"),
        plot_nonzeros_per_iteration(diagnostics, figures_dir / "nonzeros_per_iteration.png"),
    ]
