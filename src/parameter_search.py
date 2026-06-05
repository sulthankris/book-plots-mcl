"""Automated objective-driven parameter search for the 1000-book baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from .cluster_merge import MergeWeights, merge_small_clusters
from .data_loader import load_cmu_books
from .evaluation import cluster_quality_summary
from .graph_builder import build_topk_similarity_graph
from .mcl_serial import extract_clusters, mcl
from .text_features import build_tfidf_features


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search MCL and merge parameters for the 1000-book baseline")
    parser.add_argument("--data-path", default="data/raw/booksummaries.txt")
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--n-trials", type=int, default=24)
    parser.add_argument("--output-dir", default="results/search")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--tfidf-max-features", type=int, default=20000)
    parser.add_argument("--tfidf-min-df", type=int, default=3)
    parser.add_argument("--tfidf-max-df", type=float, default=0.8)
    parser.add_argument("--min-summary-words", type=int, default=100)
    return parser.parse_args()


def _sample_books(df: pd.DataFrame, sample_size: int, random_state: int) -> pd.DataFrame:
    if sample_size <= 0 or sample_size >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)


def _log_uniform(rng: np.random.Generator, low_exp: float, high_exp: float) -> float:
    return float(10 ** rng.uniform(low_exp, high_exp))


def _trial_parameters(rng: np.random.Generator, n_trials: int) -> list[dict[str, Any]]:
    seeded = [
        {
            "k": 40,
            "min_similarity": 0.04,
            "inflation": 1.6,
            "prune_threshold": 1e-5,
            "self_loop_weight": 1.0,
            "cluster_threshold": 1e-3,
            "min_merged_cluster_size": 5,
            "min_merge_score": 0.08,
        },
        {
            "k": 50,
            "min_similarity": 0.035,
            "inflation": 1.5,
            "prune_threshold": 1e-6,
            "self_loop_weight": 0.5,
            "cluster_threshold": 1e-3,
            "min_merged_cluster_size": 5,
            "min_merge_score": 0.08,
        },
        {
            "k": 60,
            "min_similarity": 0.03,
            "inflation": 1.55,
            "prune_threshold": 3e-6,
            "self_loop_weight": 0.25,
            "cluster_threshold": 1e-3,
            "min_merged_cluster_size": 6,
            "min_merge_score": 0.07,
        },
        {
            "k": 35,
            "min_similarity": 0.04,
            "inflation": 1.65,
            "prune_threshold": 1e-5,
            "self_loop_weight": 0.75,
            "cluster_threshold": 1e-3,
            "min_merged_cluster_size": 5,
            "min_merge_score": 0.09,
        },
    ]
    trials = seeded[: max(0, min(len(seeded), n_trials))]

    k_choices = np.array([25, 30, 35, 40, 45, 50, 60, 75])
    self_loop_choices = np.array([0.1, 0.25, 0.5, 0.75, 1.0])
    cluster_threshold_choices = np.array([1e-4, 5e-4, 1e-3, 2e-3])
    min_size_choices = np.array([4, 5, 6, 8])

    while len(trials) < n_trials:
        trials.append(
            {
                "k": int(rng.choice(k_choices)),
                "min_similarity": float(rng.uniform(0.025, 0.055)),
                "inflation": float(rng.uniform(1.35, 1.8)),
                "prune_threshold": _log_uniform(rng, -6.5, -4.5),
                "self_loop_weight": float(rng.choice(self_loop_choices)),
                "cluster_threshold": float(rng.choice(cluster_threshold_choices)),
                "min_merged_cluster_size": int(rng.choice(min_size_choices)),
                "min_merge_score": float(rng.uniform(0.04, 0.14)),
            }
        )
    return trials


def evaluate_trial(
    X,
    genres: list[Any],
    params: dict[str, Any],
    max_iter: int = 35,
    convergence_tol: float = 1e-5,
) -> dict[str, Any]:
    transition = build_topk_similarity_graph(
        X,
        k=int(params["k"]),
        min_similarity=float(params["min_similarity"]),
        add_self_loops=float(params["self_loop_weight"]) > 0,
        self_loop_weight=float(params["self_loop_weight"]),
        mode="dense",
    )
    final_matrix, diagnostics = mcl(
        transition,
        expansion_power=2,
        inflation_power=float(params["inflation"]),
        prune_threshold=float(params["prune_threshold"]),
        max_iter=max_iter,
        convergence_tol=convergence_tol,
        verbose=False,
    )
    raw_clusters = extract_clusters(final_matrix, threshold=float(params["cluster_threshold"]))
    merged_clusters, merge_metadata = merge_small_clusters(
        raw_clusters,
        X,
        transition,
        genres=genres,
        min_cluster_size=int(params["min_merged_cluster_size"]),
        min_merge_score=float(params["min_merge_score"]),
        weights=MergeWeights(centroid=0.65, graph=0.20, genre=0.15),
        graph_affinity_mode="max",
    )
    summary = cluster_quality_summary(merged_clusters, genres)
    raw_summary = cluster_quality_summary(raw_clusters, genres)
    summary.update(
        {
            "raw_cluster_count": raw_summary["number_of_clusters"],
            "raw_singleton_rate": raw_summary["singleton_rate"],
            "raw_grouped_book_rate": raw_summary["grouped_book_rate"],
            "mcl_iterations": len(diagnostics),
            "total_mcl_time_seconds": float(sum(record["total_iteration_time"] for record in diagnostics)),
            "initial_nonzero_count": int(np.count_nonzero(transition)),
            "final_nonzero_count": int(final_matrix.nnz if sparse.issparse(final_matrix) else np.count_nonzero(final_matrix)),
            "merge_metadata": merge_metadata,
            **params,
        }
    )
    return summary


def run_search(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.random_state)

    df = load_cmu_books(args.data_path, min_summary_words=args.min_summary_words, output_path="data/processed/books_clean.csv")
    df = _sample_books(df, args.sample_size, args.random_state)
    min_df = min(args.tfidf_min_df, max(1, len(df)))
    X, _vectorizer = build_tfidf_features(
        df["summary"].tolist(),
        max_features=args.tfidf_max_features,
        min_df=min_df,
        max_df=args.tfidf_max_df,
    )
    genres = df["genres"].tolist()

    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for trial_index, params in enumerate(_trial_parameters(rng, args.n_trials), start=1):
        result = evaluate_trial(X, genres, params)
        result["trial"] = trial_index
        rows.append(result)
        if best is None or float(result["objective_score"]) > float(best["objective_score"]):
            best = result
        print(
            f"trial={trial_index:02d} score={result['objective_score']:.4f} "
            f"clusters={result['number_of_clusters']} singletons={result['singleton_rate']:.3f} "
            f"median={result['median_cluster_size']:.1f} max={result['maximum_cluster_size']}"
        )

    trials_df = pd.DataFrame(rows).sort_values("objective_score", ascending=False)
    trials_path = output_dir / "trials.csv"
    trials_df.to_csv(trials_path, index=False)

    if best is None:
        raise RuntimeError("No trials were evaluated")

    best_params = {
        "sample_size": args.sample_size,
        "k": int(best["k"]),
        "min_similarity": float(best["min_similarity"]),
        "inflation": float(best["inflation"]),
        "prune_threshold": float(best["prune_threshold"]),
        "cluster_threshold": float(best["cluster_threshold"]),
        "self_loop_weight": float(best["self_loop_weight"]),
        "merge_small_clusters": True,
        "min_merged_cluster_size": int(best["min_merged_cluster_size"]),
        "min_merge_score": float(best["min_merge_score"]),
        "merge_centroid_weight": 0.65,
        "merge_graph_weight": 0.20,
        "merge_genre_weight": 0.15,
        "merge_graph_affinity_mode": "max",
        "max_iter": 35,
        "convergence_tol": 1e-5,
        "graph_mode": "dense",
    }
    best_payload = {"best_params": best_params, "best_result": best}
    best_path = output_dir / "best_params.json"
    best_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")

    print(f"Saved trials: {trials_path}")
    print(f"Saved best parameters: {best_path}")
    return best_payload


def main() -> None:
    run_search(_parse_args())


if __name__ == "__main__":
    main()
