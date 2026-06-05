"""Command-line pipeline for serial CPU book-summary clustering with MCL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .cluster_merge import MergeWeights, merge_small_clusters
from .data_loader import load_cmu_books
from .evaluation import cluster_details, cluster_quality_summary, print_cluster_examples
from .graph_builder import build_topk_similarity_graph
from .mcl_serial import assign_cluster_labels, extract_clusters, mcl
from .mcl_torch import mcl_torch
from .text_features import build_tfidf_features
from .visualization import plot_tfidf_2d, save_default_plots


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the serial CPU MCL book clustering pipeline")
    parser.add_argument("--data-path", default="data/raw/booksummaries.txt")
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--min-similarity", type=float, default=0.04)
    parser.add_argument("--expansion-power", type=int, default=2)
    parser.add_argument("--inflation", type=float, default=1.6)
    parser.add_argument("--max-iter", type=int, default=35)
    parser.add_argument("--prune-threshold", type=float, default=1e-5)
    parser.add_argument("--convergence-tol", type=float, default=1e-5)
    parser.add_argument("--cluster-threshold", type=float, default=1e-3)
    parser.add_argument("--self-loop-weight", type=float, default=1.0)
    parser.add_argument("--output-dir", default="results/")
    parser.add_argument("--min-summary-words", type=int, default=100)
    parser.add_argument("--tfidf-max-features", type=int, default=20000)
    parser.add_argument("--tfidf-min-df", type=int, default=3)
    parser.add_argument("--tfidf-max-df", type=float, default=0.8)
    parser.add_argument("--graph-mode", choices=("dense", "sparse"), default="dense")
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--torch-device", default="auto", help="PyTorch device, e.g. auto, cpu, cuda, cuda:0")
    parser.add_argument("--merge-small-clusters", action="store_true")
    parser.add_argument("--min-merged-cluster-size", type=int, default=5)
    parser.add_argument("--min-merge-score", type=float, default=0.08)
    parser.add_argument("--merge-centroid-weight", type=float, default=0.65)
    parser.add_argument("--merge-graph-weight", type=float, default=0.20)
    parser.add_argument("--merge-genre-weight", type=float, default=0.15)
    parser.add_argument("--merge-graph-affinity-mode", choices=("max", "mean", "sum", "median"), default="max")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip-2d-plot", action="store_true")
    return parser.parse_args()


def _make_output_dirs(output_dir: Path) -> None:
    for subdir in ("clusters", "figures", "timings"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def _assert_transition_matrix_is_finite(M) -> None:
    values = M.data if sparse.issparse(M) else np.asarray(M)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Transition matrix contains NaN or Inf values")


def _sample_books(df: pd.DataFrame, sample_size: int, random_state: int) -> pd.DataFrame:
    if sample_size <= 0 or sample_size >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)


def run_pipeline(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    _make_output_dirs(output_dir)

    if not args.quiet:
        print("Loading and cleaning dataset...")
    cleaned_path = Path("data/processed/books_clean.csv")
    df = load_cmu_books(
        args.data_path,
        min_summary_words=args.min_summary_words,
        output_path=cleaned_path,
    )
    if df.empty:
        raise ValueError("No books remain after summary filtering")

    df = _sample_books(df, args.sample_size, args.random_state)
    if not args.quiet:
        print(f"Using {len(df)} books")

    min_df = min(args.tfidf_min_df, max(1, len(df)))
    if not args.quiet:
        print("Building TF-IDF features...")
    X, vectorizer = build_tfidf_features(
        df["summary"].tolist(),
        max_features=args.tfidf_max_features,
        min_df=min_df,
        max_df=args.tfidf_max_df,
    )

    if not args.quiet:
        print("Building top-k transition matrix...")
    transition = build_topk_similarity_graph(
        X,
        k=args.k,
        min_similarity=args.min_similarity,
        add_self_loops=args.self_loop_weight > 0,
        self_loop_weight=args.self_loop_weight,
        mode=args.graph_mode,
    )
    _assert_transition_matrix_is_finite(transition)

    if not args.quiet:
        print(f"Running MCL backend: {args.backend}...")
    if args.backend == "torch":
        final_matrix, diagnostics = mcl_torch(
            transition,
            expansion_power=args.expansion_power,
            inflation_power=args.inflation,
            prune_threshold=args.prune_threshold,
            max_iter=args.max_iter,
            convergence_tol=args.convergence_tol,
            verbose=not args.quiet,
            device=args.torch_device,
        )
    else:
        final_matrix, diagnostics = mcl(
            transition,
            expansion_power=args.expansion_power,
            inflation_power=args.inflation,
            prune_threshold=args.prune_threshold,
            max_iter=args.max_iter,
            convergence_tol=args.convergence_tol,
            verbose=not args.quiet,
        )

    raw_clusters = extract_clusters(final_matrix, threshold=args.cluster_threshold)
    genre_values = df["genres"].tolist()

    if args.merge_small_clusters:
        clusters, merge_metadata = merge_small_clusters(
            raw_clusters,
            X,
            transition,
            genres=genre_values,
            min_cluster_size=args.min_merged_cluster_size,
            min_merge_score=args.min_merge_score,
            weights=MergeWeights(
                centroid=args.merge_centroid_weight,
                graph=args.merge_graph_weight,
                genre=args.merge_genre_weight,
            ),
            graph_affinity_mode=args.merge_graph_affinity_mode,
        )
    else:
        clusters = raw_clusters
        merge_metadata = {
            "merge_enabled": False,
            "original_cluster_count": len(raw_clusters),
            "merged_cluster_count": len(clusters),
            "merged_small_cluster_count": 0,
            "unmerged_small_cluster_count": 0,
        }

    raw_labels = assign_cluster_labels(raw_clusters, n=len(df))
    labels = assign_cluster_labels(clusters, n=len(df))

    assignments = df.copy()
    assignments["cluster_id"] = labels
    assignments["genres"] = assignments["genres"].apply(json.dumps)
    assignments_path = output_dir / "clusters" / "cluster_assignments.csv"
    assignments.to_csv(assignments_path, index=False)

    raw_assignments = df.copy()
    raw_assignments["cluster_id"] = raw_labels
    raw_assignments["genres"] = raw_assignments["genres"].apply(json.dumps)
    raw_assignments_path = output_dir / "clusters" / "raw_cluster_assignments.csv"
    raw_assignments.to_csv(raw_assignments_path, index=False)

    diagnostics_df = pd.DataFrame(diagnostics)
    timings_path = output_dir / "timings" / "mcl_serial_timings.csv"
    diagnostics_df.to_csv(timings_path, index=False)

    details_path = output_dir / "clusters" / "cluster_details.csv"
    pd.DataFrame(cluster_details(df, clusters)).to_csv(details_path, index=False)

    raw_details_path = output_dir / "clusters" / "raw_cluster_details.csv"
    pd.DataFrame(cluster_details(df, raw_clusters)).to_csv(raw_details_path, index=False)

    summary = cluster_quality_summary(clusters, genre_values)
    raw_summary = cluster_quality_summary(raw_clusters, genre_values)
    summary.update(
        {
            "n_features": int(X.shape[1]),
            "initial_nonzero_count": int(transition.nnz if sparse.issparse(transition) else np.count_nonzero(transition)),
            "final_nonzero_count": int(final_matrix.nnz if sparse.issparse(final_matrix) else np.count_nonzero(final_matrix)),
            "mcl_iterations": int(len(diagnostics_df)),
            "total_mcl_time_seconds": float(diagnostics_df["total_iteration_time"].sum()) if not diagnostics_df.empty else 0.0,
            "mcl_backend": args.backend,
            "torch_device": str(diagnostics_df.iloc[0].get("device", "")) if args.backend == "torch" and not diagnostics_df.empty else "",
            "raw_mcl_summary": raw_summary,
            "merge_metadata": merge_metadata,
            "parameters": {
                "sample_size": args.sample_size,
                "k": args.k,
                "min_similarity": args.min_similarity,
                "expansion_power": args.expansion_power,
                "inflation_power": args.inflation,
                "prune_threshold": args.prune_threshold,
                "max_iter": args.max_iter,
                "convergence_tol": args.convergence_tol,
                "cluster_threshold": args.cluster_threshold,
                "self_loop_weight": args.self_loop_weight,
                "graph_mode": args.graph_mode,
                "backend": args.backend,
                "torch_device": args.torch_device,
                "merge_small_clusters": args.merge_small_clusters,
                "min_merged_cluster_size": args.min_merged_cluster_size,
                "min_merge_score": args.min_merge_score,
                "merge_centroid_weight": args.merge_centroid_weight,
                "merge_graph_weight": args.merge_graph_weight,
                "merge_genre_weight": args.merge_genre_weight,
                "merge_graph_affinity_mode": args.merge_graph_affinity_mode,
            },
        }
    )
    summary_path = output_dir / "cluster_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_default_plots(clusters, diagnostics, output_dir)
    if not args.skip_2d_plot:
        plot_tfidf_2d(X, labels, output_dir / "figures" / "tfidf_2d.png")

    if not args.quiet:
        print_cluster_examples(df, clusters, top_n_clusters=5, books_per_cluster=5)
        print(f"Saved cluster assignments: {assignments_path}")
        print(f"Saved raw cluster assignments: {raw_assignments_path}")
        print(f"Saved cluster details: {details_path}")
        print(f"Saved raw cluster details: {raw_details_path}")
        print(f"Saved timings: {timings_path}")
        print(f"Saved cluster summary: {summary_path}")

    return {
        "assignments_path": str(assignments_path),
        "raw_assignments_path": str(raw_assignments_path),
        "timings_path": str(timings_path),
        "details_path": str(details_path),
        "raw_details_path": str(raw_details_path),
        "summary_path": str(summary_path),
        "summary": summary,
        "vectorizer": vectorizer,
    }


def main() -> None:
    run_pipeline(_parse_args())


if __name__ == "__main__":
    main()
