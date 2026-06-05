"""Markdown and HTML report generation for MCL clustering runs."""

from __future__ import annotations

import argparse
import html
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluation import broad_genre, genre_list


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _relpath(path: Path, start: Path) -> str:
    return os.path.relpath(path, start).replace("\\", "/")


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if np.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{100 * float(value):.1f}%"


def _summary_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    n_books = int(summary.get("n_books", 0))
    singleton_count = int(summary.get("number_of_singleton_clusters", 0))
    singleton_rate = summary.get("singleton_rate")
    if singleton_rate is None and n_books:
        singleton_rate = singleton_count / n_books
    grouped_book_rate = summary.get("grouped_book_rate")
    if grouped_book_rate is None and singleton_rate is not None:
        grouped_book_rate = 1.0 - singleton_rate

    return {
        "books": n_books,
        "clusters": int(summary.get("number_of_clusters", 0)),
        "singleton_rate": singleton_rate,
        "grouped_book_rate": grouped_book_rate,
        "max_cluster": int(summary.get("maximum_cluster_size", 0)),
        "median_cluster": float(summary.get("median_cluster_size", 0.0)),
        "features": int(summary.get("n_features", 0)),
        "initial_nonzeros": int(summary.get("initial_nonzero_count", 0)),
        "final_nonzeros": int(summary.get("final_nonzero_count", 0)),
        "mcl_iterations": int(summary.get("mcl_iterations", 0)),
        "total_mcl_time_seconds": float(summary.get("total_mcl_time_seconds", np.nan)),
        "first_purity": float(summary.get("first_genre_purity", summary.get("genre_purity", np.nan))),
        "all_purity": float(summary.get("all_genre_purity", np.nan)),
        "broad_purity": float(summary.get("broad_genre_purity", np.nan)),
        "broad_purity_no_singletons": float(summary.get("broad_genre_purity_no_singletons", np.nan)),
    }


def _experiment_rows(experiment_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for directory in experiment_dirs:
        summary_path = directory / "cluster_summary.json"
        if not summary_path.exists():
            continue
        summary = _load_json(summary_path)
        params = summary.get("parameters", {})
        metrics = _summary_metrics(summary)
        rows.append(
            {
                "name": directory.name,
                "sample": metrics["books"],
                "k": params.get("k", "n/a"),
                "inflation": params.get("inflation_power", "n/a"),
                "min_similarity": params.get("min_similarity", "n/a"),
                "prune": params.get("prune_threshold", "n/a"),
                **metrics,
            }
        )
    return rows


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    output = ["| " + " | ".join(headers) + " |"]
    output.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        output.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(output)


def _html_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def _book_broad_genres(value: Any) -> set[str]:
    labels = {broad_genre(label) for label in genre_list(value)}
    return {label for label in labels if label != "Unknown"}


def plot_broad_genre_distribution(assignments: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for value in assignments.get("genres", []):
        for label in _book_broad_genres(value):
            counts[label] = counts.get(label, 0) + 1

    series = pd.Series(counts).sort_values(ascending=False).head(12)
    plt.figure(figsize=(10, 5))
    if not series.empty:
        series.sort_values().plot(kind="barh", color="#4c78a8")
    plt.xlabel("Books with genre family")
    plt.title("Broad Genre Coverage in Sample")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def plot_top_cluster_sizes(assignments: pd.DataFrame, output_path: Path, top_n: int = 25) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sizes = assignments.groupby("cluster_id").size().sort_values(ascending=False).head(top_n)
    plt.figure(figsize=(10, 5))
    if not sizes.empty:
        sizes.sort_values().plot(kind="barh", color="#54a24b")
    plt.xlabel("Books")
    plt.ylabel("Cluster ID")
    plt.title(f"Top {top_n} Cluster Sizes")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def plot_tuning_comparison(rows: list[dict[str, Any]], output_path: Path) -> Path | None:
    if not rows:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = [row["name"] for row in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].bar(x, [row["clusters"] for row in rows], color="#4c78a8")
    axes[0, 0].set_title("Cluster Count")
    axes[0, 0].set_xticks(x, names, rotation=30, ha="right")

    axes[0, 1].bar(x, [100 * float(row["singleton_rate"] or 0.0) for row in rows], color="#e45756")
    axes[0, 1].set_title("Singleton Rate (%)")
    axes[0, 1].set_xticks(x, names, rotation=30, ha="right")

    axes[1, 0].bar(x, [row["max_cluster"] for row in rows], color="#54a24b")
    axes[1, 0].set_title("Largest Cluster")
    axes[1, 0].set_xticks(x, names, rotation=30, ha="right")

    purity = [row["broad_purity_no_singletons"] for row in rows]
    purity = [0.0 if value is None or np.isnan(value) else 100 * float(value) for value in purity]
    axes[1, 1].bar(x, purity, color="#f58518")
    axes[1, 1].set_title("Broad Purity, No Singletons (%)")
    axes[1, 1].set_xticks(x, names, rotation=30, ha="right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _top_cluster_rows(assignments: pd.DataFrame, details: pd.DataFrame | None, top_n: int = 10) -> list[list[str]]:
    sizes = assignments.groupby("cluster_id").size().sort_values(ascending=False).head(top_n)
    rows: list[list[str]] = []
    for cluster_id, size in sizes.items():
        group = assignments[assignments["cluster_id"] == cluster_id]
        titles = group["title"].astype(str).head(5).tolist()
        broad_counts: list[Any] = []
        if details is not None and not details.empty:
            match = details[details["cluster_id"] == cluster_id]
            if not match.empty:
                try:
                    broad_counts = json.loads(str(match.iloc[0]["top_broad_genres"]))
                except json.JSONDecodeError:
                    broad_counts = []

        if not broad_counts:
            counts: dict[str, int] = {}
            for value in group.get("genres", []):
                for label in _book_broad_genres(value):
                    counts[label] = counts.get(label, 0) + 1
            broad_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)[:3]

        broad_text = ", ".join(f"{label} ({count})" for label, count in broad_counts[:3]) or "unlabeled"
        rows.append([str(cluster_id), str(size), broad_text, "; ".join(titles)])
    return rows


def generate_report(
    results_dir: str | Path = "results",
    report_dir: str | Path = "results/reports",
    comparison_dirs: list[str | Path] | None = None,
) -> dict[str, str]:
    """Generate Markdown and HTML reports for a pipeline output directory."""

    results_path = Path(results_dir)
    report_path = Path(report_dir)
    report_path.mkdir(parents=True, exist_ok=True)
    figures_path = report_path / "figures"
    figures_path.mkdir(parents=True, exist_ok=True)

    summary = _load_json(results_path / "cluster_summary.json")
    metrics = _summary_metrics(summary)
    raw_summary = summary.get("raw_mcl_summary") if isinstance(summary.get("raw_mcl_summary"), dict) else None
    raw_metrics = _summary_metrics(raw_summary) if raw_summary else None
    merge_metadata = summary.get("merge_metadata", {}) if isinstance(summary.get("merge_metadata"), dict) else {}
    assignments = pd.read_csv(results_path / "clusters" / "cluster_assignments.csv")
    timings_path = results_path / "timings" / "mcl_serial_timings.csv"
    if timings_path.exists() and (not metrics["mcl_iterations"] or np.isnan(metrics["total_mcl_time_seconds"])):
        timings = pd.read_csv(timings_path)
        metrics["mcl_iterations"] = len(timings)
        metrics["total_mcl_time_seconds"] = float(timings["total_iteration_time"].sum()) if not timings.empty else 0.0
    details_path = results_path / "clusters" / "cluster_details.csv"
    details = pd.read_csv(details_path) if details_path.exists() else None

    comparison_paths = [Path(path) for path in (comparison_dirs or [])]
    comparison_rows = _experiment_rows(comparison_paths)
    if results_path not in comparison_paths:
        comparison_rows.append({"name": results_path.name or "results", **_summary_metrics(summary), **summary.get("parameters", {})})

    broad_genre_plot = plot_broad_genre_distribution(assignments, figures_path / "broad_genre_distribution.png")
    top_cluster_plot = plot_top_cluster_sizes(assignments, figures_path / "top_cluster_sizes.png")
    tuning_plot = plot_tuning_comparison(comparison_rows, figures_path / "tuning_comparison.png")

    cluster_size_plot = results_path / "figures" / "cluster_sizes.png"
    runtime_plot = results_path / "figures" / "runtime_per_iteration.png"
    nonzeros_plot = results_path / "figures" / "nonzeros_per_iteration.png"
    tfidf_plot = results_path / "figures" / "tfidf_2d.png"

    params = summary.get("parameters", {})
    metric_rows = [
        ["MCL backend", summary.get("mcl_backend", params.get("backend", "numpy"))],
        ["Torch device", summary.get("torch_device", "") or "n/a"],
        ["Books", metrics["books"]],
        ["TF-IDF features", metrics["features"]],
        ["Clusters", metrics["clusters"]],
        ["Largest cluster", metrics["max_cluster"]],
        ["Median cluster size", _fmt(metrics["median_cluster"])],
        ["Singleton rate", _pct(metrics["singleton_rate"])],
        ["Grouped-book rate", _pct(metrics["grouped_book_rate"])],
        ["MCL iterations", metrics["mcl_iterations"]],
        ["Total MCL iteration time", f"{metrics['total_mcl_time_seconds']:.3f}s"],
        ["First-genre purity", _pct(metrics["first_purity"])],
        ["All-genre purity", _pct(metrics["all_purity"])],
        ["Broad-genre purity", _pct(metrics["broad_purity"])],
        ["Broad-genre purity without singletons", _pct(metrics["broad_purity_no_singletons"])],
    ]
    parameter_rows = [[key, value] for key, value in params.items()]
    raw_vs_final_rows: list[list[Any]] = []
    if raw_metrics is not None:
        raw_vs_final_rows = [
            [
                "Raw MCL",
                raw_metrics["clusters"],
                raw_metrics["max_cluster"],
                _fmt(raw_metrics["median_cluster"]),
                _pct(raw_metrics["singleton_rate"]),
                _pct(raw_metrics["grouped_book_rate"]),
                _pct(raw_metrics["broad_purity_no_singletons"]),
                _fmt(raw_summary.get("objective_score"), 4),
            ],
            [
                "Merged thematic",
                metrics["clusters"],
                metrics["max_cluster"],
                _fmt(metrics["median_cluster"]),
                _pct(metrics["singleton_rate"]),
                _pct(metrics["grouped_book_rate"]),
                _pct(metrics["broad_purity_no_singletons"]),
                _fmt(summary.get("objective_score"), 4),
            ],
        ]
    merge_rows = [[key, value] for key, value in merge_metadata.items()]
    comparison_table_rows = [
        [
            row["name"],
            row.get("sample", row.get("books", "n/a")),
            row.get("k", "n/a"),
            row.get("inflation", row.get("inflation_power", "n/a")),
            row.get("min_similarity", "n/a"),
            row["clusters"],
            _pct(row["singleton_rate"]),
            _pct(row["grouped_book_rate"]),
            row["max_cluster"],
            _pct(row["broad_purity_no_singletons"]),
        ]
        for row in comparison_rows
    ]
    cluster_rows = _top_cluster_rows(assignments, details, top_n=10)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md_lines = [
        "# MCL Book Clustering Report",
        "",
        f"Generated: `{generated_at}`",
        "",
        "## Executive Summary",
        "",
        "The first run over-fragmented the graph: high inflation and a sparse top-k graph produced many singleton clusters. The tuned run uses lower inflation, a wider top-k neighborhood, a slightly lower cosine cutoff, and gentler pruning. This produces more interpretable non-singleton clusters while avoiding the giant-cluster collapse seen with overly low inflation.",
        "",
        _markdown_table(["Metric", "Value"], metric_rows),
        "",
        "## Tuned Parameters",
        "",
        _markdown_table(["Parameter", "Value"], parameter_rows),
        "",
    ]
    if raw_vs_final_rows:
        md_lines.extend(
            [
                "## Raw MCL vs Merged Clusters",
                "",
                _markdown_table(
                    ["Output", "Clusters", "Largest", "Median", "Singletons", "Grouped", "Broad Purity No Singletons", "Objective"],
                    raw_vs_final_rows,
                ),
                "",
            ]
        )
    if merge_rows:
        md_lines.extend(["## Merge Settings", "", _markdown_table(["Setting", "Value"], merge_rows), ""])

    md_lines.extend(
        [
        "## Parameter Comparison",
        "",
        _markdown_table(
            ["Run", "Books", "k", "Inflation", "Min Sim", "Clusters", "Singletons", "Grouped", "Largest", "Broad Purity No Singletons"],
            comparison_table_rows,
        ),
        "",
        ]
    )
    if tuning_plot is not None:
        md_lines.extend([f"![Tuning comparison]({_relpath(tuning_plot, report_path)})", ""])

    md_lines.extend(
        [
            "## Graphics",
            "",
            f"![Cluster size distribution]({_relpath(cluster_size_plot, report_path)})",
            "",
            f"![Top cluster sizes]({_relpath(top_cluster_plot, report_path)})",
            "",
            f"![Broad genre distribution]({_relpath(broad_genre_plot, report_path)})",
            "",
            f"![Runtime per iteration]({_relpath(runtime_plot, report_path)})",
            "",
            f"![Nonzeros per iteration]({_relpath(nonzeros_plot, report_path)})",
            "",
        ]
    )
    if tfidf_plot.exists():
        md_lines.extend([f"![TF-IDF 2D projection]({_relpath(tfidf_plot, report_path)})", ""])

    md_lines.extend(
        [
            "## Largest Clusters",
            "",
            _markdown_table(["Cluster", "Size", "Top Broad Genres", "Sample Titles"], cluster_rows),
            "",
            "## Interpretation",
            "",
            "Genre purity is reported three ways because CMU metadata is multi-label and unevenly ordered. The broad-genre, no-singletons score is the fairest quick diagnostic for this prototype: it ignores trivial singleton purity and gives credit when a cluster is coherent at a family level such as Speculative, Mystery/Thriller, or Children/YA.",
            "",
            "This remains a TF-IDF baseline. It is useful for CPU timing, graph construction behavior, and interpretable nearest-neighbor clusters, but it will miss semantic similarity when summaries use different vocabulary.",
            "",
        ]
    )

    markdown_path = report_path / "mcl_report.md"
    markdown_path.write_text("\n".join(md_lines), encoding="utf-8")

    image_tags = []
    for title, image_path in (
        ("Tuning comparison", tuning_plot),
        ("Cluster size distribution", cluster_size_plot),
        ("Top cluster sizes", top_cluster_plot),
        ("Broad genre distribution", broad_genre_plot),
        ("Runtime per iteration", runtime_plot),
        ("Nonzeros per iteration", nonzeros_plot),
        ("TF-IDF 2D projection", tfidf_plot if tfidf_plot.exists() else None),
    ):
        if image_path is not None and Path(image_path).exists():
            image_tags.append(
                f"<figure><img src='{html.escape(_relpath(Path(image_path), report_path))}' alt='{html.escape(title)}'><figcaption>{html.escape(title)}</figcaption></figure>"
            )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>MCL Book Clustering Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; line-height: 1.5; margin: 2rem auto; max-width: 1180px; color: #222; }}
    h1, h2 {{ color: #1f3b57; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 1.5rem; }}
    th, td {{ border: 1px solid #ddd; padding: 0.45rem 0.55rem; vertical-align: top; }}
    th {{ background: #eef3f8; text-align: left; }}
    figure {{ margin: 1.5rem 0; }}
    img {{ max-width: 100%; border: 1px solid #ddd; }}
    figcaption {{ font-size: 0.9rem; color: #555; }}
    .note {{ background: #f8fafc; border-left: 4px solid #4c78a8; padding: 0.8rem 1rem; }}
  </style>
</head>
<body>
  <h1>MCL Book Clustering Report</h1>
  <p><strong>Generated:</strong> {html.escape(generated_at)}</p>
  <h2>Executive Summary</h2>
  <p class="note">The first run over-fragmented the graph. The tuned run lowers inflation, widens the top-k neighborhood, lowers the cosine cutoff, and prunes more gently, producing more useful clusters without giant-cluster collapse.</p>
  {_html_table(["Metric", "Value"], metric_rows)}
  <h2>Tuned Parameters</h2>
  {_html_table(["Parameter", "Value"], parameter_rows)}
  {f'<h2>Raw MCL vs Merged Clusters</h2>{_html_table(["Output", "Clusters", "Largest", "Median", "Singletons", "Grouped", "Broad Purity No Singletons", "Objective"], raw_vs_final_rows)}' if raw_vs_final_rows else ''}
  {f'<h2>Merge Settings</h2>{_html_table(["Setting", "Value"], merge_rows)}' if merge_rows else ''}
  <h2>Parameter Comparison</h2>
  {_html_table(["Run", "Books", "k", "Inflation", "Min Sim", "Clusters", "Singletons", "Grouped", "Largest", "Broad Purity No Singletons"], comparison_table_rows)}
  <h2>Graphics</h2>
  {''.join(image_tags)}
  <h2>Largest Clusters</h2>
  {_html_table(["Cluster", "Size", "Top Broad Genres", "Sample Titles"], cluster_rows)}
  <h2>Interpretation</h2>
  <p>Genre purity is reported multiple ways because CMU metadata is multi-label and unevenly ordered. The broad-genre, no-singletons score is the fairest quick diagnostic for this prototype.</p>
  <p>This remains a TF-IDF baseline. It is useful for CPU timing, graph construction behavior, and interpretable nearest-neighbor clusters, but it will miss semantic similarity when summaries use different vocabulary.</p>
</body>
</html>
"""
    html_path = report_path / "mcl_report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {"markdown": str(markdown_path), "html": str(html_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown and HTML reports for MCL results")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--report-dir", default="results/reports")
    parser.add_argument("--comparison-dir", action="append", default=[])
    args = parser.parse_args()

    outputs = generate_report(
        results_dir=args.results_dir,
        report_dir=args.report_dir,
        comparison_dirs=args.comparison_dir,
    )
    print(f"Saved Markdown report: {outputs['markdown']}")
    print(f"Saved HTML report: {outputs['html']}")


if __name__ == "__main__":
    main()
