"""Evaluation and qualitative inspection helpers for MCL clusters."""

from __future__ import annotations

import ast
import json
from collections import Counter
from typing import Any, Iterable

import numpy as np
import pandas as pd


BROAD_GENRE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Speculative",
        (
            "science fiction",
            "sci-fi",
            "fantasy",
            "speculative",
            "dystopia",
            "utopian",
            "alternate history",
            "steampunk",
            "cyberpunk",
            "space opera",
            "time travel",
            "supernatural",
        ),
    ),
    ("Horror", ("horror", "ghost", "vampire", "werewolf", "zombie", "gothic")),
    (
        "Mystery/Thriller",
        (
            "mystery",
            "thriller",
            "suspense",
            "crime",
            "detective",
            "spy",
            "noir",
            "legal thriller",
            "police procedural",
        ),
    ),
    ("Romance", ("romance", "love story", "regency")),
    (
        "Children/YA",
        ("children", "young adult", "juvenile", "picture book", "school story"),
    ),
    (
        "Historical/War",
        ("historical", "war", "western", "naval", "military", "civil war"),
    ),
    ("Comedy/Satire", ("comedy", "humor", "humour", "satire", "comic")),
    ("Adventure", ("adventure", "action", "survival", "quest", "sea story")),
    (
        "Literary/Drama",
        (
            "literary",
            "fiction",
            "novel",
            "novella",
            "short story",
            "drama",
            "family saga",
            "bildungsroman",
            "tragedy",
            "epistolary",
        ),
    ),
    (
        "Nonfiction",
        (
            "non-fiction",
            "nonfiction",
            "biography",
            "autobiography",
            "memoir",
            "history",
            "popular science",
            "essay",
            "travel literature",
            "self-help",
        ),
    ),
    ("Religion/Myth", ("religion", "christian", "myth", "mythology", "fable", "fairy tale")),
    ("Poetry/Play", ("poetry", "poem", "play", "theatre", "theater")),
)


def cluster_size_summary(clusters: Iterable[Iterable[int]]) -> dict[str, float | int]:
    sizes = [len(list(cluster)) for cluster in clusters]
    if not sizes:
        return {
            "number_of_clusters": 0,
            "minimum_cluster_size": 0,
            "maximum_cluster_size": 0,
            "mean_cluster_size": 0.0,
            "median_cluster_size": 0.0,
            "number_of_singleton_clusters": 0,
        }

    return {
        "number_of_clusters": len(sizes),
        "minimum_cluster_size": int(min(sizes)),
        "maximum_cluster_size": int(max(sizes)),
        "mean_cluster_size": float(np.mean(sizes)),
        "median_cluster_size": float(np.median(sizes)),
        "number_of_singleton_clusters": int(sum(size == 1 for size in sizes)),
    }


def _range_score(value: float, low: float, high: float) -> float:
    if low <= value <= high:
        return 1.0
    if value < low:
        return max(0.0, value / low) if low > 0 else 0.0
    return max(0.0, high / value) if value > 0 else 0.0


def genre_list(value: Any) -> list[str]:
    """Parse a genre cell into a list of genre strings."""

    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, dict):
        return [str(item).strip() for item in value.values() if str(item).strip()]
    if isinstance(value, (list, tuple, set)):
        labels = []
        for item in value:
            text = str(item).strip()
            if text:
                labels.append(text)
        return labels

    text = str(value).strip()
    if not text:
        return []

    parsed: Any | None = None
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            break
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            parsed = None

    if parsed is not None and parsed is not value:
        return genre_list(parsed)
    return [text]


def broad_genre(genre: str) -> str:
    """Map a CMU genre label to a broader report-friendly genre family."""

    normalized = genre.strip().lower()
    if not normalized:
        return "Unknown"

    for family, keywords in BROAD_GENRE_KEYWORDS:
        if any(keyword in normalized for keyword in keywords):
            return family
    return "Other"


def _genre_labels(value: Any, broad: bool) -> list[str]:
    labels = genre_list(value)
    if broad:
        labels = [broad_genre(label) for label in labels]
    return sorted(set(label for label in labels if label and label != "Unknown"))


def _first_genre(value: Any) -> str | None:
    labels = genre_list(value)
    return labels[0] if labels else None


def genre_purity(
    clusters: list[list[int]],
    genres: Iterable[Any],
    strategy: str = "first",
    broad: bool = False,
    exclude_singletons: bool = False,
) -> float:
    """Compute cluster purity against raw or broad genre labels.

    `strategy="first"` is deterministic and comparable to the first prototype.
    `strategy="all"` uses every listed genre for a book, which is more useful
    for CMU metadata because many books are multi-label.
    """

    if strategy not in {"first", "all"}:
        raise ValueError("strategy must be either 'first' or 'all'")

    genre_values = list(genres)
    majority_total = 0
    labeled_total = 0

    for cluster in clusters:
        if exclude_singletons and len(cluster) <= 1:
            continue

        label_sets = []
        for index in cluster:
            if not 0 <= index < len(genre_values):
                continue
            labels = _genre_labels(genre_values[index], broad=broad)
            if strategy == "first":
                labels = labels[:1]
            if labels:
                label_sets.append(set(labels))

        if not label_sets:
            continue
        counts: Counter[str] = Counter()
        for labels in label_sets:
            counts.update(labels)
        majority_total += counts.most_common(1)[0][1]
        labeled_total += len(label_sets)

    if labeled_total == 0:
        return 0.0
    return majority_total / labeled_total


def genre_coverage(genres: Iterable[Any]) -> float:
    values = list(genres)
    if not values:
        return 0.0
    return sum(1 for value in values if genre_list(value)) / len(values)


def mcl_objective_score(
    summary: dict[str, Any],
    target_cluster_count_range: tuple[int, int] = (60, 220),
    target_median_cluster_size: float = 5.0,
    max_cluster_fraction_cap: float = 0.12,
) -> float:
    """Score a clustering result for this 1000-book prototype.

    The score intentionally balances genre coherence with usable cluster sizes.
    Raw purity alone is not used because singleton-heavy outputs look falsely
    good under purity metrics.
    """

    n_books = max(1, int(summary.get("n_books", 0) or 0))
    n_clusters = float(summary.get("number_of_clusters", 0) or 0)
    singleton_rate = float(summary.get("singleton_rate", 0.0) or 0.0)
    grouped_rate = float(summary.get("grouped_book_rate", 1.0 - singleton_rate) or 0.0)
    broad_purity = float(summary.get("broad_genre_purity_no_singletons", 0.0) or 0.0)
    all_purity = float(summary.get("all_genre_purity_no_singletons", 0.0) or 0.0)
    median_size = float(summary.get("median_cluster_size", 0.0) or 0.0)
    max_cluster_fraction = float(summary.get("maximum_cluster_size", 0) or 0) / n_books

    cluster_count_score = _range_score(n_clusters, *target_cluster_count_range)
    median_size_score = min(1.0, median_size / target_median_cluster_size)
    giant_penalty = max(0.0, (max_cluster_fraction - max_cluster_fraction_cap) / (1.0 - max_cluster_fraction_cap))

    score = (
        0.30 * grouped_rate
        + 0.25 * broad_purity
        + 0.15 * all_purity
        + 0.20 * cluster_count_score
        + 0.10 * median_size_score
        - 0.35 * giant_penalty
        - 0.10 * singleton_rate
    )
    return float(max(0.0, min(1.0, score)))


def cluster_quality_summary(clusters: list[list[int]], genres: Iterable[Any]) -> dict[str, float | int]:
    summary = cluster_size_summary(clusters)
    n_books = int(sum(len(cluster) for cluster in clusters))
    singleton_count = int(summary["number_of_singleton_clusters"])
    genre_values = list(genres)
    summary.update(
        {
            "n_books": n_books,
            "singleton_rate": float(singleton_count / n_books) if n_books else 0.0,
            "grouped_book_rate": float(1.0 - singleton_count / n_books) if n_books else 0.0,
            "genre_coverage": float(genre_coverage(genre_values)),
            "genre_purity": float(genre_purity(clusters, genre_values)),
            "first_genre_purity": float(genre_purity(clusters, genre_values, strategy="first")),
            "first_genre_purity_no_singletons": float(
                genre_purity(clusters, genre_values, strategy="first", exclude_singletons=True)
            ),
            "all_genre_purity": float(genre_purity(clusters, genre_values, strategy="all")),
            "all_genre_purity_no_singletons": float(
                genre_purity(clusters, genre_values, strategy="all", exclude_singletons=True)
            ),
            "broad_genre_purity": float(genre_purity(clusters, genre_values, strategy="all", broad=True)),
            "broad_genre_purity_no_singletons": float(
                genre_purity(clusters, genre_values, strategy="all", broad=True, exclude_singletons=True)
            ),
        }
    )
    summary["objective_score"] = float(mcl_objective_score(summary))
    return summary


def top_genres_for_cluster(
    genres: Iterable[Any],
    indices: Iterable[int],
    broad: bool = False,
    top_n: int = 5,
) -> list[tuple[str, int]]:
    genre_values = list(genres)
    counts: Counter[str] = Counter()
    for index in indices:
        if 0 <= index < len(genre_values):
            counts.update(_genre_labels(genre_values[index], broad=broad))
    return counts.most_common(top_n)


def cluster_details(df: pd.DataFrame, clusters: list[list[int]], top_n: int = 5) -> list[dict[str, Any]]:
    """Return compact per-cluster records for reports and CSV output."""

    genre_values = df["genres"].tolist() if "genres" in df.columns else [[] for _ in range(len(df))]
    records: list[dict[str, Any]] = []
    for cluster_id, cluster in enumerate(clusters):
        titles = [str(df.iloc[index].get("title", "untitled")) for index in cluster[:top_n] if index < len(df)]
        records.append(
            {
                "cluster_id": cluster_id,
                "cluster_size": len(cluster),
                "top_raw_genres": json.dumps(top_genres_for_cluster(genre_values, cluster, broad=False, top_n=top_n)),
                "top_broad_genres": json.dumps(top_genres_for_cluster(genre_values, cluster, broad=True, top_n=top_n)),
                "sample_titles": json.dumps(titles, ensure_ascii=False),
            }
        )
    return records


def _most_common_genre(df: pd.DataFrame, cluster: list[int]) -> str:
    if "genres" not in df.columns:
        return "unknown"
    labels = [_first_genre(df.iloc[index]["genres"]) for index in cluster if index < len(df)]
    labels = [label for label in labels if label]
    if not labels:
        return "unknown"
    return Counter(labels).most_common(1)[0][0]


def print_cluster_examples(
    df: pd.DataFrame,
    clusters: list[list[int]],
    top_n_clusters: int = 10,
    books_per_cluster: int = 8,
) -> None:
    """Print representative titles and summary snippets for large clusters."""

    sorted_clusters = sorted(clusters, key=len, reverse=True)[:top_n_clusters]
    for cluster_id, cluster in enumerate(sorted_clusters):
        print("=" * 80)
        print(f"cluster_id: {cluster_id}")
        print(f"cluster_size: {len(cluster)}")
        print(f"most_common_genre: {_most_common_genre(df, cluster)}")
        print("books:")
        for index in cluster[:books_per_cluster]:
            row = df.iloc[index]
            title = row.get("title", "untitled")
            author = row.get("author", "")
            summary = str(row.get("summary", ""))[:240].replace("\n", " ")
            print(f"- {title} ({author})")
            print(f"  {summary}...")
