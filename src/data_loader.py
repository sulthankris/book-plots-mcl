"""Utilities for loading and cleaning the CMU Book Summary Dataset."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_CLEANED_OUTPUT = Path("data/processed/books_clean.csv")


def parse_genres(raw_genres: Any) -> list[str]:
    """Parse CMU genre metadata into a list of genre names.

    The dataset usually stores genres as a JSON dictionary from Freebase IDs to
    names, but missing or malformed rows occur in practice.
    """

    if raw_genres is None:
        return []

    if isinstance(raw_genres, dict):
        return [str(value).strip() for value in raw_genres.values() if str(value).strip()]

    if isinstance(raw_genres, (list, tuple, set)):
        return [str(value).strip() for value in raw_genres if str(value).strip()]

    if pd.isna(raw_genres):
        return []

    text = str(raw_genres).strip()
    if not text:
        return []

    parsed: Any | None = None
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            break
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            parsed = None

    if isinstance(parsed, dict):
        return [str(value).strip() for value in parsed.values() if str(value).strip()]

    if isinstance(parsed, (list, tuple, set)):
        return [str(value).strip() for value in parsed if str(value).strip()]

    return [text]


def _clean_summary(summary: Any) -> str:
    if summary is None:
        return ""
    return re.sub(r"\s+", " ", str(summary)).strip()


def _word_count(text: str) -> int:
    return len(text.split())


def _iter_decoded_lines(path: Path):
    """Yield lines with per-line fallback for mixed UTF-8/CP-1252 text."""

    with path.open("rb") as handle:
        for raw_line in handle:
            for encoding in ("utf-8", "cp1252", "latin-1"):
                try:
                    yield raw_line.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                yield raw_line.decode("utf-8", errors="replace")


def _parse_line(line: str) -> dict[str, Any] | None:
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 7:
        return None

    if len(parts) > 7:
        parts = parts[:6] + ["\t".join(parts[6:])]

    book_id, _freebase_id, title, author, _publication_date, genres, summary = parts
    summary = _clean_summary(summary)

    return {
        "book_id": book_id.strip(),
        "title": title.strip(),
        "author": author.strip(),
        "genres": parse_genres(genres),
        "summary": summary,
        "summary_length": _word_count(summary),
    }


def load_cmu_books(
    path: str,
    min_summary_words: int = 100,
    output_path: str | Path | None = DEFAULT_CLEANED_OUTPUT,
) -> pd.DataFrame:
    """Load, clean, filter, and optionally save CMU book summaries.

    Args:
        path: Path to `booksummaries.txt`.
        min_summary_words: Minimum summary length measured in words.
        output_path: Optional CSV path for the cleaned dataset. Pass `None` to
            skip saving.

    Returns:
        DataFrame with `book_id`, `title`, `author`, `genres`, `summary`, and
        `summary_length` columns.
    """

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {input_path}")

    records: list[dict[str, Any]] = []
    for line in _iter_decoded_lines(input_path):
        record = _parse_line(line)
        if record is None:
            continue
        if not record["summary"]:
            continue
        if record["summary_length"] < min_summary_words:
            continue
        records.append(record)

    df = pd.DataFrame(
        records,
        columns=["book_id", "title", "author", "genres", "summary", "summary_length"],
    )

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_df = df.copy()
        save_df["genres"] = save_df["genres"].apply(json.dumps)
        save_df.to_csv(output, index=False)

    return df
