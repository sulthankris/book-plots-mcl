"""Text feature extraction for book summaries."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(
    summaries: list[str],
    max_features: int = 20000,
    min_df: int = 3,
    max_df: float = 0.8,
    ngram_range: tuple[int, int] = (1, 2),
):
    """Build L2-normalized TF-IDF features for plot summaries."""

    if not summaries:
        raise ValueError("At least one summary is required to build TF-IDF features")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        norm="l2",
        dtype=np.float32,
    )
    tfidf_matrix = vectorizer.fit_transform([summary or "" for summary in summaries])
    return tfidf_matrix, vectorizer
