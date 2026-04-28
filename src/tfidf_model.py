"""TF-IDF Content-Based Recommender."""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import clean_text, build_corpus


class TFIDFRecommender:

    def __init__(self, max_features: int = 25_000, ngram_range: tuple = (1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
            max_df=0.90,
            analyzer="word",
            norm="l2",
        )
        self.matrix  = None
        self.df      = None
        self.corpus  = None

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame) -> "TFIDFRecommender":
        self.df     = df.reset_index(drop=True)
        self.corpus = build_corpus(self.df)
        self.matrix = self.vectorizer.fit_transform(self.corpus)
        print(f"[TF-IDF] Matrix: {self.matrix.shape[0]:,} courses × "
              f"{self.matrix.shape[1]:,} features")
        return self

    # ── Query recommend ───────────────────────────────────────────────────────
    def recommend(
        self,
        query: str,
        top_n: int = 10,
        category_filter: str | None = None,
        subcategory_filter: str | None = None,
        min_rating: float = 0.0,
    ) -> pd.DataFrame:
        q_vec  = self.vectorizer.transform([clean_text(query)])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        return self._rank(scores, top_n, category_filter, subcategory_filter,
                          min_rating, score_col="tfidf_score")

    # ── Course-to-course ──────────────────────────────────────────────────────
    def get_similar_courses(self, course_title: str, top_n: int = 10) -> pd.DataFrame:
        idx    = self._find_index(course_title)
        scores = cosine_similarity(self.matrix[idx], self.matrix).flatten()
        scores[idx] = -1
        return self._rank(scores, top_n, score_col="tfidf_score")

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _rank(self, scores, top_n, cat=None, subcat=None,
              min_rating=0.0, score_col="score") -> pd.DataFrame:
        mask = np.ones(len(self.df), dtype=bool)
        if cat:
            mask &= self.df["category"].str.lower() == cat.lower()
        if subcat:
            mask &= self.df["sub_category"].str.lower() == subcat.lower()
        if min_rating > 0:
            mask &= self.df["rating"] >= min_rating

        filtered = np.where(mask, scores, -1)
        idx      = np.argsort(filtered)[::-1][:top_n]

        out = self.df.iloc[idx][
            ["title", "short_intro", "category", "sub_category",
             "skills", "rating", "num_viewers"]
        ].copy()
        out[score_col] = filtered[idx].round(4)
        out.insert(0, "rank", range(1, len(out) + 1))
        return out.reset_index(drop=True)

    def _find_index(self, title: str) -> int:
        m = self.df[self.df["title"].str.lower() == title.lower()]
        if m.empty:
            m = self.df[self.df["title"].str.lower().str.contains(
                title.lower(), na=False)]
        if m.empty:
            raise ValueError(f"'{title}' not found.")
        return m.index[0]