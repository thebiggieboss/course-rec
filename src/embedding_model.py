"""Sentence-BERT Content-Based Recommender."""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import build_corpus


class EmbeddingRecommender:

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64):
        print(f"[BERT] Loading '{model_name}' …")
        self.model      = SentenceTransformer(model_name)
        self.model_name = model_name
        self.batch_size = batch_size
        self.embeddings = None
        self.df         = None

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame,
            cache_path: str | None = "cache_embeddings.npy") -> "EmbeddingRecommender":
        self.df     = df.reset_index(drop=True)
        corpus      = build_corpus(self.df).tolist()

        if cache_path and os.path.exists(cache_path):
            self.embeddings = np.load(cache_path)
            print(f"[BERT] Cache loaded: {self.embeddings.shape}")
        else:
            print(f"[BERT] Encoding {len(corpus):,} courses …")
            self.embeddings = self.model.encode(
                corpus,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            if cache_path:
                np.save(cache_path, self.embeddings)
                print(f"[BERT] Saved to {cache_path}")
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
        q_vec  = self.model.encode([query], normalize_embeddings=True)
        scores = cosine_similarity(q_vec, self.embeddings).flatten()
        return self._rank(scores, top_n, category_filter, subcategory_filter,
                          min_rating, score_col="bert_score")

    # ── Course-to-course ──────────────────────────────────────────────────────
    def get_similar_courses(self, course_title: str, top_n: int = 10) -> pd.DataFrame:
        idx    = self._find_index(course_title)
        scores = cosine_similarity(
            self.embeddings[idx:idx+1], self.embeddings).flatten()
        scores[idx] = -1
        return self._rank(scores, top_n, score_col="bert_score")

    # ── Helpers ───────────────────────────────────────────────────────────────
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