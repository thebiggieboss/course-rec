"""Hybrid Recommender: weighted fusion of TF-IDF + Sentence-BERT + category prediction."""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict, Counter

from src.preprocessing  import clean_text
from src.tfidf_model    import TFIDFRecommender
from src.embedding_model import EmbeddingRecommender


def _minmax(a: np.ndarray) -> np.ndarray:
    lo, hi = a.min(), a.max()
    return np.zeros_like(a) if (hi - lo) < 1e-10 else (a - lo) / (hi - lo)


class HybridRecommender:
    """
    Late-fusion hybrid with category prediction, query expansion, and post-filtering.

    hybrid_score = α·tfidf + (1-α)·bert + β·rating + γ·category_match + δ·subcat_overlap
    """

    def __init__(self, tfidf_weight: float = 0.3,
                 rating_boost: float = 0.02,
                 category_boost: float = 0.08,
                 subcat_boost: float = 0.04,
                 cat_filter_threshold: float = 0.38):
        assert 0 <= tfidf_weight <= 1
        self.alpha  = tfidf_weight
        self.beta   = rating_boost
        self.gamma  = category_boost
        self.delta  = subcat_boost
        self.cat_filter_threshold = cat_filter_threshold
        self.tfidf  = TFIDFRecommender()
        self.embedder = EmbeddingRecommender()
        self.df     = None
        self._cat_centroids = None
        self._cat_keywords = {}  # category → top keywords for query expansion

    def fit(self, df: pd.DataFrame,
            cache: str | None = "cache_embeddings.npy") -> "HybridRecommender":
        self.df = df.reset_index(drop=True)
        self.tfidf.fit(self.df)
        self.embedder.fit(self.df, cache_path=cache)

        # ── Build category centroids from BERT embeddings ────────────────────
        self._cat_centroids = {}
        for cat in self.df["category"].unique():
            mask = self.df["category"] == cat
            embs = self.embedder.embeddings[mask]
            centroid = embs.mean(axis=0)
            centroid /= np.linalg.norm(centroid) + 1e-10
            self._cat_centroids[cat] = centroid

        # ── Build sub-category centroids ─────────────────────────────────────
        self._subcat_centroids = {}
        for sc in self.df["sub_category"].unique():
            if not sc.strip():
                continue
            mask = self.df["sub_category"] == sc
            if mask.sum() >= 3:
                embs = self.embedder.embeddings[mask]
                centroid = embs.mean(axis=0)
                centroid /= np.linalg.norm(centroid) + 1e-10
                self._subcat_centroids[sc] = centroid

        # ── Map sub-category → parent category ──────────────────────────────
        self._subcat_to_cat = (
            self.df.groupby("sub_category")["category"]
            .agg(lambda x: x.mode().iloc[0])
            .to_dict()
        )

        # ── Build category keyword profiles for query expansion ──────────────
        from sklearn.feature_extraction.text import TfidfVectorizer
        for cat in self.df["category"].unique():
            mask = self.df["category"] == cat
            cat_corpus = self.tfidf.corpus[mask].tolist()
            if len(cat_corpus) < 5:
                continue
            vec = TfidfVectorizer(max_features=500, max_df=0.95, min_df=2)
            try:
                mat = vec.fit_transform(cat_corpus)
                mean_tfidf = np.asarray(mat.mean(axis=0)).flatten()
                top_idx = mean_tfidf.argsort()[::-1][:15]
                features = vec.get_feature_names_out()
                self._cat_keywords[cat] = [features[i] for i in top_idx]
            except Exception:
                pass

        print(f"[Hybrid] {len(self._cat_centroids)} cat + "
              f"{len(self._subcat_centroids)} subcat centroids, "
              f"{len(self._cat_keywords)} cat keyword profiles")
        return self

    def _predict_category(self, query: str, top_k: int = 3) -> dict[str, float]:
        q_vec = self.embedder.model.encode([query], normalize_embeddings=True)

        cat_scores = defaultdict(float)
        for cat, centroid in self._cat_centroids.items():
            cat_scores[cat] = float(cosine_similarity(q_vec, centroid.reshape(1, -1)).flatten()[0])

        for sc, centroid in self._subcat_centroids.items():
            sim = float(cosine_similarity(q_vec, centroid.reshape(1, -1)).flatten()[0])
            parent = self._subcat_to_cat.get(sc, "")
            if parent:
                cat_scores[parent] = max(cat_scores.get(parent, 0),
                                         cat_scores.get(parent, 0) * 0.7 + sim * 0.3)

        sorted_cats = sorted(cat_scores.items(), key=lambda x: -x[1])[:top_k]
        total = sum(s for _, s in sorted_cats)
        return {c: s / total for c, s in sorted_cats} if total > 0 else {}

    def _expand_query(self, query: str, predicted_cat: str) -> str:
        """Append top category keywords to the query for better TF-IDF matching."""
        keywords = self._cat_keywords.get(predicted_cat, [])
        if not keywords:
            return query
        # Only add keywords not already in query
        q_lower = query.lower()
        extra = [kw for kw in keywords[:8] if kw not in q_lower]
        return query + " " + " ".join(extra[:5])

    def recommend(
        self,
        query: str,
        top_n: int = 10,
        category_filter: str | None = None,
        subcategory_filter: str | None = None,
        min_rating: float = 0.0,
    ) -> pd.DataFrame:
        # ── predict category ─────────────────────────────────────────────────
        cat_probs = self._predict_category(query, top_k=3)
        top_cat = max(cat_probs, key=cat_probs.get) if cat_probs else None
        top_cat_prob = cat_probs.get(top_cat, 0) if top_cat else 0

        # ── query expansion ──────────────────────────────────────────────────
        expanded_query = self._expand_query(query, top_cat) if top_cat else query

        # ── raw scores ────────────────────────────────────────────────────────
        tfidf_s = cosine_similarity(
            self.tfidf.vectorizer.transform([clean_text(expanded_query)]),
            self.tfidf.matrix
        ).flatten()
        bert_s = cosine_similarity(
            self.embedder.model.encode([query], normalize_embeddings=True),
            self.embedder.embeddings
        ).flatten()

        # ── category prediction boost ────────────────────────────────────────
        cat_boost = np.zeros(len(self.df))
        for cat, prob in cat_probs.items():
            mask = (self.df["category"] == cat).values
            cat_boost[mask] = prob

        # ── sub-category + skills keyword overlap ─────────────────────────────
        q_words = set(clean_text(query).split())
        subcat_bonus = np.array([
            len(q_words & set(clean_text(sc + " " + sk).split())) / max(len(q_words), 1)
            for sc, sk in zip(self.df["sub_category"], self.df["skills"])
        ])

        # ── rating normalised ────────────────────────────────────────────────
        rating_norm = _minmax(self.df["rating"].values.astype(float))

        # ── fuse all signals ─────────────────────────────────────────────────
        hybrid = (self.alpha * _minmax(tfidf_s)
                  + (1 - self.alpha) * _minmax(bert_s)
                  + self.beta * rating_norm
                  + self.gamma * cat_boost
                  + self.delta * subcat_bonus)

        # ── filters ───────────────────────────────────────────────────────────
        mask = np.ones(len(self.df), dtype=bool)
        if category_filter:
            mask &= self.df["category"].str.lower() == category_filter.lower()
        if subcategory_filter:
            mask &= self.df["sub_category"].str.lower() == subcategory_filter.lower()
        if min_rating > 0:
            mask &= self.df["rating"] >= min_rating

        # ── category post-filtering: if confident, restrict to top-2 cats ────
        if top_cat_prob >= self.cat_filter_threshold and not category_filter:
            top2_cats = sorted(cat_probs, key=cat_probs.get, reverse=True)[:2]
            cat_mask = self.df["category"].isin(top2_cats).values
            mask &= cat_mask

        filtered = np.where(mask, hybrid, -1)
        top_idx  = np.argsort(filtered)[::-1][:top_n]

        out = self.df.iloc[top_idx][
            ["title", "short_intro", "category", "sub_category",
             "skills", "rating", "num_viewers"]
        ].copy()
        out["tfidf_score"]   = _minmax(tfidf_s)[top_idx].round(4)
        out["bert_score"]    = _minmax(bert_s)[top_idx].round(4)
        out["hybrid_score"]  = filtered[top_idx].round(4)
        out.insert(0, "rank", range(1, len(out) + 1))
        return out.reset_index(drop=True)