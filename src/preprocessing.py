"""
Preprocessing pipeline tailored to khaledatef1/online-courses dataset.

Expected CSV columns (exact names from Kaggle):
    Title, Short Intro, Category, Sub-Category, Skills, Rating, Number of viewers
"""

import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOPWORDS  = set(stopwords.words("english"))


def _simple_lemmatize(word: str) -> str:
    """Suffix-stripping lemmatizer (no WordNet download needed)."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ses") or word.endswith("xes") or word.endswith("zes"):
        return word[:-2]
    if word.endswith("tion") or word.endswith("sion"):
        return word                          # keep: classification, regression
    if word.endswith("ness") and len(word) > 5:
        return word[:-4]
    if word.endswith("ment") and len(word) > 5:
        return word[:-4]
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    if word.endswith("ly") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load and normalise the Kaggle 'online-courses' CSV.

    Returns a clean DataFrame with standardised column names:
        title | short_intro | category | sub_category | skills | rating | num_viewers
    """
    df = pd.read_csv(filepath, encoding="utf-8", on_bad_lines="skip")

    # ── Normalise column names ──────────────────────────────────────────────
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )

    # ── Rename to our standard names ────────────────────────────────────────
    rename = {
        "title":             "title",
        "course_title":      "title",
        "short_intro":       "short_intro",
        "description":       "short_intro",
        "category":          "category",
        "sub_category":      "sub_category",
        "sub-category":      "sub_category",
        "skills":            "skills",
        "course_skills":     "skills",
        "rating":            "rating",
        "course_rating":     "rating",
        "number_of_viewers": "num_viewers",
        "viewers":           "num_viewers",
        "enrolled":          "num_viewers",
        "students":          "num_viewers",
    }
    df = df.rename(columns={c: rename[c] for c in df.columns if c in rename})

    # ── Remove duplicate columns (keep first) ───────────────────────────────
    df = df.loc[:, ~df.columns.duplicated()]

    # ── Ensure all columns exist ─────────────────────────────────────────────
    for col in ["title", "short_intro", "category", "sub_category", "skills"]:
        if col not in df.columns:
            df[col] = ""

    # ── Type coercion ─────────────────────────────────────────────────────────
    text_cols = ["title", "short_intro", "category", "sub_category", "skills"]
    for c in text_cols:
        df[c] = df[c].fillna("").astype(str).str.strip()

    df["rating"] = (
        pd.to_numeric(df.get("rating", pd.Series()), errors="coerce")
        .fillna(0.0)
    )
    if "num_viewers" in df.columns:
        df["num_viewers"] = (
            df["num_viewers"]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.extract(r"(\d+\.?\d*)")[0]
            .astype(float)
            .fillna(0)
            .astype(int)
        )
    else:
        df["num_viewers"] = 0

    # ── Drop duplicates ───────────────────────────────────────────────────────
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    print(f"[Dataset] Loaded {len(df):,} courses | "
          f"Categories: {df['category'].nunique()} | "
          f"Sub-categories: {df['sub_category'].nunique()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Lower → strip URLs/HTML/punctuation → tokenise → remove stopwords → lemmatise."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"<[^>]+>",          " ", text)   # HTML tags
    text = re.sub(r"[^a-z0-9\s]",      " ", text)   # special chars
    text = re.sub(r"\s+",              " ", text).strip()

    tokens = word_tokenize(text)
    tokens = [
        _simple_lemmatize(t)
        for t in tokens
        if t not in STOPWORDS and len(t) > 1
    ]
    return " ".join(tokens)


# ─────────────────────────────────────────────────────────────────────────────
def build_corpus(df: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    """
    Create a weighted text corpus from course fields.

    Weights (repetition factor):
        title        ×3  — most descriptive, highest boost
        skills       ×3  — keyword-rich, thesis-critical
        sub_category ×2  — fine-grained label
        category     ×2
        short_intro  ×2
    """
    if weights is None:
        weights = {
            "title":        4,
            "skills":       4,
            "sub_category": 3,
            "category":     2,
            "short_intro":  1,
        }

    corpus = []
    for _, row in df.iterrows():
        parts = []
        for col, rep in weights.items():
            cleaned = clean_text(row.get(col, ""))
            parts.extend([cleaned] * rep)
        corpus.append(" ".join(parts))

    return pd.Series(corpus, index=df.index)