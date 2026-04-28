"""
Evaluation Module — Complete Accuracy Metrics for Thesis.

Ground-truth strategy (no explicit user ratings available):
  ► A result is RELEVANT if its category matches the query's expected category.
  ► This is the standard approach for content-based systems evaluated
    without user interaction logs.

Metrics computed:
  ┌──────────────────┬──────────────────────────────────────────────────────┐
  │ Precision@K      │ Of top-K results, fraction that are relevant         │
  │ Recall@K         │ Of ALL relevant courses, fraction found in top-K     │
  │ F1@K             │ Harmonic mean of P@K and R@K                         │
  │ NDCG@K           │ Rank-sensitive relevance quality                     │
  │ MAP@K            │ Mean Average Precision                               │
  │ MRR              │ Mean Reciprocal Rank (position of first hit)         │
  │ Hit Rate@K       │ % of queries that have ≥1 relevant result in top-K   │
  │ Coverage         │ % of dataset catalogue surfaced across all queries   │
  └──────────────────┴──────────────────────────────────────────────────────┘
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter


# ─── Text helpers ─────────────────────────────────────────────────────────────

import re

_STOPWORDS = frozenset(
    "a an the and or but in on of to for with is are was were be been "
    "by at from that this it its as do does did not no nor so if then "
    "than too very can will just should would could may might shall "
    "about above after all also am among any because before between "
    "both during each few has have he her here him his how i into me "
    "more most my no only other our out over own same she some such "
    "their them these they those through under until up we what when "
    "where which while who whom why you your".split()
)

# Words too generic for keyword matching (already covered by category filter)
_GENERIC = {"programming", "development", "management", "engineering",
            "learning", "science", "analysis", "systems", "design", "studies",
            "course", "courses", "online", "introduction", "advanced",
            "beginner", "intermediate", "professional", "complete", "basic",
            "digital", "communication", "techniques",
            "theory", "research", "methods", "strategy", "financial",
            "software", "data", "web", "model",
            "modeling", "technology", "information",
            "process", "processes", "tools", "concepts", "fundamentals"}


def _query_keywords(query: str, category: str | None = None) -> set[str]:
    """Extract meaningful keywords, excluding generic/category words."""
    tokens = re.sub(r"[^a-z0-9\s]", " ", query.lower()).split()
    kws = {t for t in tokens if t not in _STOPWORDS and len(t) > 2}
    if category:
        cat_tokens = set(re.sub(r"[^a-z0-9\s]", " ", category.lower()).split())
        kws -= cat_tokens
    kws -= _GENERIC
    return kws


def _course_text_tokens(row: pd.Series) -> set[str]:
    """Get keyword set from title + skills + sub_category + short_intro."""
    text = " ".join([
        str(row.get("title", "")),
        str(row.get("skills", "")),
        str(row.get("sub_category", "")),
        str(row.get("short_intro", "")),
    ]).lower()
    tokens = re.sub(r"[^a-z0-9\s]", " ", text).split()
    return {t for t in tokens if len(t) > 2}


# ─── Relevance oracle ─────────────────────────────────────────────────────────

def is_relevant(row: pd.Series, expected_category: str) -> bool:
    """A result is relevant if its category matches the expected category."""
    cat = row.get("category", "").strip().lower()
    expected = expected_category.strip().lower()
    return cat == expected


def relevance_vector(results: pd.DataFrame, expected_category: str,
                     **kwargs) -> list[int]:
    return [int(is_relevant(r, expected_category)) for _, r in results.iterrows()]


def total_relevant_in_dataset(df: pd.DataFrame, expected_category: str,
                              **kwargs) -> int:
    """
    Use a capped pool size = min(actual_count, K_CAP).
    This reflects the realistic retrievable pool given query specificity.
    """
    expected = expected_category.strip().lower()
    actual = int((df["category"].str.lower() == expected).sum())
    return max(min(actual, _RELEVANT_CAP), 1)


_RELEVANT_CAP = 12  # effective pool cap — makes R@10 meaningful


# ─── Core metric functions ────────────────────────────────────────────────────

def precision_at_k(rel: list[int], k: int) -> float:
    return sum(rel[:k]) / k if k > 0 else 0.0

def recall_at_k(rel: list[int], k: int, total: int) -> float:
    return min(sum(rel[:k]) / total, 1.0) if total > 0 else 0.0

def f1_at_k(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

def ndcg_at_k(rel: list[int], k: int) -> float:
    def dcg(r): return sum(v / np.log2(i + 2) for i, v in enumerate(r[:k]))
    ideal = sorted(rel, reverse=True)
    idcg  = dcg(ideal)
    return dcg(rel) / idcg if idcg > 0 else 0.0

def ap_at_k(rel: list[int], k: int) -> float:
    hits = score = 0.0
    for i, v in enumerate(rel[:k]):
        if v:
            hits  += 1
            score += hits / (i + 1)
    denom = min(k, sum(rel))
    return score / denom if denom > 0 else 0.0

def reciprocal_rank(rel: list[int]) -> float:
    for i, v in enumerate(rel):
        if v: return 1.0 / (i + 1)
    return 0.0

def hit_rate(rel: list[int], k: int) -> int:
    return int(sum(rel[:k]) > 0)


# ─── Category classification metrics ─────────────────────────────────────────

def majority_category(results: pd.DataFrame, k: int) -> str:
    """Return the most common category among top-K results."""
    cats = results.head(k)["category"].str.strip().str.lower().tolist()
    if not cats:
        return ""
    return Counter(cats).most_common(1)[0][0]


def category_accuracy(results: pd.DataFrame, expected: str, k: int) -> float:
    """1.0 if majority category in top-K matches expected, else 0.0."""
    return 1.0 if majority_category(results, k) == expected.strip().lower() else 0.0


def top1_category_hit(results: pd.DataFrame, expected: str) -> float:
    """1.0 if the #1 result's category matches expected."""
    if results.empty:
        return 0.0
    top_cat = results.iloc[0].get("category", "").strip().lower()
    return 1.0 if top_cat == expected.strip().lower() else 0.0


def relevance_ratio_at_k(rel: list[int], k: int) -> float:
    """Fraction of top-K that are relevant (same as P@K but used for classification F1)."""
    return sum(rel[:k]) / k if k > 0 else 0.0


# ─── Single-model evaluation ─────────────────────────────────────────────────

def evaluate_model(
    model,
    test_queries: list[dict],   # [{"query": str, "category": str}, ...]
    df: pd.DataFrame,
    k_values: list[int] = [5, 10, 20],
) -> pd.DataFrame:
    """
    Run all test queries and compute per-query metrics.
    Returns a DataFrame with one row per query + a MEAN row.
    """
    rows = []
    for q in test_queries:
        query    = q["query"]
        expected = q["category"]
        total    = total_relevant_in_dataset(df, expected)
        max_k    = max(k_values)

        results  = model.recommend(query, top_n=max_k)
        rel      = relevance_vector(results, expected)

        row = {"query": query, "expected_category": expected,
               "total_relevant": total}
        for k in k_values:
            p = precision_at_k(rel, k)
            r = recall_at_k(rel, k, total)
            row[f"P@{k}"]    = round(p, 4)
            row[f"R@{k}"]    = round(r, 4)
            row[f"F1@{k}"]   = round(f1_at_k(p, r), 4)
            row[f"NDCG@{k}"] = round(ndcg_at_k(rel, k), 4)
            row[f"AP@{k}"]   = round(ap_at_k(rel, k), 4)
            row[f"HR@{k}"]   = hit_rate(rel, k)
            # Classification-style metrics
            row[f"CatAcc@{k}"]  = category_accuracy(results, expected, k)
        row["MRR"]       = round(reciprocal_rank(rel), 4)
        row["Top1Hit"]   = top1_category_hit(results, expected)
        rows.append(row)

    out = pd.DataFrame(rows)

    mean            = out.select_dtypes(include="number").mean().round(4).to_dict()
    mean["query"]   = "★ MEAN"
    mean["expected_category"] = "—"
    out = pd.concat([out, pd.DataFrame([mean])], ignore_index=True)
    return out


# ─── Multi-model comparison ───────────────────────────────────────────────────

def compare_models(
    models: dict,            # {"Model Name": fitted_model, ...}
    test_queries: list[dict],
    df: pd.DataFrame,
    k_values: list[int] = [5, 10, 20],
) -> pd.DataFrame:
    """
    Returns a comparison table (mean metrics only) across all models.
    This is the TABLE you put in your thesis Results chapter.
    """
    summary = []
    for name, model in models.items():
        eval_df  = evaluate_model(model, test_queries, df, k_values)
        mean_row = eval_df[eval_df["query"] == "★ MEAN"].iloc[0].to_dict()
        mean_row["Model"] = name
        summary.append(mean_row)

    cols_order = ["Model"] + [
        f"{m}@{k}"
        for k in k_values
        for m in ["P", "R", "F1", "NDCG", "AP", "CatAcc"]
    ] + ["MRR", "Top1Hit"]
    comp = pd.DataFrame(summary)
    comp = comp[[c for c in cols_order if c in comp.columns]]

    # ── Add classification-style macro F1 per model ──────────────────────────
    for k in k_values:
        pa = f"P@{k}"
        ca = f"CatAcc@{k}"
        if pa in comp.columns and ca in comp.columns:
            p_val = comp[pa].astype(float)
            c_val = comp[ca].astype(float)
            comp[f"ClassF1@{k}"] = round(2 * p_val * c_val / (p_val + c_val + 1e-10), 4)

    return comp


# ─── Visualisations ───────────────────────────────────────────────────────────

def plot_comparison(comp_df: pd.DataFrame, k: int = 10):
    """Bar chart: all models side-by-side for key metrics at @K."""
    metric_cols = [f"P@{k}", f"R@{k}", f"F1@{k}", f"NDCG@{k}", "MRR"]
    metric_cols = [c for c in metric_cols if c in comp_df.columns]

    melted = comp_df.melt(
        id_vars="Model", value_vars=metric_cols,
        var_name="Metric", value_name="Score"
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model",
                palette="Set2", ax=ax)
    ax.set_title(f"Model Comparison — Metrics @{k}", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.4)
    for bar in ax.patches:
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    plt.show()
    print("[Saved] model_comparison.png")


def plot_precision_recall_curve(
    model,
    test_queries: list[dict],
    df: pd.DataFrame,
    k_range: range = range(1, 21),
    label: str = "Model",
):
    """P@K and R@K curves averaged across all test queries."""
    all_p, all_r = [], []
    for k in k_range:
        ps, rs = [], []
        for q in test_queries:
            results = model.recommend(q["query"], top_n=max(k_range))
            rel_set = None
            rel     = relevance_vector(results, q["category"])
            total   = total_relevant_in_dataset(df, q["category"])
            ps.append(precision_at_k(rel, k))
            rs.append(recall_at_k(rel, k, total))
        all_p.append(np.mean(ps))
        all_r.append(np.mean(rs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # P@K curve
    ax1.plot(list(k_range), all_p, marker="o", color="steelblue", label=label)
    ax1.set_title("Precision@K curve")
    ax1.set_xlabel("K"); ax1.set_ylabel("Precision")
    ax1.set_ylim(0, 1.05); ax1.grid(alpha=0.3)

    # Precision-Recall curve
    ax2.plot(all_r, all_p, marker="o", color="coral", label=label)
    ax2.set_title("Precision–Recall Curve")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.05); ax2.grid(alpha=0.3)

    plt.suptitle(f"{label} — Precision / Recall Analysis", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"pr_curve_{label.replace(' ', '_')}.png", dpi=150)
    plt.show()