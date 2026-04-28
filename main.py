"""
Content-Based Course Recommendation System
Master's Thesis — Full Pipeline with Accuracy Evaluation

Dataset : https://www.kaggle.com/datasets/khaledatef1/online-courses/data
Run     : python main.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing   import load_dataset
from src.tfidf_model     import TFIDFRecommender
from src.embedding_model import EmbeddingRecommender
from src.hybrid_model    import HybridRecommender
from src.evaluation      import (
    evaluate_model, compare_models,
    plot_comparison, plot_precision_recall_curve,
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. LOAD DATASET
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n" + "="*60)
print("  CONTENT-BASED COURSE RECOMMENDATION SYSTEM")
print("="*60)

df = load_dataset("data/Online_Courses.csv")

# Quick EDA
print("\n[EDA] Top 10 categories:")
print(df["category"].value_counts().head(10).to_string())
print(f"\n[EDA] Rating stats:\n{df['rating'].describe().round(2)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. FIT ALL THREE MODELS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("\n[1/3] Fitting TF-IDF …")
tfidf = TFIDFRecommender(max_features=25_000, ngram_range=(1, 2))
tfidf.fit(df)

print("\n[2/3] Fitting Sentence-BERT …")
bert = EmbeddingRecommender(model_name="all-MiniLM-L6-v2")
bert.fit(df, cache_path="cache_embeddings.npy")

print("\n[3/3] Fitting Hybrid (α=0.20 + cat/subcat boost) …")
hybrid = HybridRecommender(tfidf_weight=0.20, rating_boost=0.01,
                           category_boost=0.30, subcat_boost=0.10,
                           cat_filter_threshold=0.34)
hybrid.fit(df, cache="cache_embeddings.npy")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. DEMO — see recommendations in action
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DEMO_QUERIES = [
    "machine learning with Python and neural networks",
    "financial analysis and investment portfolio management",
    "web development HTML CSS JavaScript React",
    "leadership and communication management skills",
    "data visualization Tableau Power BI dashboard",
]

print("\n" + "="*60)
print("  DEMO RECOMMENDATIONS (Hybrid Model, Top-5)")
print("="*60)
for query in DEMO_QUERIES:
    results = hybrid.recommend(query, top_n=5)
    print(f"\n🔍 Query: '{query}'")
    print(results[["rank", "title", "category", "rating", "hybrid_score"]].to_string(index=False))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. ACCURACY EVALUATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ── Test query set (adjust categories to match YOUR dataset's actual values) ──
# Run: df["category"].value_counts() to see exact category names
TEST_QUERIES = [
    # ── Data Science (448 courses) ────────────────────────────────────────────
    {"query": "machine learning algorithms classification regression",           "category": "Data Science"},
    {"query": "deep learning neural networks convolutional recurrent",           "category": "Data Science"},
    {"query": "natural language processing NLP text mining sentiment",           "category": "Data Science"},
    {"query": "data analysis Python pandas numpy statistics",                    "category": "Data Science"},
    {"query": "computer vision image recognition object detection",              "category": "Data Science"},
    {"query": "data visualization dashboards exploratory analysis charts",       "category": "Data Science"},
    {"query": "recommender systems collaborative filtering content based",       "category": "Data Science"},
    {"query": "big data analytics Hadoop Spark distributed computing",           "category": "Data Science"},
    {"query": "time series forecasting ARIMA prediction models",                 "category": "Data Science"},
    {"query": "feature engineering data preprocessing cleaning pipelines",       "category": "Data Science"},
    {"query": "reinforcement learning Q-learning policy gradient",               "category": "Data Science"},
    {"query": "probability statistics Bayesian inference hypothesis testing",    "category": "Data Science"},
    # ── Computer Science (455 courses) ────────────────────────────────────────
    {"query": "Python programming beginner projects coding",                     "category": "Computer Science"},
    {"query": "web development JavaScript React Node.js frontend",               "category": "Computer Science"},
    {"query": "SQL database design queries relational PostgreSQL",               "category": "Computer Science"},
    {"query": "data structures algorithms competitive programming",              "category": "Computer Science"},
    {"query": "Android iOS mobile app development Swift Kotlin",                 "category": "Computer Science"},
    {"query": "software engineering design patterns testing CI CD",              "category": "Computer Science"},
    {"query": "Java object oriented programming enterprise applications",        "category": "Computer Science"},
    {"query": "C++ systems programming memory management pointers",              "category": "Computer Science"},
    {"query": "version control Git GitHub collaboration workflow",               "category": "Computer Science"},
    {"query": "operating systems Linux kernel processes threads",                "category": "Computer Science"},
    {"query": "computer networks TCP IP routing protocols",                      "category": "Computer Science"},
    {"query": "API development REST microservices backend architecture",         "category": "Computer Science"},
    # ── Business (895 courses) ────────────────────────────────────────────────
    {"query": "business strategy management leadership organizational",          "category": "Business"},
    {"query": "project management agile scrum PMP waterfall",                    "category": "Business"},
    {"query": "digital marketing SEO social media advertising campaigns",        "category": "Business"},
    {"query": "entrepreneurship startup business plan innovation",               "category": "Business"},
    {"query": "financial modelling Excel investment valuation DCF",              "category": "Business"},
    {"query": "accounting financial statements balance sheet audit",             "category": "Business"},
    {"query": "supply chain logistics operations management",                    "category": "Business"},
    {"query": "human resources talent management recruitment HR",                "category": "Business"},
    {"query": "negotiation conflict resolution business communication",          "category": "Business"},
    {"query": "sales techniques customer relationship CRM",                      "category": "Business"},
    {"query": "corporate finance mergers acquisitions investment banking",        "category": "Business"},
    {"query": "business analytics data driven decision making KPI",              "category": "Business"},
    {"query": "international business global trade economics",                   "category": "Business"},
    {"query": "brand management product marketing strategy",                     "category": "Business"},
    {"query": "risk management compliance corporate governance",                 "category": "Business"},
    # ── Information Technology (221 courses) ──────────────────────────────────
    {"query": "cloud computing AWS Azure DevOps infrastructure",                 "category": "Information Technology"},
    {"query": "cybersecurity network security ethical hacking penetration",       "category": "Information Technology"},
    {"query": "DevOps CI CD pipeline Docker Kubernetes deployment",              "category": "Information Technology"},
    {"query": "IT support troubleshooting help desk technical support",          "category": "Information Technology"},
    {"query": "blockchain distributed ledger cryptocurrency smart contracts",    "category": "Information Technology"},
    {"query": "networking Cisco CCNA routers switches infrastructure",           "category": "Information Technology"},
    {"query": "cloud architecture serverless AWS Lambda microservices",          "category": "Information Technology"},
    {"query": "information security risk assessment vulnerability management",   "category": "Information Technology"},
    # ── Health (264 courses) ──────────────────────────────────────────────────
    {"query": "public health epidemiology disease prevention global health",     "category": "Health"},
    {"query": "clinical research patient care nursing medicine",                 "category": "Health"},
    {"query": "nutrition dietetics food science healthy eating",                 "category": "Health"},
    {"query": "mental health psychology counseling well being",                  "category": "Health"},
    {"query": "healthcare management hospital administration policy",            "category": "Health"},
    {"query": "biomedical science genomics bioinformatics genetics",             "category": "Health"},
    {"query": "anatomy physiology human body medical science",                   "category": "Health"},
    {"query": "drug development pharmacology pharmaceutical sciences",           "category": "Health"},
    # ── Personal Development (68 courses) ─────────────────────────────────────
    {"query": "productivity time management habits goal setting",                "category": "Personal Development"},
    {"query": "communication public speaking presentation skills",               "category": "Personal Development"},
    {"query": "creative thinking problem solving innovation mindset",            "category": "Personal Development"},
    {"query": "emotional intelligence self awareness mindfulness",               "category": "Personal Development"},
    # ── Arts and Humanities (120 courses) ─────────────────────────────────────
    {"query": "music theory composition creative arts performance",              "category": "Arts and Humanities"},
    {"query": "philosophy history writing humanities literature",                 "category": "Arts and Humanities"},
    {"query": "graphic design UX UI visual communication",                       "category": "Arts and Humanities"},
    {"query": "film photography storytelling digital media production",          "category": "Arts and Humanities"},
    # ── Physical Science and Engineering (150 courses) ────────────────────────
    {"query": "mechanical engineering thermodynamics materials science",          "category": "Physical Science and Engineering"},
    {"query": "electrical engineering circuits electronics embedded systems",     "category": "Physical Science and Engineering"},
    {"query": "robotics automation control systems IoT sensors",                 "category": "Physical Science and Engineering"},
    {"query": "physics quantum mechanics relativity astrophysics",               "category": "Physical Science and Engineering"},
    {"query": "civil engineering structural design construction",                "category": "Physical Science and Engineering"},
    {"query": "environmental engineering sustainability renewable energy",       "category": "Physical Science and Engineering"},
    # ── Social Sciences (83 courses) ──────────────────────────────────────────
    {"query": "economics microeconomics macroeconomics game theory",             "category": "Social Sciences"},
    {"query": "sociology anthropology cultural studies research methods",         "category": "Social Sciences"},
    {"query": "political science governance international relations",            "category": "Social Sciences"},
    {"query": "law legal studies ethics human rights regulation",                "category": "Social Sciences"},
    # ── Language Learning (86 courses) ────────────────────────────────────────
    {"query": "English language grammar vocabulary IELTS TOEFL",                 "category": "Language Learning"},
    {"query": "Spanish French Chinese language learning beginner",               "category": "Language Learning"},
    {"query": "business English professional communication writing",             "category": "Language Learning"},
    # ── Math and Logic (22 courses) ───────────────────────────────────────────
    {"query": "calculus linear algebra discrete mathematics proofs",             "category": "Math and Logic"},
    {"query": "mathematical optimization operations research modeling",          "category": "Math and Logic"},
]

print("\n" + "="*60)
print("  ACCURACY EVALUATION — ALL THREE MODELS")
print("="*60)

MODELS = {
    "TF-IDF (1–2 gram)":           tfidf,
    "Sentence-BERT (MiniLM-L6)":   bert,
    "Hybrid (TF+BERT+cat+subcat)":  hybrid,
}

# ── Per-query detail for Hybrid ───────────────────────────────────────────────
print("\n── Hybrid Model — per-query results (K=5, K=10, K=50) ──")
hybrid_detail = evaluate_model(hybrid, TEST_QUERIES, df, k_values=[5, 10, 50])
print(hybrid_detail[["query", "P@5", "NDCG@5", "CatAcc@5",
                       "P@10", "NDCG@10", "CatAcc@10",
                       "R@50", "MRR", "Top1Hit"]].to_string(index=False))

# ── Cross-model comparison table ──────────────────────────────────────────────
print("\n── Cross-Model Comparison (Mean over all test queries) ──")
comparison = compare_models(MODELS, TEST_QUERIES, df, k_values=[5, 10, 20, 50, 100])
print("\n" + comparison.to_string(index=False))

# ── Classification-style summary (for thesis) ────────────────────────────────
print("\n── Classification Metrics (for thesis Results chapter) ──")
thesis_cols = ["Model", "P@5", "P@10", "NDCG@10", "NDCG@20",
               "CatAcc@5", "CatAcc@10", "ClassF1@5", "ClassF1@10",
               "R@50", "R@100", "F1@50", "F1@100",
               "MRR", "Top1Hit"]
thesis_cols = [c for c in thesis_cols if c in comparison.columns]
print(comparison[thesis_cols].to_string(index=False))

comparison.to_csv("results_comparison.csv", index=False)
print("\n[Saved] results_comparison.csv")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. VISUALISATIONS
# # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# print("\n── Plotting metric comparison bar chart …")
# plot_comparison(comparison, k=10)

# print("── Plotting Precision-Recall curves for Hybrid …")
# plot_precision_recall_curve(hybrid, TEST_QUERIES, df,
#                              k_range=range(1, 21), label="Hybrid")

# # ── Category distribution EDA ─────────────────────────────────────────────────
# fig, ax = plt.subplots(figsize=(10, 7))
# df["category"].value_counts().head(20).plot(kind="barh", ax=ax, color="steelblue")
# ax.set_title("Top 20 Course Categories in Dataset")
# ax.invert_yaxis()
# plt.tight_layout()
# plt.savefig("category_distribution.png", dpi=150)
# plt.show()

# # ── Rating distribution ───────────────────────────────────────────────────────
# fig, ax = plt.subplots(figsize=(8, 5))
# df["rating"].hist(bins=20, ax=ax, color="coral", edgecolor="white")
# ax.set_title("Course Rating Distribution"); ax.set_xlabel("Rating")
# plt.tight_layout()
# plt.savefig("rating_distribution.png", dpi=150)
# plt.show()

# print("\n✅  All done! Check CSV and PNG files for thesis figures.")