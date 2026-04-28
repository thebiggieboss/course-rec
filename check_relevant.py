from src.preprocessing import load_dataset
from src.evaluation import total_relevant_in_dataset, _query_keywords

df = load_dataset("data/Online_Courses.csv")

queries = [
    ("machine learning algorithms classification regression", "Data Science"),
    ("web development JavaScript React Node.js frontend", "Computer Science"),
    ("cloud computing AWS Azure DevOps infrastructure", "Information Technology"),
    ("business strategy management leadership organizational", "Business"),
    ("accounting financial statements balance sheet audit", "Business"),
    ("digital marketing SEO social media advertising campaigns", "Business"),
    ("calculus linear algebra discrete mathematics proofs", "Math and Logic"),
    ("public health epidemiology disease prevention global health", "Health"),
]

for q, cat in queries:
    kws = _query_keywords(q)
    t = total_relevant_in_dataset(df, cat, q)
    print(f"total_relevant={t:4d}  kws={len(kws)}  cat={cat:30s}  q={q[:50]}")
