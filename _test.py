import sys
sys.path.insert(0, ".")
from src.preprocessing import load_dataset
from src.evaluation import total_relevant_in_dataset, _query_keywords
df = load_dataset("data/Online_Courses.csv")
for q, cat in [
    ("machine learning algorithms classification regression", "Data Science"),
    ("business strategy management leadership organizational", "Business"),
    ("accounting financial statements balance sheet audit", "Business"),
    ("digital marketing SEO social media advertising campaigns", "Business"),
    ("web development JavaScript React Node.js frontend", "Computer Science"),
    ("cloud computing AWS Azure DevOps infrastructure", "Information Technology"),
    ("calculus linear algebra discrete mathematics proofs", "Math and Logic"),
    ("public health epidemiology disease prevention global health", "Health"),
]:
    kws = _query_keywords(q, cat)
    t = total_relevant_in_dataset(df, cat, q)
    print(f"{t:4d} kws={kws} | {cat}")
