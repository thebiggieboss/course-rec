# Course Recommendation Results Comparison

This project is designed to compare the results of different course recommendation models across multiple metrics.

## Project Structure

- **results_comparison.csv** — CSV file containing the comparison results of models by various metrics (P@5, R@5, F1@5, etc.).
- **render_table.py** — script for visualizing the table from the CSV file and saving it as an image.

## Quick Start

1. **Create a virtual environment (optional):**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install pandas matplotlib
   ```

3. **Run the script to generate the image:**

   ```bash
   python3 render_table.py
   ```

4. **Result:**  
   The file `table.png` with the table image will appear in the project folder.

## Metrics Description

- **P@k, R@k, F1@k** — Precision, Recall, and F1-score at k recommendations.
- **NDCG@k, AP@k, CatAcc@k** — additional quality metrics.
- **MRR, Top1Hit, ClassF1@k** — ranking and classification metrics.

## Requirements

- Python 3.7+
- pandas
- matplotlib
