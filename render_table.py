import pandas as pd
import matplotlib.pyplot as plt

def render_table_as_image(csv_path, output_path="table.png"):
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(18, 3))
    ax.axis('off')
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(col=list(range(len(df.columns))))
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=200)
    plt.close()

if __name__ == "__main__":
    render_table_as_image("results_comparison.csv")