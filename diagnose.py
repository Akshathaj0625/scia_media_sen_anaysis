# diagnose.py
import pandas as pd

df = pd.read_csv("data/final/labeled_dataset.csv")

print("=== LABEL DISTRIBUTION ===")
print(df['label'].value_counts())

print("\n=== SAMPLE ROWS ===")
for label in ['Positive', 'Negative', 'Neutral']:
    sample = df[df['label'] == label].head(3)
    for _, row in sample.iterrows():
        print(f"\n[{label}] {str(row['text'])[:100]}")

print("\n=== SOURCE BREAKDOWN ===")
print(df.groupby(['source', 'label']).size().unstack(fill_value=0))