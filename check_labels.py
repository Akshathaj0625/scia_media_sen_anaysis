# check_labels.py
import pandas as pd

df = pd.read_csv("data/final/labeled_dataset.csv")
print(f"Total rows     : {len(df)}")
print(f"\nLabel counts:")
print(df['label'].value_counts())
print(f"\nEmpty labels   : {(df['label'] == '').sum()}")
print(f"NaN labels     : {df['label'].isna().sum()}")