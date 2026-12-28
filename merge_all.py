import pandas as pd
import re
import unicodedata
import os

# Create final folder
os.makedirs("data/final", exist_ok=True)

# ---------------------------------------------------
# Kannada checker
# ---------------------------------------------------
def has_kannada(text):
    return bool(re.search(r"[\u0C80-\u0CFF]", str(text)))

# ---------------------------------------------------
# Text cleaning
# ---------------------------------------------------
def clean(text):
    text = str(text)

    text = unicodedata.normalize("NFC", text)

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text

# ---------------------------------------------------
# Dataset files
# ---------------------------------------------------
files = {
    "data/raw/MASTER_kannada_dataset.csv": "labeled",

    "data/scraped/youtube_comments.csv": "unlabeled",
    "data/scraped/twitter_posts.csv": "unlabeled",
    "data/scraped/reddit_posts.csv": "unlabeled",
    "data/scraped/prajavani_news.csv": "unlabeled",
}

labeled_dfs = []
unlabeled_dfs = []

print("=" * 60)
print("MERGING KANNADA DATASETS")
print("=" * 60)

# ---------------------------------------------------
# Read files
# ---------------------------------------------------
for fpath, status in files.items():

    print(f"\nReading: {fpath}")

    # File exists?
    if not os.path.exists(fpath):
        print("Skipping (file not found)")
        continue

    try:
        df = pd.read_csv(fpath, encoding="utf-8-sig")

    except pd.errors.EmptyDataError:
        print("Skipping empty CSV")
        continue

    except Exception as e:
        print("Error:", e)
        continue

    # Empty dataframe
    if df.empty:
        print("Skipping empty dataframe")
        continue

    # Must contain text column
    if "text" not in df.columns:
        print("Skipping (missing text column)")
        continue

    # ---------------------------------------------------
    # Clean text
    # ---------------------------------------------------
    df["text"] = df["text"].astype(str).apply(clean)

    # Keep Kannada only
    df = df[df["text"].apply(has_kannada)]

    # Remove short text
    df = df[df["text"].str.len() > 15]

    # Remove duplicates
    df = df.drop_duplicates(subset="text")

    print(f"Rows after cleaning: {len(df)}")

    # ---------------------------------------------------
    # Labeled data
    # ---------------------------------------------------
    if status == "labeled":

        # Ensure columns exist
        for col in ["text", "label", "source"]:
            if col not in df.columns:
                df[col] = ""

        labeled_dfs.append(
            df[["text", "label", "source"]]
        )

    # ---------------------------------------------------
    # Unlabeled data
    # ---------------------------------------------------
    else:
        src = os.path.basename(fpath).replace(".csv", "")

        df["source"] = src
        df["label"] = ""

        unlabeled_dfs.append(
            df[["text", "label", "source"]]
        )

# ===================================================
# Save labeled dataset
# ===================================================
if labeled_dfs:

    labeled = pd.concat(
        labeled_dfs,
        ignore_index=True
    )

    labeled = labeled.drop_duplicates(subset="text")

    labeled.to_csv(
        "data/final/labeled_dataset.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print(f"Labeled samples: {len(labeled)}")
    print("Saved -> data/final/labeled_dataset.csv")

# ===================================================
# Save unlabeled dataset
# ===================================================
if unlabeled_dfs:

    unlabeled = pd.concat(
        unlabeled_dfs,
        ignore_index=True
    )

    unlabeled = unlabeled.drop_duplicates(subset="text")

    unlabeled.to_csv(
        "data/final/unlabeled_dataset.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print(f"Unlabeled samples: {len(unlabeled)}")
    print("Saved -> data/final/unlabeled_dataset.csv")

print("\n" + "=" * 60)
print("PROCESS COMPLETED")
print("=" * 60)