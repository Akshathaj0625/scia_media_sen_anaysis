import pandas as pd
import re
import unicodedata
import os

# ---------------------------------------------------
# Load dataset
# ---------------------------------------------------
INPUT_FILE = "data/final/labeled_dataset.csv"
OUTPUT_FILE = "data/final/preprocessed_dataset.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("KANNADA TEXT PREPROCESSING")
print("=" * 60)

print(f"Original rows: {len(df)}")

# ---------------------------------------------------
# Unicode normalization
# ---------------------------------------------------
def normalize_unicode(text):
    return unicodedata.normalize("NFC", str(text))

# ---------------------------------------------------
# Remove URLs
# ---------------------------------------------------
def remove_urls(text):
    return re.sub(r"http\S+|www\S+", "", text)

# ---------------------------------------------------
# Remove mentions
# ---------------------------------------------------
def remove_mentions(text):
    return re.sub(r"@\w+", "", text)

# ---------------------------------------------------
# Remove hashtags symbol only
# Example:
# #Kannada -> Kannada
# ---------------------------------------------------
def remove_hashtags(text):
    return re.sub(r"#(\w+)", r"\1", text)

# ---------------------------------------------------
# Remove emojis
# ---------------------------------------------------
def remove_emojis(text):

    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F700-\U0001F77F"
        "\U0001F780-\U0001F7FF"
        "\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "]+",
        flags=re.UNICODE,
    )

    return emoji_pattern.sub(r'', text)

# ---------------------------------------------------
# Remove punctuation
# Keep Kannada + English letters + numbers
# ---------------------------------------------------
def remove_punctuation(text):

    text = re.sub(r"[^\u0C80-\u0CFFa-zA-Z0-9\s]", " ", text)

    return text

# ---------------------------------------------------
# Remove extra spaces
# ---------------------------------------------------
def remove_extra_spaces(text):
    return re.sub(r"\s+", " ", text).strip()

# ---------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------
def preprocess_text(text):

    text = str(text)

    text = normalize_unicode(text)

    text = remove_urls(text)

    text = remove_mentions(text)

    text = remove_hashtags(text)

    text = remove_emojis(text)

    text = remove_punctuation(text)

    text = remove_extra_spaces(text)

    return text

# ---------------------------------------------------
# Apply preprocessing
# ---------------------------------------------------
df["clean_text"] = df["text"].astype(str).apply(preprocess_text)

# Remove empty rows
df = df[df["clean_text"].str.strip() != ""]

# Remove duplicates
df = df.drop_duplicates(subset="clean_text")

print(f"Rows after preprocessing: {len(df)}")

# ---------------------------------------------------
# Save output
# ---------------------------------------------------
os.makedirs("data/final", exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved preprocessed dataset:")
print(OUTPUT_FILE)

print("\nSample cleaned text:\n")

for i in range(5):
    print("-" * 50)
    print("Original : ", df.iloc[i]["text"])
    print("Processed: ", df.iloc[i]["clean_text"])

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)