# download_all_kannada.py
import pandas as pd
from datasets import load_dataset
import requests, os, zipfile, io

os.makedirs("data/raw", exist_ok=True)
all_collected = []

print("=" * 55)
print("  Downloading ALL Kannada Sentiment Datasets")
print("=" * 55)

# ════════════════════════════════════════════════
# DATASET 1 — IndicSentiment (AI4Bharat)
# ════════════════════════════════════════════════
print("\n[1/6] IndicSentiment — ai4bharat...")
try:
    ds = load_dataset("ai4bharat/IndicSentiment", name="kn", split="test")
    df = pd.DataFrame(ds)
    print(f"  Columns: {list(df.columns)}")

    # rename whatever columns exist
    col_map = {}
    for c in df.columns:
        if "review" in c.lower() or "text" in c.lower(): col_map[c] = "text"
        if "label"  in c.lower() or "sent"  in c.lower(): col_map[c] = "label"
    df = df.rename(columns=col_map)

    label_map = {0:"Negative", 1:"Positive", 2:"Neutral",
                 "0":"Negative","1":"Positive","2":"Neutral"}
    df["label"]    = df["label"].map(lambda x: label_map.get(x, str(x)))
    df["source"]   = "IndicSentiment"
    df["language"] = "kn"
    df = df[["text","label","source","language"]]
    df.to_csv("data/raw/01_indic_sentiment.csv", index=False, encoding="utf-8-sig")
    all_collected.append(df)
    print(f"  ✓ {len(df)} rows saved → 01_indic_sentiment.csv")
    print(f"  Labels: {df['label'].value_counts().to_dict()}")
except Exception as e:
    print(f"  ✗ Failed: {e}")

# ════════════════════════════════════════════════
# DATASET 2 — IndicNLPSuite / IndicSentiment v2
# ════════════════════════════════════════════════
print("\n[2/6] IndicNLP Kannada Sentiment...")
try:
    ds = load_dataset("setu4993/smaller-XNLI", split="test")
    # fallback — try direct indicnlp
    ds2 = load_dataset("ai4bharat/indic-sentiment", split="train")
    df  = pd.DataFrame(ds2)
    df  = df[df["language"] == "kn"] if "language" in df.columns else df
    print(f"  Columns: {list(df.columns)}")

    col_map = {}
    for c in df.columns:
        if "text" in c.lower() or "review" in c.lower(): col_map[c] = "text"
        if "label" in c.lower(): col_map[c] = "label"
    df = df.rename(columns=col_map)
    df["source"]   = "IndicNLP-Sentiment"
    df["language"] = "kn"
    df = df[["text","label","source","language"]]
    df.to_csv("data/raw/02_indicnlp_sentiment.csv", index=False, encoding="utf-8-sig")
    all_collected.append(df)
    print(f"  ✓ {len(df)} rows saved → 02_indicnlp_sentiment.csv")
except Exception as e:
    print(f"  ✗ Failed: {e}")

# ════════════════════════════════════════════════
# DATASET 3 — IndicXNLI Kannada
# ════════════════════════════════════════════════
print("\n[3/6] IndicXNLI Kannada...")
try:
    for split_name in ["train", "validation", "test"]:
        ds  = load_dataset("Divyanshu/indicxnli", "kn", split=split_name)
        df  = pd.DataFrame(ds)
        # premise text is the useful Kannada text
        df["text"]     = df["premise"]
        label_map      = {0:"Positive", 1:"Neutral", 2:"Negative"}
        df["label"]    = df["label"].map(label_map)
        df["source"]   = "IndicXNLI"
        df["language"] = "kn"
        df = df[["text","label","source","language"]].drop_duplicates("text")
        fname = f"data/raw/03_xnli_{split_name}.csv"
        df.to_csv(fname, index=False, encoding="utf-8-sig")
        all_collected.append(df)
        print(f"  ✓ {len(df)} rows [{split_name}] → 03_xnli_{split_name}.csv")
except Exception as e:
    print(f"  ✗ Failed: {e}")

# ════════════════════════════════════════════════
# DATASET 4 — SentimentKannada (GitHub)
# ════════════════════════════════════════════════
print("\n[4/6] SentimentKannada from GitHub...")
github_urls = [
    "https://raw.githubusercontent.com/AnushaMotamarri/Kannada-newspaper-article-dataset/master/Kannada_Sentiment.csv",
    "https://raw.githubusercontent.com/goru001/nlp-for-kannada/master/datasets/Kannada-Sentiment-Dataset.csv",
    "https://raw.githubusercontent.com/NLP-Kannada/sentiment/main/data/kannada_sentiment.csv",
]
downloaded = False
for url in github_urls:
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            print(f"  Columns: {list(df.columns)}")
            col_map = {}
            for c in df.columns:
                if any(k in c.lower() for k in ["text","comment","review","sentence"]): col_map[c] = "text"
                if any(k in c.lower() for k in ["label","sentiment","class"]):          col_map[c] = "label"
            df = df.rename(columns=col_map)
            if "text" in df.columns and "label" in df.columns:
                df["source"]   = "KannadaGitHub"
                df["language"] = "kn"
                df = df[["text","label","source","language"]]
                df.to_csv("data/raw/04_github_sentiment.csv", index=False, encoding="utf-8-sig")
                all_collected.append(df)
                print(f"  ✓ {len(df)} rows saved → 04_github_sentiment.csv")
                downloaded = True
                break
    except Exception as e:
        continue
if not downloaded:
    print("  ✗ All GitHub URLs failed — skipping")

# ════════════════════════════════════════════════
# DATASET 5 — KanCMD via HuggingFace search
# ════════════════════════════════════════════════
print("\n[5/6] KanCMD alternatives on HuggingFace...")
kancmd_ids = [
    ("ai4bharat/KanCMD",            "kn"),
    ("karnataka-nlp/KanCMD",        None),
    ("kannada-nlp/sentiment",        None),
    ("ai4bharat/sangraha-kannada",   None),
]
found = False
for dataset_id, config in kancmd_ids:
    try:
        ds  = load_dataset(dataset_id, config) if config else load_dataset(dataset_id)
        key = list(ds.keys())[0]
        df  = pd.DataFrame(ds[key])
        print(f"  Columns in {dataset_id}: {list(df.columns)}")
        col_map = {}
        for c in df.columns:
            if any(k in c.lower() for k in ["text","comment","sentence"]): col_map[c] = "text"
            if any(k in c.lower() for k in ["label","sentiment"]):          col_map[c] = "label"
        df = df.rename(columns=col_map)
        if "text" in df.columns and "label" in df.columns:
            df["source"]   = dataset_id
            df["language"] = "kn"
            df = df[["text","label","source","language"]]
            df.to_csv("data/raw/05_kancmd.csv", index=False, encoding="utf-8-sig")
            all_collected.append(df)
            print(f"  ✓ {len(df)} rows saved → 05_kancmd.csv")
            found = True
            break
    except:
        continue
if not found:
    print("  ✗ KanCMD not found under any known ID — will use seed data instead")

# ════════════════════════════════════════════════
# DATASET 6 — Hardcoded seed (always works)
# ════════════════════════════════════════════════
print("\n[6/6] Adding curated Kannada seed data...")
seed = [
    # POSITIVE
    ("ಈ ಚಲನಚಿತ್ರ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, ನಾನು ತುಂಬಾ ಆನಂದಿಸಿದೆ",          "Positive"),
    ("ಸರ್ಕಾರದ ಈ ನಿರ್ಧಾರ ಜನರಿಗೆ ತುಂಬಾ ಉಪಯುಕ್ತವಾಗಿದೆ",               "Positive"),
    ("ನಮ್ಮ ತಂಡ ಗೆದ್ದಿತು, ತುಂಬಾ ಸಂತೋಷವಾಗಿದೆ",                        "Positive"),
    ("ಈ ಹಾಡು ತುಂಬಾ ಸುಂದರವಾಗಿದೆ, ಮನಸ್ಸಿಗೆ ನೆಮ್ಮದಿ ನೀಡುತ್ತದೆ",        "Positive"),
    ("ನಟನ ಅಭಿನಯ ಅದ್ಭುತವಾಗಿದೆ, ಶ್ರೇಷ್ಠ ಪ್ರದರ್ಶನ",                    "Positive"),
    ("ಈ ರೆಸ್ಟೋರೆಂಟ್ ಆಹಾರ ತುಂಬಾ ರುಚಿಯಾಗಿದೆ",                         "Positive"),
    ("ಕನ್ನಡ ಭಾಷೆ ನಮ್ಮ ಹೆಮ್ಮೆ, ಇದನ್ನು ಉಳಿಸಿ ಬೆಳೆಸಬೇಕು",               "Positive"),
    ("ಬೆಂಗಳೂರು ನಗರ ತುಂಬಾ ಸುಂದರ, ಇಲ್ಲಿ ಜೀವಿಸಲು ಖುಷಿಯಾಗುತ್ತದೆ",       "Positive"),
    ("ಈ ಪುಸ್ತಕ ತುಂಬಾ ಉಪಯುಕ್ತ, ಎಲ್ಲರೂ ಓದಬೇಕು",                       "Positive"),
    ("ಹೊಸ ಯೋಜನೆ ರೈತರಿಗೆ ತುಂಬಾ ಸಹಾಯಕಾರಿಯಾಗಿದೆ",                      "Positive"),
    ("ಮಕ್ಕಳ ಆಟ ತುಂಬಾ ಮುದ್ದಾಗಿತ್ತು, ಎಲ್ಲರಿಗೂ ಸಂತೋಷವಾಯಿತು",           "Positive"),
    ("ಈ ಅಭಿಯಾನ ಯಶಸ್ವಿಯಾಗಿದೆ, ಎಲ್ಲರೂ ಶ್ಲಾಘಿಸುತ್ತಿದ್ದಾರೆ",             "Positive"),
    ("ಹೊಸ ಸೇತುವೆ ನಿರ್ಮಾಣ ಜನರ ಪ್ರಯಾಣ ಸುಲಭ ಮಾಡಿದೆ",                   "Positive"),
    ("ವೈದ್ಯರ ಸೇವೆ ಅತ್ಯುತ್ತಮ, ರೋಗಿ ಬೇಗ ಗುಣಮುಖರಾದರು",                 "Positive"),
    ("ಶಾಲೆಯ ಫಲಿತಾಂಶ ತುಂಬಾ ಉತ್ತಮ, ಎಲ್ಲ ವಿದ್ಯಾರ್ಥಿಗಳು ಉತ್ತೀರ್ಣ",      "Positive"),
    # NEGATIVE
    ("ಈ ಸರ್ಕಾರ ಏನೂ ಮಾಡುತ್ತಿಲ್ಲ, ತುಂಬಾ ನಿರಾಶೆಯಾಗಿದೆ",                "Negative"),
    ("ರಸ್ತೆಗಳು ತುಂಬಾ ಕೆಟ್ಟಿವೆ, ಸರ್ಕಾರ ಗಮನ ಕೊಡುತ್ತಿಲ್ಲ",               "Negative"),
    ("ಈ ಚಲನಚಿತ್ರ ತುಂಬಾ ಬೋರ್, ಸಮಯ ವ್ಯರ್ಥ ಮಾಡಿದೆ",                    "Negative"),
    ("ಬೆಲೆ ಏರಿಕೆಯಿಂದ ಜನ ತ್ರಾಹಿ ಎನ್ನುತ್ತಿದ್ದಾರೆ",                     "Negative"),
    ("ಈ ಉತ್ಪನ್ನ ತುಂಬಾ ಕಳಪೆ ಗುಣಮಟ್ಟ, ಖರೀದಿಸಬೇಡಿ",                     "Negative"),
    ("ಸೇವೆ ತುಂಬಾ ಕೆಟ್ಟದಾಗಿದೆ, ಗ್ರಾಹಕರನ್ನು ಗೌರವಿಸುವುದಿಲ್ಲ",           "Negative"),
    ("ಮಕ್ಕಳ ಶಿಕ್ಷಣ ವ್ಯವಸ್ಥೆ ತುಂಬಾ ದುಬಾರಿಯಾಗಿದೆ",                     "Negative"),
    ("ಈ ನಟ ನಟನೆ ತುಂಬಾ ಕೆಟ್ಟದಾಗಿದೆ, ನಿರಾಶೆಯಾಯಿತು",                    "Negative"),
    ("ಆಸ್ಪತ್ರೆಯ ಸೇವೆ ತುಂಬಾ ಕಳಪೆ, ರೋಗಿಗಳ ಬಗ್ಗೆ ಕಾಳಜಿ ಇಲ್ಲ",           "Negative"),
    ("ಟ್ರಾಫಿಕ್ ಸಮಸ್ಯೆ ದಿನದಿಂದ ದಿನಕ್ಕೆ ಹೆಚ್ಚಾಗುತ್ತಿದೆ",                "Negative"),
    ("ಭ್ರಷ್ಟಾಚಾರ ತಡೆಯಲು ಯಾರಿಗೂ ಆಸಕ್ತಿ ಇಲ್ಲ, ನಾಚಿಕೆ ಇಲ್ಲ",            "Negative"),
    ("ವಿದ್ಯುತ್ ಕಡಿತ ನಮ್ಮ ಜೀವನ ಕಷ್ಟ ಮಾಡಿದೆ",                          "Negative"),
    ("ಈ ಕಂಪನಿ ಉದ್ಯೋಗಿಗಳನ್ನು ಸರಿಯಾಗಿ ನಡೆಸಿಕೊಳ್ಳುವುದಿಲ್ಲ",             "Negative"),
    ("ನೀರು ಪೂರೈಕೆ ಸಮಸ್ಯೆ ಇನ್ನೂ ಪರಿಹಾರ ಆಗಿಲ್ಲ",                       "Negative"),
    ("ಪರೀಕ್ಷೆ ಫಲಿತಾಂಶ ತುಂಬಾ ಕೆಟ್ಟದಾಗಿದೆ, ತಯಾರಿ ಸಾಲಲಿಲ್ಲ",            "Negative"),
    # NEUTRAL
    ("ಇಂದು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಮಳೆ ಬೀಳುವ ಸಾಧ್ಯತೆ ಇದೆ",                    "Neutral"),
    ("ಮುಖ್ಯಮಂತ್ರಿ ಇಂದು ದಿಲ್ಲಿಗೆ ಹೋಗಿದ್ದಾರೆ",                         "Neutral"),
    ("ಹೊಸ ಬಸ್ ಸ್ಟಾಪ್ ಮುಂದಿನ ತಿಂಗಳು ತೆರೆಯಲಾಗುವುದು",                   "Neutral"),
    ("ಕರ್ನಾಟಕ ವಿಧಾನಸಭೆ ಅಧಿವೇಶನ ಇಂದು ಪ್ರಾರಂಭವಾಗಿದೆ",                  "Neutral"),
    ("ಹೊಸ ಶಾಲೆ ಮುಂದಿನ ವರ್ಷ ಪ್ರಾರಂಭವಾಗಲಿದೆ",                          "Neutral"),
    ("ತಾಪಮಾನ ಈ ವಾರ 30 ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್ ಇರುತ್ತದೆ",                    "Neutral"),
    ("ಕಂಪನಿ ಹೊಸ ಉತ್ಪನ್ನ ಬಿಡುಗಡೆ ಮಾಡಲಿದೆ",                            "Neutral"),
    ("ನಗರದಲ್ಲಿ ಹೊಸ ಮೆಟ್ರೋ ಮಾರ್ಗ ನಿರ್ಮಾಣ ಶುರುವಾಗಿದೆ",                  "Neutral"),
    ("ಇಂದು ಸಾರ್ವಜನಿಕ ರಜಾದಿನ ಇದೆ",                                    "Neutral"),
    ("ಚುನಾವಣಾ ಆಯೋಗ ದಿನಾಂಕ ಘೋಷಿಸಲಿದೆ",                                "Neutral"),
    ("ಹೊಸ ರೈಲು ಸೇವೆ ಮೈಸೂರು ಮತ್ತು ಬೆಂಗಳೂರು ನಡುವೆ ಪ್ರಾರಂಭ",           "Neutral"),
    ("ಜಿಲ್ಲಾ ಕೇಂದ್ರದಲ್ಲಿ ಹೊಸ ಆಸ್ಪತ್ರೆ ನಿರ್ಮಾಣ ಆಗಲಿದೆ",               "Neutral"),
    ("ವಿಶ್ವವಿದ್ಯಾಲಯ ಹೊಸ ಕೋರ್ಸ್ ಪ್ರಾರಂಭಿಸಲಿದೆ ಎಂದು ಘೋಷಿಸಿದೆ",         "Neutral"),
    ("ಈ ತಿಂಗಳು ಪೆಟ್ರೋಲ್ ಬೆಲೆ ಬದಲಾಗಿಲ್ಲ",                             "Neutral"),
    ("ಕ್ರೀಡಾ ಕೂಟ ಮೈಸೂರಿನಲ್ಲಿ ನಡೆಯಲಿದೆ ಎಂದು ಘೋಷಿಸಲಾಗಿದೆ",             "Neutral"),
]

seed_df = pd.DataFrame(seed, columns=["text","label"])
seed_df["source"]   = "ManualSeed"
seed_df["language"] = "kn"
seed_df.to_csv("data/raw/06_seed.csv", index=False, encoding="utf-8-sig")
all_collected.append(seed_df)
print(f"  ✓ {len(seed_df)} seed rows saved → 06_seed.csv")

# ════════════════════════════════════════════════
# FINAL — Merge everything into master CSV
# ════════════════════════════════════════════════
print("\n" + "=" * 55)
print("  MERGING ALL DATASETS")
print("=" * 55)

master = pd.concat(all_collected, ignore_index=True)
master = master.dropna(subset=["text","label"])
master = master[master["text"].str.strip().str.len() > 10]
master = master.drop_duplicates(subset="text")

# Standardise label casing
master["label"] = master["label"].str.strip().str.capitalize()
master = master[master["label"].isin(["Positive","Negative","Neutral"])]

master.to_csv("data/raw/MASTER_kannada_dataset.csv", index=False, encoding="utf-8-sig")

print(f"\n  Total samples : {len(master)}")
print(f"\n  By source:")
print(master["source"].value_counts().to_string())
print(f"\n  By label:")
print(master["label"].value_counts().to_string())
print(f"\n  ✓ Final file → data/raw/MASTER_kannada_dataset.csv")
print("=" * 55)