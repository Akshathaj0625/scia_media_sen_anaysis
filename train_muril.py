# train_muril.py

import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
import torch

# =====================================================
# LOAD DATASET
# =====================================================

print("=" * 60)
print("KANNADA SENTIMENT ANALYSIS - MuRIL TRAINING")
print("=" * 60)

df = pd.read_csv("data/final/preprocessed_dataset.csv")

print(f"\nOriginal rows: {len(df)}")

# Remove missing labels
df = df.dropna(subset=["label"])

# Keep only valid labels
valid_labels = ["Negative", "Neutral", "Positive"]

df = df[df["label"].isin(valid_labels)]

print(f"Rows after label filtering: {len(df)}")

# =====================================================
# LABEL ENCODING
# =====================================================

label_map = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
}

df["label_id"] = df["label"].map(label_map)

print("\nLabel Distribution:\n")
print(df["label"].value_counts())

# =====================================================
# TRAIN / TEST SPLIT
# =====================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label_id"]
)

print(f"\nTrain samples: {len(train_df)}")
print(f"Test samples : {len(test_df)}")

# =====================================================
# CONVERT TO HF DATASET
# =====================================================

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# =====================================================
# TOKENIZER
# =====================================================

MODEL_NAME = "google/muril-base-cased"

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# =====================================================
# TOKENIZATION FUNCTION
# =====================================================

def tokenize(batch):

    return tokenizer(
        batch["clean_text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

print("\nTokenizing datasets...")

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# =====================================================
# FIX LABELS FOR TRAINER
# =====================================================

# Rename numeric label column
train_dataset = train_dataset.rename_column(
    "label_id",
    "labels"
)

test_dataset = test_dataset.rename_column(
    "label_id",
    "labels"
)

# Remove unnecessary columns
remove_cols = []

for col in ["text", "clean_text", "label", "source"]:

    if col in train_dataset.column_names:
        remove_cols.append(col)

train_dataset = train_dataset.remove_columns(remove_cols)
test_dataset = test_dataset.remove_columns(remove_cols)

# PyTorch format
train_dataset.set_format("torch")
test_dataset.set_format("torch")

# =====================================================
# LOAD MODEL
# =====================================================

print("\nLoading MuRIL model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)

# =====================================================
# METRICS
# =====================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="weighted"
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# =====================================================
# TRAINING ARGUMENTS
# =====================================================

training_args = TrainingArguments(

    output_dir="./muril_sentiment_model",

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    num_train_epochs=3,

    weight_decay=0.01,

    logging_dir="./logs",

    logging_steps=100,

    load_best_model_at_end=True
)

# =====================================================
# TRAINER
# =====================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=test_dataset,

    compute_metrics=compute_metrics
)

# =====================================================
# TRAIN
# =====================================================

print("\nStarting training...\n")

trainer.train()

# =====================================================
# EVALUATE
# =====================================================

print("\nEvaluating model...\n")

results = trainer.evaluate()

print("\nEvaluation Results:\n")

for key, value in results.items():
    print(f"{key}: {value}")

# =====================================================
# SAVE MODEL
# =====================================================

print("\nSaving model...")

trainer.save_model("muril_sentiment_model")

tokenizer.save_pretrained("muril_sentiment_model")

print("\nModel saved successfully!")

print("\nSaved Folder:")
print("muril_sentiment_model/")

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)