import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ---------------------------------------------------
# Load dataset
# ---------------------------------------------------
df = pd.read_csv("data/final/preprocessed_dataset.csv")

# Remove missing labels
df = df.dropna(subset=["label"])

X = df["clean_text"]
y = df["label"]

print("=" * 60)
print("TF-IDF BASELINE MODEL")
print("=" * 60)

print(f"Samples: {len(df)}")

# ---------------------------------------------------
# TF-IDF Vectorizer
# Character n-grams work well for Kannada
# ---------------------------------------------------
vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),
    max_features=50000
)

X_features = vectorizer.fit_transform(X)

print("TF-IDF shape:", X_features.shape)

# ---------------------------------------------------
# Train/Test Split
# ---------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------------------------------
# Train Model
# ---------------------------------------------------
model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

# ---------------------------------------------------
# Predictions
# ---------------------------------------------------
y_pred = model.predict(X_test)

# ---------------------------------------------------
# Evaluation
# ---------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# ---------------------------------------------------
# Save model
# ---------------------------------------------------
joblib.dump(model, "tfidf_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nSaved:")
print("tfidf_model.pkl")
print("tfidf_vectorizer.pkl")