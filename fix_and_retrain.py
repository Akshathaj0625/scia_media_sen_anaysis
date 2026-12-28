import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import pickle

# Load only rows with real labels
df = pd.read_csv("data/final/labeled_dataset.csv")
df = df[df['label'].isin(['Positive', 'Negative', 'Neutral'])]
df = df[df['text'].str.strip().str.len() > 10]

print(f"Clean labeled rows : {len(df)}")
print(df['label'].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2,
    random_state=42, stratify=df['label']
)

tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(2,4),
                        max_features=50000, sublinear_tf=True)
X_train_t = tfidf.fit_transform(X_train)
X_test_t  = tfidf.transform(X_test)

lr = LogisticRegression(max_iter=1000, class_weight='balanced')
lr.fit(X_train_t, y_train)
preds = lr.predict(X_test_t)

print(f"\nMacro F1 : {f1_score(y_test, preds, average='macro'):.4f}")
print(classification_report(y_test, preds))

pickle.dump(tfidf, open('tfidf_vectorizer.pkl', 'wb'))
pickle.dump(lr,    open('tfidf_model.pkl', 'wb'))
print("\nSaved tfidf_vectorizer.pkl and tfidf_model.pkl")