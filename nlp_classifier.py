# Trains a model that predicts a report's category from its text.
# Pipeline: TF-IDF vectorizer -> Logistic Regression (multi-class).

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocessing import load_and_prepare, clean_text


def train_classifier(df: pd.DataFrame):
    X = df["clean_text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred))
    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    return pipeline


def predict_category(pipeline, text: str) -> str:
    return pipeline.predict([clean_text(text)])[0]


def predict_with_confidence(pipeline, text: str):
    # returns the predicted category and its probability
    probs = pipeline.predict_proba([clean_text(text)])[0]
    best = probs.argmax()
    return pipeline.classes_[best], probs[best]


if __name__ == "__main__":
    df = load_and_prepare()
    model = train_classifier(df)
    joblib.dump(model, "category_classifier.joblib")
    print("\nModel saved -> category_classifier.joblib")

    sample = "Unusual convoy movement spotted near the frontier checkpoint at night."
    print(f"\nSample prediction: '{sample}' -> {predict_category(model, sample)}")
