"""
train_model.py
--------------
Trains a sentiment classifier using scikit-learn.

Pipeline:  TF-IDF (turns text into numbers) -> Logistic Regression (predicts class)

It prints accuracy + a full classification report, saves a confusion-matrix
chart to outputs/, and stores the trained model in models/sentiment_model.joblib
so the dashboard and analysis script can reuse it without retraining.

Run:  python src/train_model.py
"""

import os

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "..", "data", "reviews.csv")
MODEL_PATH = os.path.join(HERE, "..", "models", "sentiment_model.joblib")
OUT_DIR = os.path.join(HERE, "..", "outputs")

LABELS = ["negative", "neutral", "positive"]


def build_pipeline() -> Pipeline:
    """TF-IDF features + Logistic Regression in one reusable object."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),   # use single words AND word pairs ("not good")
            min_df=2,             # ignore words appearing only once
            stop_words="english", # drop "the", "is", "and" ...
        )),
        ("clf", LogisticRegression(max_iter=1000, C=4.0)),
    ])


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} labelled rows from {os.path.relpath(DATA_PATH)}\n")

    X = df["text"]
    y = df["sentiment"]

    # 80% to train on, 20% held back to test how well it really generalises.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = (preds == y_test).mean()

    print(f"Test accuracy: {acc:.1%}\n")
    print("Detailed report (precision = how many predicted X were right,")
    print("recall = how many real X we caught):\n")
    print(classification_report(y_test, preds, labels=LABELS))

    # Confusion matrix chart -> shows what gets confused with what.
    cm = confusion_matrix(y_test, preds, labels=LABELS)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix  (accuracy {acc:.1%})")
    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=120)
    plt.close(fig)
    print(f"Saved confusion matrix -> {os.path.relpath(cm_path)}")

    # Persist the trained model for the dashboard / analysis script.
    joblib.dump(model, MODEL_PATH)
    print(f"Saved trained model   -> {os.path.relpath(MODEL_PATH)}")


if __name__ == "__main__":
    main()
