"""Train and use a transparent SMS spam classifier.

Dataset: UCI SMS Spam Collection (5,574 labeled messages).
Run: python spam_detector.py --train
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, precision_score,
                             recall_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_data() -> pd.DataFrame:
    """Fetch the public UCI archive once and return cleaned labeled messages."""
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "sms-spam-collection.zip"
    if not archive.exists():
        print("Downloading the UCI SMS Spam Collection…")
        request = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as out:
            out.write(response.read())
    with zipfile.ZipFile(archive) as zf:
        name = next((n for n in zf.namelist() if n.endswith("SMSSpamCollection")), None)
        if name is None:
            raise FileNotFoundError("SMSSpamCollection was not present in the UCI archive")
        with zf.open(name) as raw:
            df = pd.read_csv(raw, sep="\t", header=None, names=["label", "message"],
                             encoding="utf-8", on_bad_lines="skip")
    df = df.dropna().drop_duplicates(subset="message").copy()
    df["label"] = df["label"].str.strip().str.lower().map({"ham": "ham", "spam": "spam"})
    df = df.dropna(subset=["label"])
    df["message"] = df["message"].astype(str).str.strip()
    return df[df.message.ne("")].reset_index(drop=True)


def build_model() -> Pipeline:
    """Word and character n-gram TF-IDF features with a regularized classifier."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode",
                                  ngram_range=(1, 2), min_df=2,
                                  sublinear_tf=True, max_features=100_000)),
        ("classifier", LogisticRegression(max_iter=1_000, class_weight="balanced",
                                           random_state=42)),
    ])


def train() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df.message, df.label, test_size=0.20, random_state=42, stratify=df.label)
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "dataset": "UCI SMS Spam Collection",
        "records_after_deduplication": int(len(df)),
        "class_counts": {str(k): int(v) for k, v in df.label.value_counts().items()},
        "train_size": int(len(X_train)), "test_size": int(len(X_test)),
        "split": "80/20 stratified; random_state=42",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "spam_precision": float(precision_score(y_test, predictions, pos_label="spam")),
        "spam_recall": float(recall_score(y_test, predictions, pos_label="spam")),
        "spam_f1": float(f1_score(y_test, predictions, pos_label="spam")),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "classification_report.txt").write_text(
        classification_report(y_test, predictions, digits=4), encoding="utf-8")
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=["ham", "spam"],
                                            cmap="Blues", values_format="d")
    plt.title("SMS Spam Detection — held-out test set")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
    plt.close()
    joblib.dump(model, OUTPUT_DIR / "spam_model.joblib")
    print(f"Finished. Metrics, chart, and model saved in: {OUTPUT_DIR}")
    print(f"Accuracy: {metrics['accuracy']:.3f} | Spam precision: {metrics['spam_precision']:.3f} | "
          f"Spam recall: {metrics['spam_recall']:.3f} | Spam F1: {metrics['spam_f1']:.3f}")


def predict(message: str) -> tuple[str, float]:
    path = OUTPUT_DIR / "spam_model.joblib"
    if not path.exists():
        raise FileNotFoundError("Train first with: python spam_detector.py --train")
    model = joblib.load(path)
    probabilities = model.predict_proba([message])[0]
    labels = list(model.classes_)
    idx = labels.index("spam")
    verdict = "spam" if probabilities[idx] >= 0.5 else "ham"
    return verdict, float(probabilities[idx])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", action="store_true", help="download data and train/evaluate")
    group.add_argument("--predict", metavar="MESSAGE", help="classify one quoted message")
    args = parser.parse_args()
    if args.train:
        train()
    else:
        verdict, probability = predict(args.predict)
        print(f"Prediction: {verdict} (estimated spam probability: {probability:.1%})")
        print("Treat the score as a model estimate, not certainty.")


if __name__ == "__main__":
    main()
