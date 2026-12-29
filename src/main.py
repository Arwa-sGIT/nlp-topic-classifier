"""What were people arguing about online before social media?

Topic classification on the 20 Newsgroups corpus (1990s discussion groups)
with TF-IDF + Logistic Regression, compared against a Naive Bayes baseline.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
PROCESSED = ROOT / "data" / "processed"
CATEGORIES = ["comp.graphics", "rec.sport.hockey", "sci.space", "talk.politics.mideast"]
LABELS = {"comp.graphics": "Computer graphics", "rec.sport.hockey": "Hockey",
          "sci.space": "Space", "talk.politics.mideast": "Middle East politics"}


def load():
    # Headers/footers/quotes removed so the model learns content, not metadata.
    train = fetch_20newsgroups(subset="train", categories=CATEGORIES,
                               remove=("headers", "footers", "quotes"))
    test = fetch_20newsgroups(subset="test", categories=CATEGORIES,
                              remove=("headers", "footers", "quotes"))
    return train, test


def build(model) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        ("model", model),
    ])


def top_words(pipeline: Pipeline, target_names) -> pd.DataFrame:
    vectorizer = pipeline.named_steps["tfidf"]
    coef = pipeline.named_steps["model"].coef_
    words = vectorizer.get_feature_names_out()
    rows = []
    for i, name in enumerate(target_names):
        top = coef[i].argsort()[-10:][::-1]
        rows.append({"topic": LABELS[name],
                     "top_words": ", ".join(words[top])})
    return pd.DataFrame(rows)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    train, test = load()
    models = {
        "naive_bayes": build(MultinomialNB()),
        "logistic_regression": build(LogisticRegression(max_iter=1000, C=10)),
    }
    metrics = {"train_documents": len(train.data), "test_documents": len(test.data)}
    for name, pipeline in models.items():
        pipeline.fit(train.data, train.target)
        pred = pipeline.predict(test.data)
        metrics[name] = {
            "accuracy": round(float(accuracy_score(test.target, pred)), 4),
            "macro_f1": round(float(f1_score(test.target, pred, average="macro")), 4),
        }
        if name == "logistic_regression":
            metrics[name]["report"] = classification_report(
                test.target, pred,
                target_names=[LABELS[c] for c in test.target_names],
                output_dict=True)
            ConfusionMatrixDisplay.from_predictions(
                test.target, pred,
                display_labels=[LABELS[c] for c in test.target_names],
                xticks_rotation=30)
            plt.title("Topic classifier - confusion matrix")
            plt.tight_layout()
            plt.savefig(FIGURES / "confusion_matrix.png", dpi=160)
            plt.close()
            words = top_words(pipeline, test.target_names)
            words.to_csv(PROCESSED / "top_words_by_topic.csv", index=False)

    counts = pd.Series(train.target).map(
        lambda i: LABELS[train.target_names[i]]).value_counts()
    counts.plot.barh(color="#2456a6")
    plt.title("Training documents by topic")
    plt.tight_layout(); plt.savefig(FIGURES / "documents_by_topic.png", dpi=160); plt.close()
    counts.rename_axis("topic").reset_index(name="documents").to_csv(
        PROCESSED / "documents_by_topic.csv", index=False)

    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
