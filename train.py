"""Train and evaluate the classifiers.

    python train.py --splits random temporal topic --save-models

Each split is trained and scored on its own, and the results are merged into
metrics.json, which is the only place the numbers in the README come from. The
models written to models/ (with --save-models) are the ones the web app and the
CLI serve, so the app runs the same weights that the results table reports.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

import pipeline

SEED = 42
MAX_FEATURES = 5000
TEMPORAL_CUTOFF = "2017-06-01"
# Subjects held out together so the model is tested on topics it never saw.
TOPIC_TEST_SUBJECTS = ("left-news", "Middle-east", "US_News", "worldnews")

MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "multinomial_nb": lambda: MultinomialNB(),
    "sgd_hinge": lambda: SGDClassifier(loss="hinge", random_state=SEED),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
}


def make_split(data: pd.DataFrame, name: str):
    if name == "random":
        train, test = train_test_split(
            data, test_size=0.25, stratify=data["label"], random_state=SEED
        )
        return train, test, "random 75/25 split, stratified"
    if name == "temporal":
        dated = data.dropna(subset=["date"])
        cutoff = pd.Timestamp(TEMPORAL_CUTOFF)
        train = dated[dated["date"] < cutoff]
        test = dated[dated["date"] >= cutoff]
        return train, test, f"train before {TEMPORAL_CUTOFF}, test on {TEMPORAL_CUTOFF} and after"
    if name == "topic":
        mask = data["subject"].isin(TOPIC_TEST_SUBJECTS)
        train = data[~mask]
        test = data[mask]
        return train, test, "train and test on disjoint subject groups: " + ", ".join(TOPIC_TEST_SUBJECTS)
    raise SystemExit(f"Unknown split {name!r}")


def scores(y_true, y_pred) -> dict:
    """Accuracy on its own hides a lot here: the test sets are not balanced, so
    the per-class recalls and the balanced accuracy are reported too."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall_fake = tn / (tn + fp) if (tn + fp) else 0.0
    recall_real = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round((recall_fake + recall_real) / 2, 4),
        "recall_fake": round(recall_fake, 4),
        "recall_real": round(recall_real, 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Two reference points: always guess the majority class, and the single
    "(Reuters)" substring rule that the old 99% numbers were really measuring."""
    majority = int(train["label"].value_counts().idxmax())
    majority_pred = [majority] * len(test)
    reuters_pred = test["text"].str.contains(r"\(reuters\)", case=False, regex=True).astype(int)
    return {
        "majority_class": {**scores(test["label"], majority_pred), "note": f"always predict label {majority}"},
        "always_real": {**scores(test["label"], [1] * len(test)), "note": "call every article Real"},
        "reuters_substring": {
            **scores(test["label"], reuters_pred),
            "note": 'predict Real when the raw article contains "(Reuters)"',
        },
    }


def run_split(data: pd.DataFrame, name: str, model_names, save_models: bool, models_dir: Path) -> dict:
    train, test, description = make_split(data, name)
    print(f"\n== {name}: {description}")
    print(f"   train {len(train)} rows, test {len(test)} rows, test real share {test['label'].mean():.2f}")

    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, stop_words="english")
    started = time.time()
    x_train = vectorizer.fit_transform(train["text"].map(pipeline.prepare_input))
    x_test = vectorizer.transform(test["text"].map(pipeline.prepare_input))
    vectorize_seconds = round(time.time() - started, 1)

    results = {}
    for model_name in model_names:
        model = MODELS[model_name]()
        started = time.time()
        model.fit(x_train, train["label"])
        fit_seconds = round(time.time() - started, 1)
        result = scores(test["label"], model.predict(x_test))
        result["fit_seconds"] = fit_seconds
        results[model_name] = result
        print(
            f"   {model_name:22s} acc {result['accuracy']:.4f}  bal {result['balanced_accuracy']:.4f}  "
            f"recall fake {result['recall_fake']:.3f} real {result['recall_real']:.3f}  fit {fit_seconds}s"
        )
        if save_models:
            models_dir.mkdir(parents=True, exist_ok=True)
            with open(models_dir / f"{model_name}.pkl", "wb") as handle:
                import pickle

                pickle.dump(model, handle)

    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)
        with open(models_dir / "vectorizer.pkl", "wb") as handle:
            import pickle

            pickle.dump(vectorizer, handle)
        print(f"   saved vectoriser and {len(model_names)} models to {models_dir}/")

    base = baselines(train, test)
    for label, result in base.items():
        print(f"   baseline {label:18s} acc {result['accuracy']:.4f}  f1 {result['f1']:.4f}")

    return {
        "description": description,
        "rows": {"train": int(len(train)), "test": int(len(test))},
        "test_real_share": round(float(test["label"].mean()), 4),
        "vectorize_seconds": vectorize_seconds,
        "models": results,
        "baselines": base,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["random"], choices=["random", "temporal", "topic"])
    parser.add_argument("--models", nargs="+", default=list(pipeline.MODEL_NAMES), choices=list(pipeline.MODEL_NAMES))
    parser.add_argument("--data", default="data/processed.csv")
    parser.add_argument("--metrics", default="metrics.json")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--save-models", action="store_true", help="write the servable bundle to models/")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"Missing {data_path}. Run `python scripts/prepare_data.py --download` first, "
            "or `--data data/sample.csv` for the committed 1,000-row sample."
        )
    data = pd.read_csv(data_path, parse_dates=["date"])
    data = data.dropna(subset=["label"]).reset_index(drop=True)
    print(f"{len(data)} articles from {data_path} ({data_path.stat().st_size / 1e6:.1f} MB)")

    metrics_path = Path(args.metrics)
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    for name in args.splits:
        result = run_split(data, name, args.models, args.save_models, Path(args.models_dir))
        metrics.setdefault("splits", {})[name] = result

    metrics["dataset"] = {
        "corpus": "ISOT fake and real news",
        "rows_used": int(len(data)),
        "label_counts": {str(k): int(v) for k, v in data["label"].value_counts().sort_index().items()},
        "date_min": str(data["date"].min())[:10],
        "date_max": str(data["date"].max())[:10],
        "rows_without_date": int(data["date"].isna().sum()),
    }
    metrics["settings"] = {
        "seed": SEED,
        "max_features": MAX_FEATURES,
        "wire_marks": "stripped by pipeline.strip_wire_marks before vectorising",
        "text_path": "pipeline.prepare_input",
    }
    metrics["environment"] = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
    }
    metrics["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nwrote {metrics_path}")


if __name__ == "__main__":
    main()
