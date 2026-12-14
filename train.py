"""Train and evaluate the classifiers.

    python train.py --dataset isot --splits random temporal topic --style-probe
    python train.py --dataset liar --splits official random by_speaker --style-probe

Results merge into metrics.json under "splits" as "<dataset>/<split>", and that
file is the only source for the numbers in the README. --style-probe also trains
a character n-gram model on the same rows: it cannot see a single word, so its
score is a direct measure of how much of the task is typography.
"""

from __future__ import annotations

import argparse
import json
import platform
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB

import pipeline

SEED = 42
MAX_FEATURES = 5000
TEMPORAL_CUTOFF = "2017-06-01"
TOPIC_TEST_SUBJECTS = ("left-news", "Middle-east", "US_News", "worldnews")

DATASETS = {
    "isot": {
        "path": "data/processed.csv",
        "text": "text",
        "splits": ("random", "temporal", "topic"),
        "corpus": "ISOT fake and real news (real class is Reuters wire copy)",
    },
    "liar": {
        "path": "data/liar.csv",
        "text": "statement",
        "splits": ("official", "random", "by_speaker"),
        "corpus": "LIAR (PolitiFact-checked statements, ACL 2017)",
    },
}

MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "multinomial_nb": lambda: MultinomialNB(),
    "sgd_hinge": lambda: SGDClassifier(loss="hinge", random_state=SEED),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
}


def make_split(data: pd.DataFrame, dataset: str, name: str):
    if dataset == "isot":
        if name == "random":
            train, test = train_test_split(data, test_size=0.25, stratify=data["label"], random_state=SEED)
            return train, test, "random 75/25 split, stratified"
        if name == "temporal":
            dated = data.dropna(subset=["date"])
            cutoff = pd.Timestamp(TEMPORAL_CUTOFF)
            return (
                dated[dated["date"] < cutoff],
                dated[dated["date"] >= cutoff],
                f"train before {TEMPORAL_CUTOFF}, test on {TEMPORAL_CUTOFF} and after",
            )
        if name == "topic":
            mask = data["subject"].isin(TOPIC_TEST_SUBJECTS)
            return train_and_test(data[~mask], data[mask], "train and test on disjoint subject groups")
    else:
        if name == "official":
            train = data[data["split"] == "train"]
            test = data[data["split"] == "test"]
            return train, test, "LIAR's own train and test files (valid held out, unused)"
        if name == "random":
            train, test = train_test_split(data, test_size=0.25, stratify=data["label"], random_state=SEED)
            return train, test, "all statements pooled, 75/25 stratified"
        if name == "by_speaker":
            # A few statements have no speaker recorded; give each one its own
            # group so they cannot leak into the other side of the split.
            groups = data["speaker"].where(data["speaker"].notna(), "unknown-" + data["id"].astype(str))
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
            train_idx, test_idx = next(splitter.split(data, groups=groups))
            return (
                data.iloc[train_idx],
                data.iloc[test_idx],
                "held out by speaker: no speaker appears in both sides",
            )
    raise SystemExit(f"Unknown split {name!r} for dataset {dataset!r}")


def train_and_test(train, test, description):
    return train, test, description


def scores(y_true, y_pred) -> dict:
    """Accuracy alone hides a lot here: the test sets are not balanced, so the
    per-class recalls and the balanced accuracy are reported too."""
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


def baselines(train: pd.DataFrame, test: pd.DataFrame, text_col: str) -> dict:
    """Reference points: the majority class, both constant answers, and the
    "(Reuters)" substring rule that the old 99% numbers were really measuring."""
    majority = int(train["label"].value_counts().idxmax())
    reuters_pred = test[text_col].str.contains(r"\(reuters\)", case=False, regex=True).astype(int)
    return {
        "majority_class": {**scores(test["label"], [majority] * len(test)), "note": f"always predict label {majority}"},
        "always_real": {**scores(test["label"], [1] * len(test)), "note": "call every item Real"},
        "always_fake": {**scores(test["label"], [0] * len(test)), "note": "call every item Fake"},
        "reuters_substring": {
            **scores(test["label"], reuters_pred),
            "note": 'predict Real when the raw text contains "(Reuters)"',
        },
    }


def style_probe(train_text, test_text, y_train, y_test) -> dict:
    """A model that sees character shapes only: no words, no order, just casing,
    punctuation and typographic rhythm. If it matches the word model, the task is
    formatting."""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=20000, min_df=3)
    started = time.time()
    x_train = vectorizer.fit_transform(train_text.map(pipeline.prepare_input))
    x_test = vectorizer.transform(test_text.map(pipeline.prepare_input))
    model = LogisticRegression(max_iter=1000, random_state=SEED).fit(x_train, y_train)
    result = scores(y_test, model.predict(x_test))
    result["fit_seconds"] = round(time.time() - started, 1)
    result["note"] = "character 2-4 grams only: casing, punctuation and typographic shape, no words"
    return result


def run_split(data, dataset, name, model_names, save_models, models_dir) -> dict:
    text_col = DATASETS[dataset]["text"]
    train, test, description = make_split(data, dataset, name)
    print(f"\n== {dataset}/{name}: {description}")
    print(f"   train {len(train)} rows, test {len(test)} rows, test real share {test['label'].mean():.2f}")

    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, stop_words="english")
    started = time.time()
    x_train = vectorizer.fit_transform(train[text_col].map(pipeline.prepare_input))
    x_test = vectorizer.transform(test[text_col].map(pipeline.prepare_input))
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
                pickle.dump(model, handle)

    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)
        with open(models_dir / "vectorizer.pkl", "wb") as handle:
            pickle.dump(vectorizer, handle)
        print(f"   saved vectoriser and {len(model_names)} models to {models_dir}/")

    base = baselines(train, test, text_col)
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
    parser.add_argument("--dataset", default="isot", choices=list(DATASETS))
    parser.add_argument("--splits", nargs="+")
    parser.add_argument("--models", nargs="+", default=list(pipeline.MODEL_NAMES), choices=list(pipeline.MODEL_NAMES))
    parser.add_argument("--data", help="override the dataset path")
    parser.add_argument("--metrics", default="metrics.json")
    parser.add_argument("--models-dir", help="default models/<dataset>")
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--style-probe", action="store_true", help="also train the character n-gram model")
    parser.add_argument(
        "--style-probe-only",
        action="store_true",
        help="add the character n-gram score to an existing split entry without retraining the other models",
    )
    args = parser.parse_args()

    spec = DATASETS[args.dataset]
    splits = args.splits or list(spec["splits"])
    unknown = [s for s in splits if s not in spec["splits"]]
    if unknown:
        raise SystemExit(f"{args.dataset} has splits {spec['splits']}, not {unknown}")

    data_path = Path(args.data or spec["path"])
    if not data_path.exists():
        raise SystemExit(
            f"Missing {data_path}. Run scripts/prepare_data.py (ISOT) or scripts/prepare_liar.py (LIAR) first."
        )
    data = pd.read_csv(data_path, parse_dates=["date"] if "date" in pd.read_csv(data_path, nrows=0).columns else None)
    data = data.dropna(subset=["label"]).reset_index(drop=True)
    print(f"{len(data)} rows from {data_path} ({data_path.stat().st_size / 1e6:.1f} MB)")

    metrics_path = Path(args.metrics)
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    models_dir = Path(args.models_dir or f"models/{args.dataset}")

    if args.style_probe_only:
        for name in splits:
            key = f"{args.dataset}/{name}"
            if key not in metrics.get("splits", {}):
                raise SystemExit(f"no existing result for {key}, run the split first")
            text_col = spec["text"]
            train, test, _ = make_split(data, args.dataset, name)
            probe = style_probe(train[text_col], test[text_col], train["label"], test["label"])
            metrics["splits"][key]["style_probe"] = probe
            print(f"   {key} style probe (char only) acc {probe['accuracy']:.4f} bal {probe['balanced_accuracy']:.4f}")
        metrics["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"wrote {metrics_path}")
        return

    for name in splits:
        result = run_split(data, args.dataset, name, args.models, args.save_models, models_dir)
        if args.style_probe:
            text_col = spec["text"]
            train, test, _ = make_split(data, args.dataset, name)
            probe = style_probe(train[text_col], test[text_col], train["label"], test["label"])
            result["style_probe"] = probe
            print(f"   {'style probe (char only)':22s} acc {probe['accuracy']:.4f}  bal {probe['balanced_accuracy']:.4f}")
        metrics.setdefault("splits", {})[f"{args.dataset}/{name}"] = result

    meta = {
        "corpus": spec["corpus"],
        "path": str(data_path),
        "rows_used": int(len(data)),
        "label_counts": {str(k): int(v) for k, v in data["label"].value_counts().sort_index().items()},
    }
    if "date" in data.columns:
        meta["date_min"] = str(data["date"].min())[:10]
        meta["date_max"] = str(data["date"].max())[:10]
    if "speaker" in data.columns:
        meta["speakers"] = int(data["speaker"].nunique())
    metrics.setdefault("datasets", {})[args.dataset] = meta

    metrics["settings"] = {
        "seed": SEED,
        "max_features": MAX_FEATURES,
        "wire_marks": "stripped by pipeline.strip_wire_marks before vectorising",
        "text_path": "pipeline.prepare_input",
    }
    metrics["environment"] = {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "pandas": pd.__version__}
    metrics["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nwrote {metrics_path}")


if __name__ == "__main__":
    main()
