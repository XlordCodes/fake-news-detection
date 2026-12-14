"""Reproduce the diagnosis: how much of the ISOT task is the publisher.

Writes into metrics.json under "diagnosis", next to the model results, so every
claim in the README has a script behind it.

    python scripts/diagnose.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402

DATA = Path("data/processed.csv")
METRICS = Path("metrics.json")
MARKERS = ["featured image", "image via", "read more", "21st century wire", "infowars"]


def main() -> None:
    data = pd.read_csv(DATA, parse_dates=["date"])
    print(f"{len(data)} rows")

    # 1) the metadata field: does the section label the article?
    subject_label = data.groupby("subject")["label"].agg(lambda s: s.mode()[0])
    subject_acc = accuracy_score(data["label"], data["subject"].map(subject_label))
    subjects = {str(k): sorted(set(data.loc[data["subject"] == k, "label"])) for k in data["subject"].unique()}
    print(f"subject-only rule accuracy: {subject_acc:.4f}")

    # 2) the date: majority label per month
    dated = data.dropna(subset=["date"]).copy()
    dated["month"] = dated["date"].dt.to_period("M")
    month_label = dated.groupby("month")["label"].agg(lambda s: s.mode()[0])
    date_acc = accuracy_score(dated["label"], dated["month"].map(month_label))
    by_year = {int(y): round(float(g["label"].mean()), 3) for y, g in dated.groupby(dated["date"].dt.year)}
    print(f"date-month rule accuracy: {date_acc:.4f}")

    # 3) what the word model keys on
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    matrix = vectorizer.fit_transform(data["text"].map(pipeline.prepare_input))
    model = LogisticRegression(max_iter=1000, random_state=42).fit(matrix, data["label"])
    names = np.array(vectorizer.get_feature_names_out())
    order = np.argsort(model.coef_[0])
    top_fake = names[order[:15]].tolist()
    top_real = names[order[-15:]][::-1].tolist()
    print("fake-indicating:", ", ".join(top_fake))
    print("real-indicating:", ", ".join(top_real))

    # 4) publishing artefacts and duplicate headlines
    low = data["text"].str.lower()
    marker_share = {m: round(float(low.str.contains(m, regex=False).mean()), 4) for m in MARKERS}
    head_dupes = int(data["text"].str[:70].str.lower().duplicated().sum())

    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics.setdefault("diagnosis", {})["isot"] = {
        "subject_only_rule_accuracy": round(float(subject_acc), 4),
        "subject_labels": subjects,
        "date_month_rule_accuracy": round(float(date_acc), 4),
        "fake_share_by_year": by_year,
        "top_fake_tokens": top_fake,
        "top_real_tokens": top_real,
        "publishing_artefact_share": marker_share,
        "repeated_first_70_chars": head_dupes,
    }
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {METRICS}")


if __name__ == "__main__":
    main()
