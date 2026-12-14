"""Check the trained models on current articles from non-wire outlets.

data/ood_real_news.csv holds short excerpts from real reporting published after
the training data (2017) by outlets that are not Reuters. Every row is labelled
Real. This is the check that shows what the headline accuracy does not measure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402

OOD = Path("data/ood_real_news.csv")
METRICS = Path("metrics.json")


def main() -> None:
    data = pd.read_csv(OOD)
    vectorizer, models = pipeline.load_bundle("models/isot")
    rows = []
    correct = {name: 0 for name in models}
    for record in data.itertuples():
        results = pipeline.predict_all(vectorizer, models, record.text)
        row = {"outlet": record.outlet, "url": record.url, "verdicts": {}}
        for name, result in results.items():
            row["verdicts"][name] = result["label"]
            if result["label"] == "Real":
                correct[name] += 1
        rows.append(row)
        verdicts = ", ".join(f"{n}={r['label']}" for n, r in results.items())
        print(f"{record.outlet:14s} {verdicts}")

    accuracy = {name: round(hits / len(data), 4) for name, hits in correct.items()}
    print(f"\nreal articles called Real: {accuracy}")

    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics["out_of_domain"] = {
        "note": "real reporting from non-wire outlets, published after the training data; every row is Real",
        "rows": len(data),
        "accuracy_calling_real": accuracy,
        "items": rows,
    }
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {METRICS}")


if __name__ == "__main__":
    main()
