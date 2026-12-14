"""Rewrite the results table in README.md from metrics.json.

The README table is generated, never typed: run this after train.py and
ood_check.py so the numbers in the README are the numbers from the last run.
"""

from __future__ import annotations

import json
from pathlib import Path

README = Path("README.md")
METRICS = Path("metrics.json")
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"

SPLIT_TITLES = {
    "random": "Random split (the old setup, kept for comparison)",
    "temporal": "Later articles held out by date",
    "topic": "Unseen subject groups held out",
}


def main() -> None:
    metrics = json.loads(METRICS.read_text())
    lines = []
    dataset = metrics.get("dataset", {})
    lines.append(
        f"{dataset.get('rows_used', 0):,} articles used "
        f"({dataset.get('label_counts', {}).get('0', 0):,} fake, "
        f"{dataset.get('label_counts', {}).get('1', 0):,} real), "
        f"published {dataset.get('date_min', '?')} to {dataset.get('date_max', '?')}."
    )
    lines.append("")

    for name, split in metrics.get("splits", {}).items():
        lines.append(f"**{SPLIT_TITLES.get(name, name)}.** {split['description']}. "
                     f"{split['rows']['train']:,} train / {split['rows']['test']:,} test rows.")
        lines.append("")
        lines.append("| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |")
        lines.append("|---|---|---|---|---|---|---|")
        for model, result in split["models"].items():
            lines.append(
                f"| {model} | {result['accuracy']:.4f} | {result['balanced_accuracy']:.4f} | "
                f"{result['recall_fake']:.4f} | {result['recall_real']:.4f} | {result['f1']:.4f} | "
                f"{result['fit_seconds']} |"
            )
        for base, result in split.get("baselines", {}).items():
            lines.append(
                f"| baseline: {base.replace('_', ' ')} | {result['accuracy']:.4f} | "
                f"{result['balanced_accuracy']:.4f} | {result['recall_fake']:.4f} | "
                f"{result['recall_real']:.4f} | {result['f1']:.4f} | - |"
            )
        lines.append("")

    ood = metrics.get("out_of_domain")
    if ood:
        calls = ", ".join(f"{k} {v:.0%}" for k, v in ood["accuracy_calling_real"].items())
        lines.append(f"**Out of domain.** {ood['rows']} real articles from BBC, the Guardian, NPR, "
                     f"Al Jazeera and The Hindu, published in December 2026, long after the training "
                     f"data. Share called Real: {calls}.")
        lines.append("")

    block = "\n".join(lines).rstrip()
    text = README.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"README.md needs {START} and {END} markers.")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(f"{head}{START}\n{block}\n{END}{tail}")
    print(f"updated the results block in {README}")


if __name__ == "__main__":
    main()
