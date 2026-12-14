"""Rewrite the results block in README.md from metrics.json.

The README tables are generated, never typed: run this after train.py,
scripts/diagnose.py and scripts/ood_check.py.
"""

from __future__ import annotations

import json
from pathlib import Path

README = Path("README.md")
METRICS = Path("metrics.json")
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"

TITLES = {
    "isot/random": "ISOT, random 75/25 split (the old setup, kept for comparison)",
    "isot/temporal": "ISOT, later articles held out by date",
    "isot/topic": "ISOT, unseen subject groups held out",
    "liar/official": "LIAR, its own train and test files",
    "liar/random": "LIAR, all statements pooled, random 75/25",
    "liar/by_speaker": "LIAR, held out by speaker",
}


def table(split: dict) -> list[str]:
    lines = ["| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |", "|---|---|---|---|---|---|---|"]
    for model, r in split["models"].items():
        lines.append(
            f"| {model} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | {r['recall_fake']:.4f} | "
            f"{r['recall_real']:.4f} | {r['f1']:.4f} | {r['fit_seconds']} |"
        )
    probe = split.get("style_probe")
    if probe:
        lines.append(
            f"| *style probe: character 2-4 grams, no words* | *{probe['accuracy']:.4f}* | "
            f"*{probe['balanced_accuracy']:.4f}* | *{probe['recall_fake']:.4f}* | *{probe['recall_real']:.4f}* | "
            f"*{probe['f1']:.4f}* | *{probe['fit_seconds']}* |"
        )
    for name, r in split.get("baselines", {}).items():
        lines.append(
            f"| baseline: {name.replace('_', ' ')} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | "
            f"{r['recall_fake']:.4f} | {r['recall_real']:.4f} | {r['f1']:.4f} | - |"
        )
    return lines


def main() -> None:
    metrics = json.loads(METRICS.read_text())
    lines = []

    for dataset in ("isot", "liar"):
        meta = metrics.get("datasets", {}).get(dataset)
        if not meta:
            continue
        counts = meta["label_counts"]
        extra = ""
        if meta.get("date_min"):
            extra = f", published {meta['date_min']} to {meta['date_max']}"
        if meta.get("speakers"):
            extra = f", {meta['speakers']} speakers"
        lines.append(
            f"**{dataset.upper()}**, {meta['corpus']}: {meta['rows_used']:,} rows "
            f"({counts.get('0', 0):,} fake, {counts.get('1', 0):,} real{extra})."
        )
        lines.append("")

    for key, title in TITLES.items():
        split = metrics.get("splits", {}).get(key)
        if not split:
            continue
        lines.append(
            f"**{title}.** {split['description']}. {split['rows']['train']:,} train / "
            f"{split['rows']['test']:,} test, test {split['test_real_share']:.0%} real."
        )
        lines.append("")
        lines.extend(table(split))
        lines.append("")

    ood = metrics.get("out_of_domain")
    if ood:
        calls = ", ".join(f"{k} {v:.0%}" for k, v in ood["accuracy_calling_real"].items())
        lines.append(
            f"**Out of domain.** {ood['rows']} real articles from BBC, the Guardian, NPR, Al Jazeera and The Hindu, "
            f"published in December 2026, scored with the ISOT models trained on articles before 2017-06-01. "
            f"Share called Real: {calls}."
        )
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
