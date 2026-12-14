"""Build the LIAR statement table.

LIAR (Wang, "Liar, Liar Pants on Fire", ACL 2017) is a set of 12,807 short
political statements, each fact-checked by PolitiFact. Both classes come from the
same speakers in the same venues, and the label comes from the fact checker, not
from the publisher, which is why it is the corpus used here.

    python scripts/prepare_liar.py

The zip ships a README with the terms: research use only, original sources retain
copyright, cite the ACL paper.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/liar_dataset.zip")
OUT = Path("data/liar.csv")
SAMPLE = Path("data/sample_liar.csv")
SEED = 42
URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
SHA256 = "611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7"

# The usual binary collapse of the six PolitiFact ratings, written out so anyone
# can regroup them differently.
LABEL_MAP = {
    "true": 1,
    "mostly-true": 1,
    "half-true": 1,
    "barely-true": 0,
    "false": 0,
    "pants-fire": 0,
}

COLUMNS = [
    "id", "label6", "statement", "subjects", "speaker", "job", "state", "party",
    "barely_true_count", "false_count", "half_true_count", "mostly_true_count",
    "pants_on_fire_count", "context",
]


def fetch() -> Path:
    if RAW.exists():
        print(f"{RAW} already present")
    else:
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response, open(RAW, "wb") as out:
            out.write(response.read())
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"{RAW} does not match the expected SHA-256\n  expected {SHA256}\n  actual   {digest}")
    return RAW


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-sample", action="store_true")
    parser.add_argument("--sample-per-class", type=int, default=250)
    args = parser.parse_args()

    path = fetch()
    frames = []
    with zipfile.ZipFile(path) as archive:
        for split in ("train", "valid", "test"):
            with archive.open(f"{split}.tsv") as handle:
                frame = pd.read_csv(io.BytesIO(handle.read()), sep="\t", header=None, names=COLUMNS)
            frame["split"] = split
            frames.append(frame)
    data = pd.concat(frames, ignore_index=True)

    unknown = set(data["label6"]) - set(LABEL_MAP)
    if unknown:
        sys.exit(f"unexpected labels: {unknown}")
    data["label"] = data["label6"].map(LABEL_MAP)
    data["statement"] = data["statement"].str.strip()
    data = data[data["statement"].str.split().str.len() >= 4].reset_index(drop=True)

    print(f"{len(data)} statements, labels {data['label'].value_counts().sort_index().to_dict()}")
    print("six-way:", data["label6"].value_counts().to_dict())
    print(f"speakers: {data['speaker'].nunique()}, splits: {data['split'].value_counts().to_dict()}")

    keep = ["id", "statement", "label", "label6", "subjects", "speaker", "job", "state", "party", "context", "split"]
    data[keep].to_csv(OUT, index=False)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")

    if args.write_sample:
        parts = [g.sample(min(args.sample_per_class, len(g)), random_state=SEED) for _, g in data.groupby("label")]
        sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
        sample[keep].to_csv(SAMPLE, index=False)
        print(f"wrote {SAMPLE} ({len(sample)} rows, {SAMPLE.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
