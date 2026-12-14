"""Build the modelling table from the ISOT fake/real news files.

The full corpus is not stored in this repo (Fake.csv and True.csv are 116 MB
together). This script either reads the two files from data/raw/ or downloads
them, then writes data/processed.csv with one row per article.

    python scripts/prepare_data.py --download
    python scripts/prepare_data.py --write-sample     # refresh data/sample.csv

Nothing here strips the wire datelines: that happens at model-input time in
pipeline.prepare_input, so the stored article stays as it was published and the
evaluation can still measure the "(Reuters)" shortcut.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED = Path("data/processed.csv")
SAMPLE = Path("data/sample.csv")
SEED = 42
MIN_WORDS = 20

# Unofficial mirror of the two ISOT files. The canonical source is the ISOT lab
# at the University of Victoria (and the Kaggle copy linked from the README);
# these URLs are used only so a fresh clone can rebuild the dataset in one
# command. The SHA-256 values below are the files this project was built on.
SOURCES = {
    "Fake.csv": (
        "https://raw.githubusercontent.com/Reinforz/Fake-News-detection-with-ISOT-Dataset/main/Fake.csv",
        23481,
        "bebf8bcfe95678bf2c732bf413a2ce5f621af0102c82bf08083b2e5d3c693d0c",
    ),
    "True.csv": (
        "https://raw.githubusercontent.com/Reinforz/Fake-News-detection-with-ISOT-Dataset/main/True.csv",
        21417,
        "ba0844414a65dc6ae7402b8eee5306da24b6b56488d6767135af466c7dcb2775",
    ),
}

DATE_FORMATS = ("%B %d, %Y", "%d-%b-%y", "%b %d, %Y", "%Y-%m-%d", "%d %B %Y")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, url: str, expected_sha: str) -> Path:
    target = RAW_DIR / name
    if target.exists():
        print(f"{target} already present")
    else:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
    actual = sha256(target)
    if expected_sha and actual != expected_sha:
        sys.exit(
            f"{target} does not match the expected SHA-256.\n  expected {expected_sha}\n  actual   {actual}"
        )
    return target


def parse_dates(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        missing = out.isna()
        if not missing.any():
            break
        parsed = pd.to_datetime(text[missing], format=fmt, errors="coerce")
        out.loc[missing] = parsed
    return out


def load_raw() -> pd.DataFrame:
    frames = []
    for name, label in (("Fake.csv", 0), ("True.csv", 1)):
        path = RAW_DIR / name
        if not path.exists():
            sys.exit(f"Missing {path}. Run with --download, or put the file there yourself.")
        frame = pd.read_csv(path)
        frame["label"] = label
        frame["corpus"] = name.replace(".csv", "").lower()
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["text"] = (data["title"].fillna("") + ". " + data["text"].fillna("")).str.strip()
    data["subject"] = data["subject"].fillna("unknown").str.strip()
    data["date"] = parse_dates(data["date"])
    return data[["text", "label", "subject", "date", "corpus"]]


def build() -> pd.DataFrame:
    data = load_raw()
    raw_rows = len(data)
    data = data[data["text"].str.split().str.len() >= MIN_WORDS]
    short_dropped = raw_rows - len(data)
    data = data.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(
        f"{raw_rows} rows read, {short_dropped} under {MIN_WORDS} words dropped, "
        f"{raw_rows - short_dropped - len(data)} duplicate articles dropped, {len(data)} kept"
    )
    print(f"labels: {data['label'].value_counts().sort_index().to_dict()}")
    dated = data["date"].notna().sum()
    print(f"dates parsed for {dated} of {len(data)} rows ({data['date'].min()} to {data['date'].max()})")
    return data


def write_sample(data: pd.DataFrame, per_class: int) -> None:
    parts = [group.sample(min(per_class, len(group)), random_state=SEED) for _, group in data.groupby("label")]
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.to_csv(SAMPLE, index=False)
    print(f"wrote {SAMPLE} ({len(sample)} rows, {SAMPLE.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="download the two ISOT files into data/raw/")
    parser.add_argument("--write-sample", action="store_true", help="also refresh the committed data/sample.csv")
    parser.add_argument("--sample-per-class", type=int, default=500)
    args = parser.parse_args()

    if args.download:
        for name, (url, _rows, sha) in SOURCES.items():
            download(name, url, sha)

    data = build()
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED, index=False)
    print(f"wrote {PROCESSED} ({PROCESSED.stat().st_size / 1e6:.1f} MB)")

    if args.write_sample:
        write_sample(data, args.sample_per_class)


if __name__ == "__main__":
    main()
