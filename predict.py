"""Score one article from the command line.

    python predict.py --text "article text"
    python predict.py --file article.txt
    echo "article text" | python predict.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="article text to score")
    parser.add_argument("--file", help="read the article from a text file")
    parser.add_argument("--dataset", default="isot", choices=["isot", "liar"])
    parser.add_argument("--models-dir")
    args = parser.parse_args()

    if args.text:
        text = args.text
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    else:
        text = sys.stdin.read()
    if not text.strip():
        raise SystemExit("No text given.")

    vectorizer, models = pipeline.load_bundle(args.models_dir or f"models/{args.dataset}")
    results = pipeline.predict_all(vectorizer, models, text)
    print(f"{args.dataset} model, {len(text.split())} words in, "
          f"{len(pipeline.prepare_input(text).split())} tokens after cleaning\n")
    for name, result in results.items():
        p_real = "" if result["p_real"] is None else f"  p(real)={result['p_real']:.2f}"
        print(f"{pipeline.display_name(name):20s} {result['label']:5s}{p_real}")
    if args.dataset == "liar":
        print("\nA bag-of-words model on short claims: expect about 0.6 accuracy. See the README.")
    else:
        print("\nThis scores wire-service and topic style, not truth. See the README.")


if __name__ == "__main__":
    main()
