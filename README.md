# Fake news detection (ISOT)

TF-IDF features and four classifiers trained on the ISOT fake/real news corpus, a
Flask page that scores one article with all four side by side, and a CLI for the
same thing. The interesting part of this repo is not the accuracy, it is what the
accuracy turned out to measure.

## What the number actually measures

Both earlier versions of this project reported about 99% accuracy. Almost all of
that came from one string. In ISOT, 99.2% of the real articles contain
`(Reuters)` and 0.04% of the fake ones do, so a rule that only looks for that
string scores **0.9960** on the full corpus, better than any model trained on the
text. The models were learning wire-service formatting, not truth.

Two changes follow from that:

- The dateline and the `Reuters` token are removed from the article before it
  reaches the vectoriser (`pipeline.strip_wire_marks`). The shortcut baseline is
  still printed next to the models so the gap stays visible.
- Articles are held out by date and by subject group as well as at random, so a
  model cannot score well by memorising the corpus it was trained on.

The honest number is lower. It also does not transfer: on real reporting from BBC,
the Guardian, NPR, Al Jazeera and The Hindu published in December 2026, years after
the training data, the models call between 0% and 50% of it Real, and the two strongest models on the
held-out splits call none of it Real. This is a style
classifier for 2016-17 political news, not a fact checker, and the results table
below says so.

## Results

<!-- RESULTS:START -->
38,591 articles used (17,396 fake, 21,195 real), published 2015-03-31 to 2018-02-19.

**Random split (the old setup, kept for comparison).** random 75/25 split, stratified. 28,943 train / 9,648 test rows.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.9758 | 0.9748 | 0.9641 | 0.9855 | 0.9782 | 0.1 |
| multinomial_nb | 0.9236 | 0.9233 | 0.9198 | 0.9268 | 0.9302 | 0.0 |
| sgd_hinge | 0.9799 | 0.9791 | 0.9710 | 0.9872 | 0.9818 | 0.1 |
| random_forest | 0.9732 | 0.9721 | 0.9611 | 0.9830 | 0.9757 | 48.6 |
| baseline: majority class | 0.5492 | 0.5000 | 0.0000 | 1.0000 | 0.7090 | - |
| baseline: always real | 0.5492 | 0.5000 | 0.0000 | 1.0000 | 0.7090 | - |
| baseline: reuters substring | 0.9956 | 0.9960 | 0.9993 | 0.9926 | 0.9960 | - |

**Later articles held out by date.** train before 2017-06-01, test on 2017-06-01 and after. 21,830 train / 16,760 test rows.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.9076 | 0.9335 | 0.9764 | 0.8906 | 0.9393 | 0.3 |
| multinomial_nb | 0.8692 | 0.8883 | 0.9200 | 0.8567 | 0.9131 | 0.0 |
| sgd_hinge | 0.9332 | 0.9502 | 0.9783 | 0.9221 | 0.9568 | 0.1 |
| random_forest | 0.8221 | 0.8813 | 0.9792 | 0.7835 | 0.8761 | 29.6 |
| baseline: majority class | 0.1976 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: always real | 0.8024 | 0.5000 | 0.0000 | 1.0000 | 0.8904 | - |
| baseline: reuters substring | 0.9942 | 0.9962 | 0.9997 | 0.9928 | 0.9963 | - |

**Unseen subject groups held out.** train and test on disjoint subject groups: left-news, Middle-east, US_News, worldnews. 27,149 train / 11,442 test rows.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.9218 | 0.9379 | 0.9596 | 0.9162 | 0.9533 | 0.2 |
| multinomial_nb | 0.8761 | 0.8805 | 0.8865 | 0.8745 | 0.9249 | 0.0 |
| sgd_hinge | 0.9320 | 0.9423 | 0.9562 | 0.9285 | 0.9597 | 0.1 |
| random_forest | 0.8381 | 0.8879 | 0.9549 | 0.8209 | 0.8984 | 42.3 |
| baseline: majority class | 0.1278 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: always real | 0.8722 | 0.5000 | 0.0000 | 1.0000 | 0.9318 | - |
| baseline: reuters substring | 0.9988 | 0.9993 | 1.0000 | 0.9986 | 0.9993 | - |

**Out of domain.** 6 real articles from BBC, the Guardian, NPR, Al Jazeera and The Hindu, published in December 2026, long after the training data. Share called Real: logistic_regression 0%, multinomial_nb 50%, sgd_hinge 0%, random_forest 17%.
<!-- RESULTS:END -->

`metrics.json` is written by an actual run of `train.py` and `scripts/ood_check.py`.
The table above is generated from it by `scripts/render_results.py`, never typed.

## Quickstart

```bash
git clone https://github.com/XlordCodes/fake-news-detection.git
cd fake-news-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_data.py --download     # fetches the 116 MB corpus into data/raw/
python train.py --splits random temporal topic --save-models
python app.py                                 # http://127.0.0.1:5000
```

Score a single article from the terminal:

```bash
python predict.py --text "paste an article here"
```

Smoke test with no download, using the committed 1,000-row sample:

```bash
python train.py --splits random --models logistic_regression sgd_hinge \
    --data data/sample.csv --save-models
python predict.py --text "..."
```

## Layout

| Path | What it is |
|---|---|
| `pipeline.py` | the only text path: wire-mark stripping, cleaning, model loading, prediction |
| `train.py` | trains and scores the models for each split, writes `metrics.json` |
| `predict.py` | score one article from the command line |
| `app.py`, `templates/index.html` | Flask page showing all four models |
| `scripts/prepare_data.py` | builds `data/processed.csv` from the raw corpus, checksums the inputs |
| `scripts/ood_check.py` | scores current non-wire articles, writes the out-of-domain result |
| `scripts/render_results.py` | rewrites the results block above from `metrics.json` |
| `data/sample.csv` | 1,000 articles, 500 per class, seed 42, for smoke tests |
| `data/ood_real_news.csv` | 6 short excerpts from current reporting, every row Real, with URLs |
| `metrics.json` | every number quoted here, from the last run |

## Data

ISOT fake and real news dataset, Ahmed, Traore and Saad (University of Victoria,
2017): 44,898 articles. The real class is Reuters wire copy from 2016-17, the fake
class is articles from sites flagged by PolitiFact and Wikipedia over the same
period. Published for research use; see the ISOT lab page and the Kaggle copy for
the terms. The full corpus is not redistributed here, because the two CSVs are
116 MB together.

`scripts/prepare_data.py --download` fetches the two files from an unofficial
mirror and refuses to continue unless their SHA-256 matches the copies this repo
was built against:

| File | Rows | SHA-256 |
|---|---|---|
| `Fake.csv` | 23,481 | `bebf8bcfe95678bf2c732bf413a2ce5f621af0102c82bf08083b2e5d3c693d0c` |
| `True.csv` | 21,417 | `ba0844414a65dc6ae7402b8eee5306da24b6b56488d6767135af466c7dcb2775` |

After dropping articles under 20 words and exact duplicates, 38,591 rows are used
(17,396 fake, 21,195 real), dated 2015-03-31 to 2018-02-19.

The previous version also merged in `bbc_news.csv` and `fake2.csv`. Neither file
exists in the repo, neither has a recorded source anywhere, and their labels
(everything from the BBC is real, everything in an unidentified `fake2` is fake)
do not hold. They are gone, and the dataset is ISOT only.

## Evaluation design

Three splits, each trained from scratch with its own vectoriser fitted on the
training rows only:

- **random**: 75/25 stratified. This is what the old code did, kept so the
  difference is visible.
- **temporal**: train on articles published before 2017-06-01, test on everything
  from that date onward.
- **topic**: hold out whole subject groups (`left-news`, `Middle-east`, `US_News`,
  `worldnews`) so the model is scored on topics it never saw.

A source-disjoint split is not possible on this corpus: the label *is* the source,
so splitting by source would mean training on one class and testing on the other.
The temporal and topic splits are the closest available test of whether anything
generalises.

Each split also reports three baselines on the same test rows: the majority class,
"call everything Real", and the `(Reuters)` substring rule. The baselines read the
raw article, including its dateline, which is exactly why the gap between the
substring rule and the models is the first thing to look at in the table.

## Limitations

- The corpus is 2016-17 US political news. Nothing here transfers to other
  languages, outlets or periods, and the out-of-domain row in the results shows it.
- Accuracy alone is misleading on these splits, which are not balanced: the table
  reports balanced accuracy and per-class recall for that reason.
- The `subject` column is used to build the topic split and is never a model
  feature.
- `data/sample.csv` is for smoke tests. Do not report numbers from it.
- Random forest is the slowest model and the weakest on both held-out splits. It is
  kept because the page shows all four, not because it earns its place.
- No licence file. Add one before anyone else is expected to reuse the code.

## What changed in this rewrite

- Removed the first pipeline: six scripts that had been deleted from tracking and
  hidden in `.gitignore`, the single-result template that belonged to them, and
  about 1.7 GiB of dense pickles built from them.
- One text path for training, the CLI and the app. The old code cleaned text one
  way when training and another way when serving, so the scored model and the
  shipped model were different models.
- `requirements.txt`, pinned, verified by installing into a clean venv and running
  `prepare_data.py`, `train.py`, `predict.py` and `app.py` from a fresh clone.
- `metrics.json` plus a generated README table, replacing numbers that were never
  recorded anywhere.
- Gradient boosting replaced by the linear baselines it was hiding: it had not
  finished after two minutes, against 30 to 49 seconds for random forest, and it
  scored below it.
- The dataset is ISOT only, with checksums and a documented rebuild.
