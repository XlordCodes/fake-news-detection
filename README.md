# Fake news detection: the corpus was the model

This started as a fake news classifier that scored 99%. It was not detecting fake
news. It was detecting Reuters. This repo now proves that, and then measures what
is left when the publisher is taken out of the label.

## The finding

Three measurements on the ISOT corpus (44,898 articles, real = Reuters wire copy
2016-17, fake = 2016-17 fake news sites), each reproduced by a script in this repo:

1. **The section label alone scores 1.0000.** Every real article sits under
   `politicsNews` or `worldnews`, every fake one under `News`, `politics`,
   `left-news`, `US_News` or `Government News`. The two sets do not overlap, so a
   metadata field that records which section the article was filed in is a perfect
   label. `scripts/diagnose.py`.
2. **A model that cannot read words does as well as one that can.** Character 2-4
   grams, which see only casing, punctuation and typographic rhythm, score 0.9807
   on the random split. The best word model scores 0.9799. The task is formatting.
   `train.py --style-probe`.
3. **One string scores 0.9956.** 99.2% of the real articles contain `(Reuters)`,
   0.04% of the fake ones do. A rule that looks for that string beats every model
   trained on the text.

What the word models actually key on says the same thing. Most fake-indicating
tokens: `image`, `images`, `video`, `watch`, `breaking`, `wire`. Most
real-indicating tokens: `said`, `washington`, `wednesday`, `tuesday`, `friday`,
`reporters`, `minister`. One side is wire copy, the other is a 2016 blog. 21% of
all rows contain the string "featured image", a CMS artefact.

None of that is a bug in the models. It is what the corpus contains. A model can
only learn the label that is in the data, and here the label is the publisher.

## What is left when the publisher is removed

The second corpus is LIAR (Wang, ACL 2017): 12,755 short political statements, each
fact-checked by PolitiFact. Both classes are statements by the same 3,308 speakers
in the same venues, and the label comes from the fact checker, not from who
published it. The same pipeline, the same models, the same cleaning run on it.

The honest result: **0.6151 accuracy against a 0.5643 always-real baseline** on
LIAR's own test files, and **0.5884 against 0.5754** when no speaker appears in
both halves of the split. Five points of signal, one point of it when the model has
to generalise to speakers it has never seen. The character-shape probe still
matches or beats the word model at 0.6278, so most of what is left is style too.

That is the result. A bag-of-words model at this scale finds a little credibility
signal in the text and no more, and saying so is worth more than a 0.99 that came
from a dateline.

## Results

<!-- RESULTS:START -->
**ISOT**, ISOT fake and real news (real class is Reuters wire copy): 38,591 rows (17,396 fake, 21,195 real, published 2015-03-31 to 2018-02-19).

**LIAR**, LIAR (PolitiFact-checked statements, ACL 2017): 12,755 rows (5,636 fake, 7,119 real, 3308 speakers).

**ISOT, random 75/25 split (the old setup, kept for comparison).** random 75/25 split, stratified. 28,943 train / 9,648 test, test 55% real.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.9758 | 0.9748 | 0.9641 | 0.9855 | 0.9782 | 0.1 |
| multinomial_nb | 0.9236 | 0.9233 | 0.9198 | 0.9268 | 0.9302 | 0.0 |
| sgd_hinge | 0.9799 | 0.9791 | 0.9710 | 0.9872 | 0.9818 | 0.1 |
| random_forest | 0.9732 | 0.9721 | 0.9611 | 0.9830 | 0.9757 | 43.8 |
| *style probe: character 2-4 grams, no words* | *0.9807* | *0.9797* | *0.9699* | *0.9896* | *0.9826* | *75.8* |
| baseline: majority class | 0.5492 | 0.5000 | 0.0000 | 1.0000 | 0.7090 | - |
| baseline: always real | 0.5492 | 0.5000 | 0.0000 | 1.0000 | 0.7090 | - |
| baseline: always fake | 0.4508 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: reuters substring | 0.9956 | 0.9960 | 0.9993 | 0.9926 | 0.9960 | - |

**ISOT, later articles held out by date.** train before 2017-06-01, test on 2017-06-01 and after. 21,830 train / 16,760 test, test 80% real.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.9076 | 0.9335 | 0.9764 | 0.8906 | 0.9393 | 0.2 |
| multinomial_nb | 0.8692 | 0.8883 | 0.9200 | 0.8567 | 0.9131 | 0.0 |
| sgd_hinge | 0.9332 | 0.9502 | 0.9783 | 0.9221 | 0.9568 | 0.0 |
| random_forest | 0.8221 | 0.8813 | 0.9792 | 0.7835 | 0.8761 | 26.9 |
| baseline: majority class | 0.1976 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: always real | 0.8024 | 0.5000 | 0.0000 | 1.0000 | 0.8904 | - |
| baseline: always fake | 0.1976 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: reuters substring | 0.9942 | 0.9962 | 0.9997 | 0.9928 | 0.9963 | - |

**ISOT, unseen subject groups held out.** train and test on disjoint subject groups. 27,149 train / 11,442 test, test 87% real.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.9218 | 0.9379 | 0.9596 | 0.9162 | 0.9533 | 0.1 |
| multinomial_nb | 0.8761 | 0.8805 | 0.8865 | 0.8745 | 0.9249 | 0.0 |
| sgd_hinge | 0.9320 | 0.9423 | 0.9562 | 0.9285 | 0.9597 | 0.1 |
| random_forest | 0.8381 | 0.8879 | 0.9549 | 0.8209 | 0.8984 | 38.7 |
| baseline: majority class | 0.1278 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: always real | 0.8722 | 0.5000 | 0.0000 | 1.0000 | 0.9318 | - |
| baseline: always fake | 0.1278 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: reuters substring | 0.9988 | 0.9993 | 1.0000 | 0.9986 | 0.9993 | - |

**LIAR, its own train and test files.** LIAR's own train and test files (valid held out, unused). 10,213 train / 1,260 test, test 56% real.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.6151 | 0.5938 | 0.4281 | 0.7595 | 0.6901 | 0.0 |
| multinomial_nb | 0.6000 | 0.5707 | 0.3424 | 0.7989 | 0.6927 | 0.0 |
| sgd_hinge | 0.6063 | 0.5875 | 0.4408 | 0.7342 | 0.6779 | 0.0 |
| random_forest | 0.6000 | 0.5748 | 0.3789 | 0.7707 | 0.6850 | 8.5 |
| *style probe: character 2-4 grams, no words* | *0.6278* | *0.6081* | *0.4554* | *0.7609* | *0.6976* | *1.3* |
| baseline: majority class | 0.5643 | 0.5000 | 0.0000 | 1.0000 | 0.7215 | - |
| baseline: always real | 0.5643 | 0.5000 | 0.0000 | 1.0000 | 0.7215 | - |
| baseline: always fake | 0.4357 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: reuters substring | 0.4357 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |

**LIAR, all statements pooled, random 75/25.** all statements pooled, 75/25 stratified. 9,566 train / 3,189 test, test 56% real.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.6055 | 0.5879 | 0.4365 | 0.7393 | 0.6766 | 0.0 |
| multinomial_nb | 0.6124 | 0.5889 | 0.3868 | 0.7910 | 0.6950 | 0.0 |
| sgd_hinge | 0.6002 | 0.5856 | 0.4599 | 0.7112 | 0.6651 | 0.0 |
| random_forest | 0.6071 | 0.5886 | 0.4301 | 0.7472 | 0.6798 | 8.0 |
| *style probe: character 2-4 grams, no words* | *0.6130* | *0.5976* | *0.4649* | *0.7303* | *0.6781* | *1.3* |
| baseline: majority class | 0.5582 | 0.5000 | 0.0000 | 1.0000 | 0.7164 | - |
| baseline: always real | 0.5582 | 0.5000 | 0.0000 | 1.0000 | 0.7164 | - |
| baseline: always fake | 0.4418 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: reuters substring | 0.4418 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |

**LIAR, held out by speaker.** held out by speaker: no speaker appears in both sides. 8,683 train / 4,072 test, test 58% real.

| Model | Accuracy | Balanced acc | Recall fake | Recall real | F1 | Fit (s) |
|---|---|---|---|---|---|---|
| logistic_regression | 0.5884 | 0.5699 | 0.4471 | 0.6927 | 0.6595 | 0.0 |
| multinomial_nb | 0.5899 | 0.5635 | 0.3887 | 0.7384 | 0.6745 | 0.0 |
| sgd_hinge | 0.5820 | 0.5662 | 0.4615 | 0.6709 | 0.6488 | 0.0 |
| random_forest | 0.5720 | 0.5498 | 0.4031 | 0.6965 | 0.6519 | 6.8 |
| *style probe: character 2-4 grams, no words* | *0.5941* | *0.5768* | *0.4627* | *0.6910* | *0.6620* | *1.4* |
| baseline: majority class | 0.5754 | 0.5000 | 0.0000 | 1.0000 | 0.7305 | - |
| baseline: always real | 0.5754 | 0.5000 | 0.0000 | 1.0000 | 0.7305 | - |
| baseline: always fake | 0.4246 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |
| baseline: reuters substring | 0.4246 | 0.5000 | 1.0000 | 0.0000 | 0.0000 | - |

**Out of domain.** 6 real articles from BBC, the Guardian, NPR, Al Jazeera and The Hindu, published in December 2026, scored with the ISOT models trained on articles before 2017-06-01. Share called Real: logistic_regression 0%, multinomial_nb 50%, sgd_hinge 0%, random_forest 17%.
<!-- RESULTS:END -->

Every number above comes from `metrics.json`, written by an actual run of
`train.py`, `scripts/diagnose.py` and `scripts/ood_check.py`. The tables are
generated by `scripts/render_results.py`; nothing is typed by hand.

## Quickstart

```bash
git clone https://github.com/XlordCodes/fake-news-detection.git
cd fake-news-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# LIAR: the corpus with a fact-checker label (small, fast)
python scripts/prepare_liar.py
python train.py --dataset liar --splits official random by_speaker --style-probe --save-models
python predict.py --dataset liar --text "We have created 10 million new jobs in two years."

# ISOT: the corpus this project started on, kept as the before row
python scripts/prepare_data.py --download
python scripts/diagnose.py
python train.py --dataset isot --splits random temporal topic --style-probe
python scripts/ood_check.py
python app.py            # the article demo, http://127.0.0.1:5000
```

No download needed for a smoke test: `python train.py --dataset liar --data data/sample_liar.csv
--splits random --models logistic_regression --save-models`, or the same with
`--data data/sample.csv` for ISOT.

## Layout

| Path | What it is |
|---|---|
| `pipeline.py` | the only text path: wire-mark stripping, cleaning, model loading, prediction |
| `train.py` | trains and scores any dataset and split, writes `metrics.json`, `--style-probe` adds the character model |
| `scripts/diagnose.py` | the subject rule, the date rule, the top tokens, the CMS artefacts |
| `scripts/prepare_liar.py` | builds `data/liar.csv` from the LIAR zip, checksum pinned |
| `scripts/prepare_data.py` | builds `data/processed.csv` from the ISOT files, checksum pinned |
| `scripts/ood_check.py` | scores current non-wire articles with the ISOT models |
| `scripts/render_results.py` | rewrites the results block from `metrics.json` |
| `predict.py`, `app.py`, `templates/index.html` | CLI and Flask page over the saved models |
| `data/sample.csv`, `data/sample_liar.csv` | 1,000 and 500 row samples for smoke tests |
| `data/ood_real_news.csv` | 6 short excerpts from current reporting, every row Real, with URLs |
| `metrics.json` | every number in this README, from the last run |

## Data

**ISOT** (Ahmed, Traore, Saad, University of Victoria, 2017): 44,898 articles,
research use. Not redistributed here, 116 MB of CSV. `scripts/prepare_data.py
--download` fetches both files from an unofficial mirror and refuses to continue
unless the SHA-256 matches: `Fake.csv` `bebf8bcfe95678bf2c732bf413a2ce5f621af0102c82bf08083b2e5d3c693d0c`
(23,481 rows), `True.csv` `ba0844414a65dc6ae7402b8eee5306da24b6b56488d6767135af466c7dcb2775`
(21,417 rows). After dropping short rows and exact duplicates, 38,591 rows are used.

**LIAR** (Wang, "Liar, Liar Pants on Fire", ACL 2017): 12,807 statements with six
PolitiFact ratings. The zip ships its own terms: research use only, original
sources retain copyright, cite the paper. `scripts/prepare_liar.py` downloads it
from UCSB and checks the SHA-256 `611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7`.
12,755 statements survive the minimum-length filter. The six ratings are collapsed
to binary as true / mostly-true / half-true against barely-true / false /
pants-fire; the six-way label is kept in `data/liar.csv` so anyone can regroup it.

**What was dropped and why.** The earlier version also merged `bbc_news.csv` and
`fake2.csv`. Neither has a traceable source, and their labels (everything the BBC
publishes is real, everything in an unidentified `fake2` is fake) do not hold. The
speaker, job, state, party and historical fact-check counts in LIAR are never used
as features, because they would leak the label; they exist for the by-speaker split.

## Evaluation design

Three splits per dataset, each with its own vectoriser fitted on the training rows
only. Baselines sit in every table: the majority class, always-real, always-fake,
and the `(Reuters)` substring rule. The baselines read the raw text, including the
dateline the models never see, which is the point of showing them.

- **ISOT random**: what the old code did, kept so the difference is visible.
- **ISOT temporal**: train before 2017-06-01, test after.
- **ISOT topic**: whole subject groups held out, so the model is scored on sections
  it never saw.
- **LIAR official**: the corpus's own train and test files.
- **LIAR random**: all statements pooled, 75/25 stratified.
- **LIAR by speaker**: no speaker appears on both sides, so the model cannot learn
  a particular politician's phrasing.

A source-disjoint split is impossible on ISOT because the label is the source;
that is the reason the second corpus exists.

## Limitations

- LIAR statements are short claims, not articles. A model trained on them does not
  transfer to scoring a news article, and nothing here claims it does.
- The binary collapse treats "half-true" as true. It is a choice, not a fact, and
  the six-way labels are kept so it can be changed.
- Both corpora are US politics. Nothing here transfers to other languages, outlets
  or periods, and the out-of-domain row shows what happens.
- Bag-of-words at this scale finds about five points over a trivial rule on LIAR,
  one point when speakers are held out. Anything better needs features that model
  sourcing and claim structure, not term counts.
- The Flask page serves the ISOT models, because that is the article demo, and it
  says on the page that it detects wire style rather than truth.
- No licence file on the code. Add one before anyone else reuses it.

## What changed in this rewrite

- Removed the first pipeline: six scripts deleted from tracking and hidden in
  `.gitignore`, their template, and about 1.7 GiB of dense pickles built from them.
- One text path for training, the CLI and the app; the old code cleaned text one
  way when training and another when serving.
- `metrics.json` from a real run, a generated README table, and a script behind
  every diagnostic claim.
- Gradient boosting replaced by the linear baselines it was hiding: it had not
  finished after two minutes against 30 to 49 seconds for random forest, and scored
  below it.
- ISOT only, checksum pinned, with the diagnosis documented; LIAR added as the
  corpus where the label is not the publisher.
- `requirements.txt` pinned, verified by installing into a clean venv and running
  the quickstart from a fresh clone.
