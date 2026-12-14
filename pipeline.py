"""Shared text handling and model loading.

Every prediction path in this repo goes through this module: the CLI, the web
app and the evaluation all call the same two functions, in the same order. The
previous version of this project had two different cleaners, one for training
and one for serving, so the model that was scored was not the model that ran.
"""

from __future__ import annotations

import pickle
import re
import string
from pathlib import Path

# A Reuters dateline: "WASHINGTON (Reuters) - ", "LONDON (Reuters) - ".
_DATELINE = re.compile(
    r"^\s*[A-Z][A-Za-z .,'/-]{0,40}?\(reuters\)\s*[-\u2013\u2014]\s*", re.IGNORECASE
)

MODEL_NAMES = (
    "logistic_regression",
    "multinomial_nb",
    "sgd_hinge",
    "random_forest",
)

LABELS = {0: "Fake", 1: "Real"}

# What the page and the CLI call each model.
DISPLAY_NAMES = {
    "logistic_regression": "Logistic regression",
    "multinomial_nb": "Naive Bayes",
    "sgd_hinge": "Linear SVM",
    "random_forest": "Random forest",
}


def display_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def strip_wire_marks(text: str) -> str:
    """Remove the wire-service fingerprints from an article.

    In the ISOT corpus 99.2% of the real articles contain the string
    "(Reuters)" and 0.04% of the fake ones do, so a rule that looks for that
    one string scores 99.6% on the full corpus. Nothing about truth is being
    learned from it, so it is removed before the text reaches the vectoriser.
    """
    text = _DATELINE.sub("", text or "")
    text = re.sub(r"\(reuters\)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\breuters\b", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """Normalise an article for the TF-IDF vectoriser."""
    text = (text or "").lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub("[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare_input(text: str) -> str:
    """The single text path used for training, the CLI and the web app."""
    return clean_text(strip_wire_marks(text))


def load_bundle(models_dir: str | Path = "models"):
    """Load the saved vectoriser and models written by train.py."""
    models_dir = Path(models_dir)
    vectorizer_path = models_dir / "vectorizer.pkl"
    if not vectorizer_path.exists():
        raise SystemExit(
            f"No trained model at {vectorizer_path}. Run `python train.py --save-models` first."
        )
    with open(vectorizer_path, "rb") as handle:
        vectorizer = pickle.load(handle)
    models = {}
    for name in MODEL_NAMES:
        path = models_dir / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as handle:
                models[name] = pickle.load(handle)
    if not models:
        raise SystemExit(f"No model files found in {models_dir}.")
    return vectorizer, models


def predict_all(vectorizer, models, text: str) -> dict:
    """Score one article with every loaded model."""
    prepared = prepare_input(text)
    if not prepared:
        return {}
    matrix = vectorizer.transform([prepared])
    results = {}
    for name, model in models.items():
        label = LABELS[int(model.predict(matrix)[0])]
        p_real = None
        margin = None
        if hasattr(model, "predict_proba"):
            p_real = round(float(model.predict_proba(matrix)[0][1]), 3)
        elif hasattr(model, "decision_function"):
            # A hinge-loss SVM has no probability; its signed distance to the
            # boundary is the honest number to show instead.
            margin = round(float(model.decision_function(matrix)[0]), 3)
        results[name] = {"label": label, "p_real": p_real, "margin": margin}
    return results
