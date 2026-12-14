"""Web interface: score one article with every model side by side.

    python app.py     # then open http://127.0.0.1:5000
"""

from __future__ import annotations

from flask import Flask, render_template, request

import pipeline

app = Flask(__name__)
VECTORIZER, MODELS = pipeline.load_bundle("models/isot")


@app.route("/", methods=["GET", "POST"])
def index():
    text = ""
    results = None
    if request.method == "POST":
        text = (request.form.get("news") or "").strip()
        if text:
            results = pipeline.predict_all(VECTORIZER, MODELS, text)
    return render_template("index.html", text=text, results=results, names=pipeline.display_name)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
