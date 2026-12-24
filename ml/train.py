"""Train the email status classifier and write a versioned model folder.

Usage:
    python -m ml.train                          # writes models/email_status/
    python -m ml.train --out /tmp/candidate     # write somewhere else

What it does:
 1. Loads ml/data/train.jsonl and the held-out ml/data/test.jsonl.
 2. Picks the regularisation strength on a validation split made of whole
    groups of emails the model never saw while fitting (the test set is not
    used for any choice).
 3. Fits the final model on all training data, exports it as JSON.
 4. Scores the exported JSON model on the test set, and also scores the
    existing rule-based engine on the same emails for comparison.
 5. Writes model.json and metadata.json (data hashes, settings, library
    versions and every metric) so the model can be traced and reproduced.
"""

import argparse
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from app.ai import heuristics
from ml.model import FORMAT_VERSION, EmailStatusModel

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_FILE = DATA_DIR / "train.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"
DEFAULT_OUT = ROOT / "models" / "email_status"

LABELS = ["Assessment", "Interview", "Offer", "Other", "Rejected"]
CANDIDATE_C = [1.0, 10.0, 100.0]
DEFAULT_SEED = 42

LIMITATIONS = (
    "Trained on synthetic emails built from templates, so it has only seen "
    "English text in the styles written for it. The hand-written test set is "
    "small (50 emails): each email is 2 points of accuracy. The rule-based "
    "engine scores low on it partly because the test emails avoid its fixed "
    "keyword lists, and both the training templates and the test emails were "
    "written by the same person, so the score is likely higher than on real "
    "inbox emails. It reads one email at a time and cannot tell if the email is "
    "about a different job than the one being tracked. Use it to suggest a "
    "status, never to change one without a person confirming."
)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_pipeline_parts(c_value: float, seed: int):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=True,
    )
    classifier = LogisticRegression(C=c_value, max_iter=2000, random_state=seed)
    return vectorizer, classifier


def fit(rows: list[dict], c_value: float, seed: int):
    vectorizer, classifier = build_pipeline_parts(c_value, seed)
    matrix = vectorizer.fit_transform([row["text"] for row in rows])
    classifier.fit(matrix, [row["label"] for row in rows])
    return vectorizer, classifier


def export_model(vectorizer, classifier) -> dict:
    """Turn the fitted scikit-learn objects into the JSON model format."""
    if list(classifier.classes_) != LABELS:
        raise ValueError(f"unexpected labels: {list(classifier.classes_)}")

    terms = [None] * len(vectorizer.vocabulary_)
    for term, number in vectorizer.vocabulary_.items():
        terms[number] = term

    return {
        "format": FORMAT_VERSION,
        "labels": LABELS,
        "fallback_label": "Other",
        "terms": terms,
        "idf": [round(float(value), 12) for value in vectorizer.idf_],
        # One row per term, one value per label.
        "weights": [
            [round(float(value), 12) for value in row]
            for row in classifier.coef_.T
        ],
        "intercept": [round(float(value), 12) for value in classifier.intercept_],
    }


def score(predicted: list[str], actual: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, zero_division=0
    )
    macro = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, average="macro", zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 4),
        "macro_f1": round(float(macro[2]), 4),
        "per_class": {
            label: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": {
            "labels": LABELS,
            "rows_are_actual_columns_are_predicted": confusion_matrix(
                actual, predicted, labels=LABELS
            ).tolist(),
        },
        "examples": len(actual),
    }


def rules_prediction(text: str) -> str:
    """What the existing rule-based engine says, as one of the labels."""
    status = heuristics.analyse_email(text)["suggested_status"]
    return status if status in LABELS else "Other"


def run_training(out_dir: Path, seed: int = DEFAULT_SEED) -> dict:
    train_rows = load_rows(TRAIN_FILE)
    test_rows = load_rows(TEST_FILE)

    # --- choose C using groups of emails that are not used for fitting
    fit_rows = [r for r in train_rows if not r["validation_only"]]
    validation_rows = [r for r in train_rows if r["validation_only"]]
    validation_scores = {}
    for c_value in CANDIDATE_C:
        vectorizer, classifier = fit(fit_rows, c_value, seed)
        predicted = classifier.predict(
            vectorizer.transform([r["text"] for r in validation_rows])
        )
        validation_scores[str(c_value)] = score(
            list(predicted), [r["label"] for r in validation_rows]
        )["macro_f1"]
    best_c = max(CANDIDATE_C, key=lambda c: (validation_scores[str(c)], -c))

    # --- final model on all training data, exported to JSON
    vectorizer, classifier = fit(train_rows, best_c, seed)
    exported = export_model(vectorizer, classifier)
    model = EmailStatusModel.from_dict(exported)

    # --- the exported model is what ships, so it is what gets scored
    test_texts = [r["text"] for r in test_rows]
    test_labels = [r["label"] for r in test_rows]
    model_metrics = score([model.predict(t).label for t in test_texts], test_labels)
    rules_metrics = score([rules_prediction(t) for t in test_texts], test_labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.json"
    model_path.write_text(
        json.dumps(exported, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    data_hash = sha256_of(TRAIN_FILE)[:8]
    metadata = {
        "name": "email_status",
        "version": f"{datetime.now(UTC):%Y%m%d}-{data_hash}",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": "Predict the application status an email suggests",
        "labels": LABELS,
        "model_type": "TF-IDF (1-2 word pairs) + multinomial logistic regression",
        "format_version": FORMAT_VERSION,
        "hyperparameters": {
            "C": best_c, "ngram_range": [1, 2], "min_df": 2,
            "sublinear_tf": True, "seed": seed,
            "candidate_C": CANDIDATE_C,
        },
        "data": {
            "train_file": "ml/data/train.jsonl",
            "train_sha256": sha256_of(TRAIN_FILE),
            "train_examples": len(train_rows),
            "test_file": "ml/data/test.jsonl",
            "test_sha256": sha256_of(TEST_FILE),
            "test_examples": len(test_rows),
            "train_type": "synthetic (generated from templates)",
            "test_type": "hand-written, different wording",
        },
        "model_file": {
            "path": "model.json",
            "sha256": sha256_of(model_path),
            "terms": len(exported["terms"]),
        },
        "validation_macro_f1_by_C": validation_scores,
        "test_metrics": model_metrics,
        "baseline_rules_test_metrics": rules_metrics,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "limitations": LIMITATIONS,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def _engine_row(name: str, metrics: dict) -> str:
    accuracy = metrics["accuracy"] * 100
    macro_f1 = metrics["macro_f1"] * 100
    return f"| {name} | {accuracy:.0f}% | {macro_f1:.0f}% |"


def render(metadata: dict) -> str:
    model = metadata["test_metrics"]
    rules = metadata["baseline_rules_test_metrics"]
    lines = [
        f"Model {metadata['name']} {metadata['version']}",
        f"Chosen C={metadata['hyperparameters']['C']} "
        f"(validation macro F1 by C: {metadata['validation_macro_f1_by_C']})",
        f"Trained on {metadata['data']['train_examples']} emails, "
        f"tested on {metadata['data']['test_examples']} hand-written emails.",
        "",
        "| Engine | Accuracy | Macro F1 |",
        "|---|---|---|",
        _engine_row("Trained model", model),
        _engine_row("Rule-based engine", rules),
        "",
        "| Class | Precision | Recall | F1 | Emails |",
        "|---|---|---|---|---|",
    ]
    for label, values in model["per_class"].items():
        lines.append(
            f"| {label} | {values['precision'] * 100:.0f}% "
            f"| {values['recall'] * 100:.0f}% | {values['f1'] * 100:.0f}% "
            f"| {values['support']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output folder")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--track", action="store_true", help="record this run with MLflow"
    )
    parser.add_argument(
        "--tracking-uri", default=None,
        help="MLflow tracking URI (default: ./mlflow.db)",
    )
    args = parser.parse_args(argv)

    metadata = run_training(Path(args.out), args.seed)
    print(render(metadata))
    print(f"\nWrote model.json and metadata.json to {args.out}")

    if args.track:
        from ml.tracking import log_run  # only needed when tracking

        run_id = log_run(metadata, Path(args.out), args.tracking_uri)
        print(f"Recorded MLflow run {run_id[:8]}. Compare runs: python -m ml.compare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
