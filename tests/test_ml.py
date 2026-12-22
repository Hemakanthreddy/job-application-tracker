import json
import re
from pathlib import Path

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from ml import train
from ml.model import FORMAT_VERSION, EmailStatusModel, tokenize

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "email_status"
LABELS = {"Assessment", "Interview", "Offer", "Other", "Rejected"}


@pytest.fixture(scope="module")
def train_rows():
    return train.load_rows(train.TRAIN_FILE)


@pytest.fixture(scope="module")
def test_rows():
    return train.load_rows(train.TEST_FILE)


@pytest.fixture(scope="module")
def committed_model():
    return EmailStatusModel.load(MODEL_DIR / "model.json")


@pytest.fixture(scope="module")
def committed_metadata():
    return json.loads((MODEL_DIR / "metadata.json").read_text("utf-8"))


# ---------- the data ----------

def test_data_files_are_well_formed(train_rows, test_rows):
    for rows in (train_rows, test_rows):
        assert rows
        assert {row["label"] for row in rows} == LABELS
        assert all(row["text"].strip() for row in rows)

    # Every class is present in a useful amount.
    for label in LABELS:
        assert sum(r["label"] == label for r in train_rows) >= 50
        assert sum(r["label"] == label for r in test_rows) >= 8


def test_test_emails_never_appear_in_training(train_rows, test_rows):
    train_texts = {row["text"].strip().lower() for row in train_rows}

    assert not [r for r in test_rows if r["text"].strip().lower() in train_texts]


def test_training_rows_have_groups_for_validation(train_rows):
    assert any(row["validation_only"] for row in train_rows)
    assert any(not row["validation_only"] for row in train_rows)
    assert all(row["group"].startswith(row["label"]) for row in train_rows)


def test_training_data_is_reproducible(tmp_path):
    from ml.data import build_train_data

    committed = (ROOT / "ml" / "data" / "train.jsonl").read_text("utf-8")
    rebuilt = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in build_train_data.build()
    )

    assert rebuilt == committed


# ---------- the JSON model matches scikit-learn ----------

def test_tokenizer_matches_scikit_learn():
    analyzer = TfidfVectorizer(ngram_range=(1, 2)).build_analyzer()
    samples = [
        "We are pleased to offer you the role!",
        "Interview on 5th January, 10:30 AM - please confirm.",
        "ÜBER café résumé 面接 a I x",
        "",
    ]

    for text in samples:
        assert tokenize(text) == analyzer(text)


def test_json_model_gives_the_same_probabilities_as_scikit_learn(
    train_rows, test_rows
):
    vectorizer, classifier = train.fit(train_rows, c_value=1.0, seed=42)
    model = EmailStatusModel.from_dict(train.export_model(vectorizer, classifier))

    texts = [row["text"] for row in test_rows] + [
        "completely unrelated words here", "interview", ""]
    expected = classifier.predict_proba(vectorizer.transform(texts))

    for text, row in zip(texts, expected, strict=True):
        probabilities, known = model.predict_proba(text)
        if known == 0:
            continue
        for label, value in zip(classifier.classes_, row, strict=True):
            assert probabilities[label] == pytest.approx(value, abs=1e-8)


def test_model_code_does_not_need_scikit_learn_numpy_or_pickle():
    source = (ROOT / "ml" / "model.py").read_text("utf-8")
    imported = set(re.findall(r"^(?:from|import)\s+([\w.]+)", source, re.M))

    assert imported.isdisjoint({"sklearn", "numpy", "scipy", "pickle", "joblib"})


def test_the_app_does_not_depend_on_scikit_learn():
    runtime = (ROOT / "requirements.txt").read_text("utf-8").lower()
    dev = (ROOT / "requirements-dev.txt").read_text("utf-8").lower()

    assert "scikit-learn" not in runtime
    assert "scikit-learn" in dev


# ---------- predictions ----------

def test_prediction_is_a_valid_label_with_probabilities(committed_model):
    result = committed_model.predict(
        "Congratulations! We are pleased to offer you the position."
    )

    assert result.label in LABELS
    assert sum(result.probabilities.values()) == pytest.approx(1.0)
    assert result.confidence == max(result.probabilities.values())
    assert result.known_terms > 0


def test_obvious_examples(committed_model):
    assert committed_model.predict(
        "Unfortunately we will not be moving forward with your application."
    ).label == "Rejected"
    assert committed_model.predict(
        "Please complete the online coding test before Friday."
    ).label == "Assessment"


@pytest.mark.parametrize("text", ["", "   ", "qwxzv plorb", "12345 67890"])
def test_unknown_text_falls_back_to_other_without_guessing(committed_model, text):
    result = committed_model.predict(text)

    assert result.label == "Other"
    assert result.confidence == 0.0
    assert result.known_terms == 0


def test_very_long_input_still_works(committed_model):
    text = "We would like to invite you for an interview. " * 2000

    assert committed_model.predict(text).label == "Interview"


# ---------- loading rejects bad files ----------

def good_dict():
    return {
        "format": FORMAT_VERSION, "labels": ["A", "B"], "fallback_label": "A",
        "terms": ["x"], "idf": [1.0], "weights": [[0.1, 0.2]],
        "intercept": [0.0, 0.0],
    }


def test_good_dict_loads():
    assert EmailStatusModel.from_dict(good_dict()).predict("x here").label in {"A", "B"}


@pytest.mark.parametrize("change", [
    {"format": 99},
    {"idf": []},
    {"weights": [[0.1]]},
    {"intercept": [0.0]},
    {"fallback_label": "Z"},
])
def test_bad_model_files_are_rejected(change):
    data = good_dict()
    data.update(change)

    with pytest.raises(ValueError):
        EmailStatusModel.from_dict(data)


def test_loading_a_missing_file_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        EmailStatusModel.load(tmp_path / "nope.json")


# ---------- the committed model ----------

def test_committed_model_is_good_enough_on_the_test_set(committed_model, test_rows):
    predicted = [committed_model.predict(r["text"]).label for r in test_rows]
    metrics = train.score(predicted, [r["label"] for r in test_rows])

    assert metrics["accuracy"] >= 0.80
    assert metrics["macro_f1"] >= 0.80
    for label, values in metrics["per_class"].items():
        assert values["recall"] >= 0.5, label


def test_committed_model_beats_the_rule_based_engine(committed_model, test_rows):
    labels = [r["label"] for r in test_rows]
    model = train.score(
        [committed_model.predict(r["text"]).label for r in test_rows], labels
    )
    rules = train.score([train.rules_prediction(r["text"]) for r in test_rows], labels)

    assert model["accuracy"] > rules["accuracy"]


def test_metadata_matches_the_files_it_describes(committed_metadata):
    data = committed_metadata["data"]

    assert data["train_sha256"] == train.sha256_of(train.TRAIN_FILE), (
        "training data changed: run python -m ml.train and commit the model"
    )
    assert data["test_sha256"] == train.sha256_of(train.TEST_FILE), (
        "test data changed: run python -m ml.train and commit the model"
    )
    assert committed_metadata["model_file"]["sha256"] == train.sha256_of(
        MODEL_DIR / "model.json"
    )
    assert committed_metadata["version"].endswith(data["train_sha256"][:8])


def test_metadata_has_what_is_needed_to_trace_the_model(committed_metadata):
    for key in (
        "version", "trained_at", "hyperparameters", "environment",
        "test_metrics", "baseline_rules_test_metrics", "limitations",
    ):
        assert committed_metadata[key]

    assert set(committed_metadata["labels"]) == LABELS
    assert committed_metadata["hyperparameters"]["seed"] == 42


def test_recorded_metrics_match_a_fresh_score(
    committed_model, committed_metadata, test_rows
):
    predicted = [committed_model.predict(r["text"]).label for r in test_rows]
    fresh = train.score(predicted, [r["label"] for r in test_rows])

    assert fresh == committed_metadata["test_metrics"]


# ---------- the training pipeline ----------

def test_training_twice_gives_the_same_model(tmp_path):
    first = train.run_training(tmp_path / "a")
    second = train.run_training(tmp_path / "b")

    assert (tmp_path / "a" / "model.json").read_text() == (
        tmp_path / "b" / "model.json"
    ).read_text()
    assert first["test_metrics"] == second["test_metrics"]
    assert first["model_file"]["sha256"] == second["model_file"]["sha256"]


def test_training_chooses_c_on_validation_not_on_the_test_set(tmp_path):
    metadata = train.run_training(tmp_path)

    scores = metadata["validation_macro_f1_by_C"]
    best = metadata["hyperparameters"]["C"]

    assert set(scores) == {str(c) for c in train.CANDIDATE_C}
    assert scores[str(best)] == max(scores.values())


def test_main_prints_a_comparison_table(tmp_path, capsys):
    assert train.main(["--out", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "| Trained model |" in output
    assert "| Rule-based engine |" in output
    assert (tmp_path / "metadata.json").exists()


def test_export_rejects_unexpected_labels(train_rows):
    # A model fitted on only two of the five labels must not be exported.
    subset = [r for r in train_rows if r["label"] in {"Offer", "Rejected"}]
    vectorizer, classifier = train.fit(subset, c_value=1.0, seed=1)

    with pytest.raises(ValueError, match="unexpected labels"):
        train.export_model(vectorizer, classifier)
