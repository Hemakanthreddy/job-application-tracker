"""The trained email model inside the app, its fallbacks, and MLflow tracking."""

import json
import shutil
from pathlib import Path

import pytest

from app.ai import email_model
from app.ai.service import response_cache

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "email_status"

INTERVIEW = (
    "Hi, thanks for applying. We would like to invite you to an interview "
    "on 20 January 2027. Please reply with times that suit you."
)
REJECTION = (
    "Thank you for your interest. After careful review we have decided not "
    "to move forward with your application."
)


@pytest.fixture
def model_on(monkeypatch):
    monkeypatch.setenv("EMAIL_MODEL", "on")
    monkeypatch.delenv("EMAIL_MODEL_DIR", raising=False)
    email_model.reset()
    response_cache.clear()
    yield
    email_model.reset()
    response_cache.clear()


@pytest.fixture
def model_copy(tmp_path, monkeypatch, model_on):
    folder = tmp_path / "model"
    shutil.copytree(MODEL_DIR, folder)
    monkeypatch.setenv("EMAIL_MODEL_DIR", str(folder))
    email_model.reset()
    return folder


def parse(client, text):
    response = client.post("/ai/parse-email", json={"text": text})
    assert response.status_code == 200, response.text
    return response.json()["result"]


def test_model_is_off_in_tests_by_default(client):
    body = client.get("/ai/status").json()
    assert body["email_model"]["active"] is False
    assert "switched off" in body["email_model"]["message"]


def test_status_reports_the_active_model(client, model_on):
    body = client.get("/ai/status").json()
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text("utf-8"))
    assert body["email_model"]["active"] is True
    assert body["email_model"]["version"] == metadata["version"]


def test_model_decides_the_status_and_rules_keep_dates(client, model_on):
    result = parse(client, INTERVIEW)
    assert result["suggested_status"] == "Interview"
    assert any("Trained model" in r for r in result["reasons"])
    assert "2027-01-20" in result["dates"]


def test_model_can_say_rejected(client, model_on):
    assert parse(client, REJECTION)["suggested_status"] == "Rejected"


def test_unrelated_text_gives_no_status(client, model_on):
    result = parse(client, "Lunch on Friday? The new place has good noodles.")
    assert result["suggested_status"] is None


def test_missing_model_falls_back_to_rules(client, model_copy):
    (model_copy / "model.json").unlink()
    body = client.get("/ai/status").json()
    assert body["email_model"]["active"] is False
    assert "not found" in body["email_model"]["message"]
    # the feature still works through the rules
    assert parse(client, INTERVIEW)["suggested_status"] == "Interview"


def test_edited_model_file_is_rejected(client, model_copy):
    path = model_copy / "model.json"
    path.write_text(path.read_text("utf-8").replace('"Offer"', '"Offer "', 1))
    state = email_model.get_state()
    assert state.active is False
    assert "checksum" in state.message
    assert parse(client, INTERVIEW)["suggested_status"] == "Interview"


def test_unreadable_metadata_falls_back(model_copy):
    (model_copy / "metadata.json").write_text("not json", encoding="utf-8")
    state = email_model.get_state()
    assert state.active is False
    assert "could not be loaded" in state.message


def test_confidence_levels():
    assert email_model.confidence_level(0.9) == "high"
    assert email_model.confidence_level(0.6) == "medium"
    assert email_model.confidence_level(0.45) == "low"


def test_unsure_model_returns_the_rules_answer(model_on):
    rules = {"suggested_status": "Offer", "confidence": "low", "reasons": ["x"]}
    # no word of this text is in the vocabulary
    assert email_model.improve_analysis("qqqq zzzz", rules) == rules


# ---------- MLflow tracking ----------


def test_training_run_is_recorded_and_listed(tmp_path):
    pytest.importorskip("mlflow")
    from ml import tracking, train

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    out = tmp_path / "out"
    assert train.main(["--out", str(out), "--track", "--tracking-uri", uri]) == 0
    assert train.main(
        ["--out", str(out), "--track", "--tracking-uri", uri, "--seed", "7"]
    ) == 0

    runs = tracking.list_runs(uri)
    assert len(runs) == 2
    assert runs[0]["accuracy"] > 0.5
    assert "best" in tracking.render_runs(runs)


def test_no_runs_message(tmp_path):
    pytest.importorskip("mlflow")
    from ml import tracking

    uri = f"sqlite:///{tmp_path / 'empty.db'}"
    assert "No runs recorded" in tracking.render_runs(tracking.list_runs(uri))
