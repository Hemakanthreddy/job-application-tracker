"""Retrain-and-promote decision logic (ml/promote.py)."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from ml import promote

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "email_status"


def meta(accuracy, macro_f1, train="a", test="b", version="v"):
    return {
        "version": version,
        "test_metrics": {"accuracy": accuracy, "macro_f1": macro_f1},
        "data": {"train_sha256": train, "test_sha256": test},
    }


def test_first_model_is_promoted():
    assert promote.decide(None, meta(0.8, 0.8), 0.01)["promote"] is True


def test_clear_improvement_is_promoted():
    result = promote.decide(meta(0.80, 0.80), meta(0.86, 0.85), 0.01)
    assert result["promote"] is True
    assert result["macro_f1_change"] == 0.05


def test_same_score_is_kept():
    result = promote.decide(meta(0.88, 0.88), meta(0.88, 0.88), 0.01)
    assert result["promote"] is False
    assert "current model is kept" in result["reason"]


def test_small_gain_below_margin_is_kept():
    result = promote.decide(meta(0.88, 0.880), meta(0.88, 0.885), 0.01)
    assert result["promote"] is False


def test_worse_accuracy_blocks_promotion_even_if_f1_is_higher():
    result = promote.decide(meta(0.90, 0.80), meta(0.86, 0.90), 0.01)
    assert result["promote"] is False
    assert "Accuracy" in result["reason"]


def test_data_change_is_reported():
    result = promote.decide(meta(0.8, 0.8, train="a"), meta(0.8, 0.8, train="z"), 0.01)
    assert result["data_changed"] is True


def test_summary_tells_the_reader_what_to_do_when_promoted():
    text = promote.render(promote.decide(None, meta(0.8, 0.8), 0.01))
    assert "PROMOTE" in text and "email-model-promoted" in text


@pytest.fixture
def weaker_current(tmp_path):
    """A copy of the committed model whose recorded scores are lower."""
    folder = tmp_path / "current"
    shutil.copytree(MODEL_DIR, folder)
    path = folder / "metadata.json"
    data = json.loads(path.read_text("utf-8"))
    data["test_metrics"]["accuracy"] = 0.5
    data["test_metrics"]["macro_f1"] = 0.5
    path.write_text(json.dumps(data), encoding="utf-8")
    return folder


def test_run_promotes_and_applies_when_better(tmp_path, weaker_current):
    work = tmp_path / "work"
    decision, _ = promote.run(work, 0.01, True, 42, weaker_current)
    assert decision["promote"] is True
    assert (work / "promoted" / "model.json").is_file()
    assert (work / "decision.json").is_file()
    # --apply replaced the current model with the candidate
    new = json.loads((weaker_current / "metadata.json").read_text("utf-8"))
    assert new["test_metrics"]["accuracy"] > 0.5


def test_run_without_apply_leaves_current_model_alone(tmp_path, weaker_current):
    before = (weaker_current / "metadata.json").read_text("utf-8")
    promote.run(tmp_path / "work", 0.01, False, 42, weaker_current)
    assert (weaker_current / "metadata.json").read_text("utf-8") == before


def test_run_keeps_current_model_when_not_better(tmp_path):
    current = tmp_path / "current"
    shutil.copytree(MODEL_DIR, current)
    work = tmp_path / "work"
    decision, _ = promote.run(work, 0.01, True, 42, current)
    assert decision["promote"] is False
    assert not (work / "promoted").exists()
    assert (work / "candidate" / "model.json").is_file()  # still inspectable


def test_workflow_is_valid_and_never_pushes():
    text = (ROOT / ".github" / "workflows" / "retrain-model.yml").read_text("utf-8")
    workflow = yaml.safe_load(text)
    assert workflow["permissions"] == {"contents": "read"}
    assert "git push" not in text and "git commit" not in text
    steps = workflow["jobs"]["retrain"]["steps"]
    assert any("ml.promote" in step.get("run", "") for step in steps)
