import copy
import json

import pytest

from app.ai import heuristics, providers
from evals import run_eval


@pytest.fixture(autouse=True)
def mock_provider(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "mock")


# ---------- datasets are well formed ----------

@pytest.mark.parametrize("task", list(run_eval.TASKS))
def test_dataset_has_unique_ids_and_required_keys(task):
    cases = run_eval.load_cases(task)
    ids = [case["id"] for case in cases]

    assert len(cases) >= 5
    assert len(ids) == len(set(ids))
    for case in cases:
        if task == "chat":
            assert "message" in case
            assert case.get("contains") or case.get("excludes")
            continue
        assert "expected" in case
        if task == "match_resume":
            assert {"resume_text", "job_text"} <= set(case)
        else:
            assert "text" in case


def test_thresholds_only_reference_real_tasks_and_metrics():
    thresholds = json.loads(run_eval.THRESHOLD_FILE.read_text("utf-8"))
    report = run_eval.run_all()

    assert set(thresholds) <= set(report["tasks"])
    for task, limits in thresholds.items():
        assert set(limits) <= set(report["tasks"][task]["metrics"])
        assert all(0 < minimum <= 1 for minimum in limits.values())


# ---------- scoring helpers ----------

def test_set_scores_precision_recall_f1():
    scores = run_eval._set_scores(["Python", "Docker"], ["python", "Git"])

    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5
    assert scores["f1"] == 0.5


def test_set_scores_both_empty_is_perfect():
    assert run_eval._set_scores([], [])["f1"] == 1.0


def test_set_scores_nothing_predicted_is_zero():
    assert run_eval._set_scores([], ["Python"])["f1"] == 0.0


# ---------- the gate ----------

def test_current_code_passes_its_own_thresholds():
    report = run_eval.run_all()
    thresholds = json.loads(run_eval.THRESHOLD_FILE.read_text("utf-8"))

    assert run_eval.check_thresholds(report, thresholds) == []


def test_main_exits_zero_when_quality_is_fine(capsys):
    assert run_eval.main([]) == 0
    assert "passed all thresholds" in capsys.readouterr().out


def test_gate_fails_when_the_ai_gets_worse(monkeypatch, capsys):
    # Simulate a bad change: email analysis stops recognising anything.
    monkeypatch.setattr(
        heuristics, "analyse_email",
        lambda text: {
            "suggested_status": None, "confidence": "low",
            "reasons": [], "dates": [], "summary": "",
        },
    )

    exit_code = run_eval.main([])
    output = capsys.readouterr().out

    assert exit_code == 1
    assert "Result: FAILED" in output
    assert "parse_email.status_accuracy" in output


def test_gate_fails_when_the_provider_returns_invalid_output(monkeypatch):
    class Broken:
        name = "broken"

        def generate(self, request):
            return providers.LLMResponse("not json", 1, 1)

    monkeypatch.setitem(providers._REGISTRY, "broken", Broken)
    monkeypatch.setenv("AI_PROVIDER", "broken")

    report = run_eval.run_all()
    failures = run_eval.check_thresholds(
        report, json.loads(run_eval.THRESHOLD_FILE.read_text("utf-8"))
    )

    assert failures
    assert all(
        not case["passed"]
        for task in report["tasks"].values()
        for case in task["details"]
    )


def test_check_thresholds_reports_each_miss_and_missing_metrics():
    report = {
        "tasks": {"extract_job": {"metrics": {"company_accuracy": 0.5}}},
        "failures": 0,
    }
    thresholds = {
        "extract_job": {"company_accuracy": 0.9, "nonexistent_metric": 0.5}
    }

    failures = run_eval.check_thresholds(report, thresholds)

    assert len(failures) == 2
    assert any("below the minimum" in text for text in failures)
    assert any("metric is missing" in text for text in failures)


def test_check_thresholds_counts_provider_failures():
    report = copy.deepcopy({"tasks": {}, "failures": 2})

    failures = run_eval.check_thresholds(report, {})

    assert failures == ["2 provider call(s) returned invalid output"]


# ---------- outputs ----------

def test_report_and_summary_files_are_written(tmp_path):
    out = tmp_path / "report.json"
    summary = tmp_path / "summary.md"

    run_eval.main(["--out", str(out), "--summary", str(summary)])

    report = json.loads(out.read_text("utf-8"))
    assert set(report["tasks"]) == set(run_eval.TASKS)
    assert report["tasks"]["extract_job"]["prompt_version"] == "v1"
    assert "| Task | Cases | Metric | Score |" in summary.read_text("utf-8")
