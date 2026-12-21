import copy
import json

import pytest

from app.ai.schemas import UsageEvent
from evals import run_eval


@pytest.fixture(autouse=True)
def mock_provider(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "mock")


@pytest.fixture(scope="module")
def report():
    import os

    os.environ["AI_PROVIDER"] = "mock"
    return run_eval.run_all()


@pytest.fixture
def budgets():
    return json.loads(run_eval.BUDGET_FILE.read_text("utf-8"))


def event(**overrides):
    values = {
        "task": "chat", "prompt_version": "v1", "provider": "mock",
        "latency_ms": 10.0, "input_tokens": 100, "output_tokens": 20,
        "cached": False, "success": True,
    }
    values.update(overrides)
    return UsageEvent(**values)


# ---------- measuring ----------

def test_performance_ignores_cached_and_failed_calls():
    events = [
        event(latency_ms=10.0, input_tokens=100),
        event(latency_ms=30.0, input_tokens=300),
        event(latency_ms=0.0, input_tokens=0, cached=True),
        event(latency_ms=9000.0, success=False),
    ]

    result = run_eval.measure_performance(events)

    assert result["live_calls"] == 2
    assert result["avg_latency_ms"] == 20.0
    assert result["avg_input_tokens"] == 200.0
    assert result["tasks"]["chat"]["calls"] == 2


def test_performance_of_no_calls_is_zero():
    result = run_eval.measure_performance([])

    assert result["live_calls"] == 0
    assert result["p95_latency_ms"] == 0.0
    assert result["tasks"] == {}


def test_report_contains_performance_for_every_task(report):
    performance = report["performance"]

    assert performance["live_calls"] == report["provider_calls"] > 0
    assert set(performance["tasks"]) == set(run_eval.TASKS)
    assert performance["avg_input_tokens"] > 0
    assert report["engine"] == "rule-based"


# ---------- budgets ----------

def test_current_code_is_inside_the_budgets(report, budgets):
    assert run_eval.check_budgets(report, budgets) == []


def test_budgets_only_name_real_tasks_and_metrics(report, budgets):
    for limits in budgets.values():
        assert set(limits) - {"tasks"} <= {
            "avg_latency_ms", "p95_latency_ms",
            "avg_input_tokens", "avg_output_tokens",
        }
        assert set(limits.get("tasks", {})) <= set(run_eval.TASKS)


@pytest.mark.parametrize("key", [
    "avg_latency_ms", "p95_latency_ms", "avg_input_tokens", "avg_output_tokens",
])
def test_going_over_a_global_budget_fails(report, key):
    problems = run_eval.check_budgets(
        report, {"rule-based": {key: report["performance"][key] - 0.01}}
    )

    assert len(problems) == 1
    assert problems[0].startswith("budget:")


def test_a_bloated_prompt_for_one_task_is_caught(report):
    measured = report["performance"]["tasks"]["chat"]["avg_input_tokens"]
    limits = {"rule-based": {"tasks": {"chat": {"avg_input_tokens": measured - 1}}}}

    problems = run_eval.check_budgets(report, limits)

    assert len(problems) == 1
    assert "chat" in problems[0]


def test_exactly_on_the_limit_passes(report):
    value = report["performance"]["avg_input_tokens"]

    assert run_eval.check_budgets(
        report, {"rule-based": {"avg_input_tokens": value}}
    ) == []


def test_engine_kind_without_budgets_is_not_checked(report):
    limits = {"language model": {"avg_latency_ms": 1}}

    assert run_eval.check_budgets(report, limits) == []


def test_no_measured_calls_is_reported_not_silently_passed(report, budgets):
    empty = copy.deepcopy(report)
    empty["performance"] = run_eval.measure_performance([])

    assert "no live AI calls" in run_eval.check_budgets(empty, budgets)[0]


def test_unknown_task_in_budgets_is_reported(report):
    limits = {"rule-based": {"tasks": {"ghost": {"avg_input_tokens": 1}}}}

    assert "ghost" in run_eval.check_budgets(report, limits)[0]


# ---------- the command line ----------

def test_main_fails_when_a_budget_is_exceeded(tmp_path, capsys):
    tiny = tmp_path / "budgets.json"
    tiny.write_text(json.dumps({"rule-based": {"avg_input_tokens": 1}}))

    code = run_eval.main(["--budgets", str(tiny)])

    assert code == 1
    assert "budget: average input tokens per call" in capsys.readouterr().out


def test_report_only_does_not_fail_on_budgets(tmp_path):
    tiny = tmp_path / "budgets.json"
    tiny.write_text(json.dumps({"rule-based": {"avg_input_tokens": 1}}))

    assert run_eval.main(["--budgets", str(tiny), "--report-only"]) == 0


def test_main_passes_with_the_real_budgets():
    assert run_eval.main([]) == 0


def test_output_shows_speed_and_cost(capsys):
    run_eval.main([])

    assert "Speed and cost:" in capsys.readouterr().out


# ---------- comparing with an earlier run ----------

def test_compare_finds_changes_and_flags_drops(report):
    baseline = copy.deepcopy(report)
    baseline["tasks"]["chat"]["metrics"]["reply_accuracy"] = 1.0
    baseline["tasks"]["parse_email"]["metrics"]["status_accuracy"] = 0.5
    baseline["performance"]["avg_input_tokens"] = 300.0

    result = run_eval.compare_reports(report, baseline)
    by_name = {f"{s['task']}.{s['metric']}": s for s in result["scores"]}

    assert by_name["chat.reply_accuracy"]["regression"] is True
    assert by_name["parse_email.status_accuracy"]["change"] > 0
    assert by_name["parse_email.status_accuracy"]["regression"] is False
    assert [s["metric"] for s in result["regressions"]] == ["reply_accuracy"]
    assert result["performance"]["avg_input_tokens"]["before"] == 300.0


def test_compare_with_itself_has_no_changes(report):
    result = run_eval.compare_reports(report, report)

    assert all(s["change"] == 0 for s in result["scores"])
    assert result["regressions"] == []


def test_a_small_drop_is_not_a_regression(report):
    baseline = copy.deepcopy(report)
    baseline["tasks"]["chat"]["metrics"]["reply_accuracy"] += 0.019

    assert run_eval.compare_reports(report, baseline)["regressions"] == []


def test_compare_ignores_metrics_the_baseline_does_not_have(report):
    baseline = {"tasks": {}, "performance": {}}

    result = run_eval.compare_reports(report, baseline)

    assert result["scores"] == []
    assert result["performance"] == {}


def test_main_shows_the_comparison_but_a_drop_never_fails(tmp_path, capsys, report):
    baseline = copy.deepcopy(report)
    baseline["tasks"]["chat"]["metrics"]["reply_accuracy"] = 1.0
    path = tmp_path / "main.json"
    path.write_text(json.dumps(baseline))

    code = run_eval.main(["--baseline", str(path)])

    output = capsys.readouterr().out
    assert code == 0
    assert "Change compared with main" in output
    assert "chat.reply_accuracy" in output
    assert "heads-up, not a failure" in output


@pytest.mark.parametrize("content", [None, "not json", "[]", '{"tasks": 5}'])
def test_missing_or_broken_baseline_is_not_an_error(tmp_path, capsys, content):
    path = tmp_path / "main.json"
    if content is not None:
        path.write_text(content)

    code = run_eval.main(["--baseline", str(path)])

    assert code == 0
    assert "No usable baseline" in capsys.readouterr().out
