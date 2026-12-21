"""Quality evaluation for the AI features.

Runs every case in evals/datasets/ through the real AI pipeline (prompt
loading, provider, schema validation) and scores the answers against the
expected values. Compares the scores with evals/thresholds.json and exits
with status 1 if any score fell below its threshold, so CI can fail a
change that makes the AI worse.

Usage:
    python -m evals.run_eval                  # run and print a table
    python -m evals.run_eval --out report.json --summary summary.md

    # Try a real model (set AI_PROVIDER=ollama in .env) without failing:
    python -m evals.run_eval --report-only

    # Compare with an earlier report (for example the one from main):
    python -m evals.run_eval --baseline main-report.json

The datasets are small, hand-written and synthetic. They catch regressions
in the current rules or prompts; they do not measure real-world accuracy.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from app.ai import schemas
from app.ai.chat import make_context
from app.ai.prompts import load_prompt
from app.ai.providers import ProviderError, get_provider
from app.ai.service import (
    AIOutputError,
    _percentile,
    response_cache,
    run_task,
    usage_log,
)

EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "datasets"
BUDGET_FILE = Path(__file__).parent / "budgets.json"
THRESHOLD_FILE = EVAL_DIR / "thresholds.json"
BUDGET_FILE = EVAL_DIR / "budgets.json"

PERCENT_TOLERANCE = 5  # match_percent counts as correct within +/- 5 points


def load_cases(name: str) -> list[dict]:
    return json.loads((DATASET_DIR / f"{name}.json").read_text("utf-8"))


def _ask(task: str, payload: dict, schema):
    """Run one case. Returns (result, meta), or (None, None) when the model's
    answer was unusable, so one bad answer counts as a failed case instead of
    stopping the whole run. A provider that cannot be reached still stops it.
    """
    try:
        return run_task(task, payload, schema)
    except AIOutputError:
        return None, None


def _unusable_case(case_id: str, task: str) -> dict:
    return {
        "id": case_id,
        "passed": False,
        "problems": [
            "the model returned output that does not match the expected format"
        ],
        "prompt_version": load_prompt(task)[0],
    }


def _norm(value):
    return value.strip().lower() if isinstance(value, str) else value


def _set_scores(predicted: list[str], expected: list[str]) -> dict:
    got = {_norm(item) for item in predicted}
    want = {_norm(item) for item in expected}

    if not got and not want:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    hits = len(got & want)
    precision = hits / len(got) if got else 0.0
    recall = hits / len(want) if want else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


# ---------- one function per task ----------

# Fixed applications and date the chat questions are asked against.
CHAT_TODAY = date(2026, 12, 20)
CHAT_APPLICATIONS = [
    ("Acme Robotics", "Backend Intern", "Interview", "2026-12-10"),
    ("Globex", "Python Developer", "Applied", "2026-11-20"),
    ("Initech", "QA Engineer", "Rejected", "2026-11-25"),
    ("Umbrella Labs", "Embedded Engineer", "Offer", "2026-12-15"),
    ("Hooli", "DevOps Intern", "Applied", "2026-12-18"),
    ("Soylent", "Data Analyst", "Assessment", "2026-12-12"),
    ("Wayne Tech", "Firmware Intern", "Interview", "2026-12-05"),
]

def eval_extract_job(cases: list[dict]) -> tuple[dict, list[dict]]:
    fields = ["company", "role", "location", "experience_level", "job_url"]
    field_hits: dict[str, list[float]] = {name: [] for name in fields}
    skill_f1: list[float] = []
    details = []

    for case in cases:
        result, meta = _ask(
            "extract_job", {"text": case["text"]}, schemas.JobExtraction
        )
        expected = case["expected"]
        problems = []

        if result is None:
            for name in fields:
                field_hits[name].append(0.0)
            skill_f1.append(0.0)
            details.append(_unusable_case(case["id"], "extract_job"))
            continue

        for name in fields:
            ok = _norm(getattr(result, name)) == _norm(expected[name])
            field_hits[name].append(1.0 if ok else 0.0)
            if not ok:
                problems.append(
                    f"{name}: got {getattr(result, name)!r}, "
                    f"expected {expected[name]!r}"
                )

        skills = _set_scores(result.skills, expected["skills"])
        skill_f1.append(skills["f1"])
        if skills["f1"] < 1.0:
            problems.append(
                f"skills: got {sorted(result.skills)}, "
                f"expected {sorted(expected['skills'])}"
            )

        details.append({
            "id": case["id"], "passed": not problems, "problems": problems,
            "prompt_version": meta.prompt_version,
        })

    metrics = {f"{name}_accuracy": _mean(v) for name, v in field_hits.items()}
    metrics["skills_f1"] = _mean(skill_f1)
    metrics["case_pass_rate"] = _mean(
        [1.0 if d["passed"] else 0.0 for d in details]
    )
    return metrics, details


def eval_parse_email(cases: list[dict]) -> tuple[dict, list[dict]]:
    status_hits: list[float] = []
    date_hits: list[float] = []
    details = []

    for case in cases:
        result, meta = _ask(
            "parse_email", {"text": case["text"]}, schemas.EmailAnalysis
        )
        expected = case["expected"]
        problems = []

        if result is None:
            status_hits.append(0.0)
            date_hits.append(0.0)
            details.append(_unusable_case(case["id"], "parse_email"))
            continue

        status_ok = result.suggested_status == expected["suggested_status"]
        dates_ok = sorted(result.dates) == sorted(expected["dates"])
        status_hits.append(1.0 if status_ok else 0.0)
        date_hits.append(1.0 if dates_ok else 0.0)

        if not status_ok:
            problems.append(
                f"status: got {result.suggested_status!r}, "
                f"expected {expected['suggested_status']!r}"
            )
        if not dates_ok:
            problems.append(
                f"dates: got {sorted(result.dates)}, "
                f"expected {sorted(expected['dates'])}"
            )

        details.append({
            "id": case["id"], "passed": not problems, "problems": problems,
            "prompt_version": meta.prompt_version,
        })

    return {
        "status_accuracy": _mean(status_hits),
        "dates_accuracy": _mean(date_hits),
        "case_pass_rate": _mean([1.0 if d["passed"] else 0.0 for d in details]),
    }, details


def eval_match_resume(cases: list[dict]) -> tuple[dict, list[dict]]:
    percent_hits: list[float] = []
    missing_f1: list[float] = []
    details = []

    for case in cases:
        result, meta = _ask(
            "match_resume",
            {"resume_text": case["resume_text"], "job_text": case["job_text"]},
            schemas.ResumeMatch,
        )
        expected = case["expected"]
        problems = []

        if result is None:
            percent_hits.append(0.0)
            missing_f1.append(0.0)
            details.append(_unusable_case(case["id"], "match_resume"))
            continue

        percent_ok = (
            abs(result.match_percent - expected["match_percent"])
            <= PERCENT_TOLERANCE
        )
        missing = _set_scores(result.missing_skills, expected["missing_skills"])
        percent_hits.append(1.0 if percent_ok else 0.0)
        missing_f1.append(missing["f1"])

        if not percent_ok:
            problems.append(
                f"match_percent: got {result.match_percent}, "
                f"expected {expected['match_percent']} "
                f"(+/- {PERCENT_TOLERANCE})"
            )
        if missing["f1"] < 1.0:
            problems.append(
                f"missing_skills: got {sorted(result.missing_skills)}, "
                f"expected {sorted(expected['missing_skills'])}"
            )

        details.append({
            "id": case["id"], "passed": not problems, "problems": problems,
            "prompt_version": meta.prompt_version,
        })

    return {
        "percent_accuracy": _mean(percent_hits),
        "missing_skills_f1": _mean(missing_f1),
        "case_pass_rate": _mean([1.0 if d["passed"] else 0.0 for d in details]),
    }, details


def eval_chat(cases: list[dict]) -> tuple[dict, list[dict]]:
    rows = [
        {
            "id": index, "company": company, "role": role, "status": status,
            "applied_on": date.fromisoformat(applied),
        }
        for index, (company, role, status, applied)
        in enumerate(CHAT_APPLICATIONS, start=1)
    ]
    context = make_context(rows, CHAT_TODAY)
    passed_flags = []
    details = []

    for case in cases:
        result, meta = _ask(
            "chat",
            {"message": case["message"], "history": [], "context": context},
            schemas.ChatReply,
        )

        if result is None:
            passed_flags.append(0.0)
            details.append(_unusable_case(case["id"], "chat"))
            continue

        reply = result.reply.lower()
        problems = [
            f"reply should mention '{word}'"
            for word in case.get("contains", [])
            if word.lower() not in reply
        ] + [
            f"reply should not mention '{word}'"
            for word in case.get("excludes", [])
            if word.lower() in reply
        ]
        passed_flags.append(0.0 if problems else 1.0)
        details.append({
            "id": case["id"], "passed": not problems, "problems": problems,
            "prompt_version": meta.prompt_version,
        })

    return {"reply_accuracy": _mean(passed_flags)}, details


TASKS = {
    "extract_job": eval_extract_job,
    "parse_email": eval_parse_email,
    "match_resume": eval_match_resume,
    "chat": eval_chat,
}


# ---------- run, gate, report ----------

def measure_performance(events: list) -> dict:
    """Speed and token use of the calls made during an evaluation run.

    Only live calls count (answered by the engine, not from the cache and not
    failed), so cached answers cannot make a slow engine look fast.
    """
    live = [e for e in events if e.success and not e.cached]

    def average(values: list[float]) -> float:
        return round(sum(values) / len(values), 1) if values else 0.0

    latencies = [e.latency_ms for e in live]
    tasks = {}
    for task in sorted({e.task for e in live}):
        mine = [e for e in live if e.task == task]
        tasks[task] = {
            "calls": len(mine),
            "avg_latency_ms": average([e.latency_ms for e in mine]),
            "avg_input_tokens": average([e.input_tokens for e in mine]),
            "avg_output_tokens": average([e.output_tokens for e in mine]),
        }

    return {
        "live_calls": len(live),
        "avg_latency_ms": average(latencies),
        "p95_latency_ms": round(_percentile(latencies, 95), 1),
        "max_latency_ms": round(max(latencies), 1) if latencies else 0.0,
        "input_tokens": sum(e.input_tokens for e in live),
        "output_tokens": sum(e.output_tokens for e in live),
        "avg_input_tokens": average([e.input_tokens for e in live]),
        "avg_output_tokens": average([e.output_tokens for e in live]),
        "tasks": tasks,
    }


def run_all() -> dict:
    response_cache.clear()  # a cached answer would hide a regression
    usage_log.clear()

    provider = get_provider()
    report: dict = {
        "provider": provider.name,
        "engine": getattr(provider, "kind", "unknown"),
        "tasks": {},
    }

    for task, evaluate in TASKS.items():
        cases = load_cases(task)
        metrics, details = evaluate(cases)
        report["tasks"][task] = {
            "cases": len(cases),
            "metrics": metrics,
            "prompt_version": details[0]["prompt_version"] if details else None,
            "details": details,
        }

    summary = usage_log.summary(recent=0)
    report["provider_calls"] = summary.total_calls
    report["failures"] = summary.failures
    report["performance"] = measure_performance(usage_log.events())
    return report


# ---------- budgets (speed and token use) ----------

def check_budgets(report: dict, budgets: dict) -> list[str]:
    """Compare speed and token use with the limits for this kind of engine.

    Budgets are chosen by engine kind ("rule-based" or "language model"),
    because a local model is far slower than rules. An engine kind with no
    budgets is not checked.
    """
    limits = budgets.get(report.get("engine", ""))
    if not limits:
        return []

    performance = report["performance"]
    problems = []

    if performance["live_calls"] == 0:
        return ["no live AI calls were measured, so budgets cannot be checked"]

    names = {
        "avg_latency_ms": "average latency (ms)",
        "p95_latency_ms": "p95 latency (ms)",
        "avg_input_tokens": "average input tokens per call",
        "avg_output_tokens": "average output tokens per call",
    }
    for key, label in names.items():
        maximum = limits.get(key)
        if maximum is not None and performance[key] > maximum:
            problems.append(
                f"budget: {label} is {performance[key]:g}, over the "
                f"limit of {maximum:g}"
            )

    for task, task_limits in limits.get("tasks", {}).items():
        measured = performance["tasks"].get(task)
        if measured is None:
            problems.append(f"budget: no measured calls for task '{task}'")
            continue
        for key, maximum in task_limits.items():
            if measured[key] > maximum:
                problems.append(
                    f"budget: {task} {key.replace('_', ' ')} is "
                    f"{measured[key]:g}, over the limit of {maximum:g}"
                )

    return problems


# ---------- comparison with an earlier run ----------

REGRESSION_DROP = 0.02  # a score falling by 2 points or more is flagged


def compare_reports(report: dict, baseline: dict) -> dict:
    """Score and token changes against an earlier report (for example main).

    This is information for the reviewer, not a pass/fail rule: adding harder
    test cases can lower scores on purpose.
    """
    scores = []
    for task, data in report["tasks"].items():
        before = baseline.get("tasks", {}).get(task, {}).get("metrics", {})
        for metric, value in data["metrics"].items():
            if metric in before:
                change = value - before[metric]
                scores.append({
                    "task": task, "metric": metric,
                    "before": before[metric], "after": value,
                    "change": round(change, 4),
                    "regression": change <= -REGRESSION_DROP,
                })

    perf_before = baseline.get("performance", {})
    perf_after = report["performance"]
    performance = {
        key: {"before": perf_before[key], "after": perf_after[key]}
        for key in ("avg_latency_ms", "p95_latency_ms",
                    "avg_input_tokens", "avg_output_tokens")
        if key in perf_before
    }

    return {
        "scores": scores,
        "performance": performance,
        "regressions": [s for s in scores if s["regression"]],
    }


def check_thresholds(report: dict, thresholds: dict) -> list[str]:
    failures = []

    for task, limits in thresholds.items():
        metrics = report["tasks"].get(task, {}).get("metrics", {})
        for metric, minimum in limits.items():
            value = metrics.get(metric)
            if value is None:
                failures.append(f"{task}.{metric}: metric is missing")
            elif value < minimum:
                failures.append(
                    f"{task}.{metric}: {value:.2f} is below the minimum "
                    f"{minimum:.2f}"
                )

    if report["failures"]:
        failures.append(
            f"{report['failures']} provider call(s) returned invalid output"
        )

    return failures


def render_comparison(comparison: dict, baseline_name: str) -> list[str]:
    changed = [s for s in comparison["scores"] if s["change"] != 0]
    lines = ["", f"### Change compared with {baseline_name}", ""]

    if not changed and not comparison["regressions"]:
        lines.append("No score changed.")
    else:
        lines.extend(["| Metric | Before | Now | Change |", "|---|---|---|---|"])
        for item in changed:
            flag = " ⚠" if item["regression"] else ""
            lines.append(
                f"| {item['task']}.{item['metric']} "
                f"| {item['before'] * 100:.0f}% | {item['after'] * 100:.0f}% "
                f"| {item['change'] * 100:+.0f} points{flag} |"
            )

    if comparison["regressions"]:
        lines.append("")
        lines.append(
            f"⚠ {len(comparison['regressions'])} score(s) fell by "
            f"{REGRESSION_DROP * 100:.0f} points or more. This is a heads-up, "
            "not a failure: check whether the test cases changed on purpose."
        )

    perf = comparison["performance"]
    if perf:
        lines.extend(["", "| Speed and cost | Before | Now |", "|---|---|---|"])
        for key, value in perf.items():
            lines.append(
                f"| {key.replace('_', ' ')} | {value['before']:g} "
                f"| {value['after']:g} |"
            )

    return lines


def render_table(
    report: dict,
    failures: list[str],
    enforced: bool = True,
    comparison: dict | None = None,
    baseline_name: str = "the baseline",
) -> str:
    lines = [
        f"AI provider: `{report['provider']}`",
        "",
        "| Task | Cases | Metric | Score |",
        "|---|---|---|---|",
    ]

    for task, data in report["tasks"].items():
        for index, (metric, value) in enumerate(data["metrics"].items()):
            lines.append(
                f"| {task if index == 0 else ''} "
                f"| {data['cases'] if index == 0 else ''} "
                f"| {metric} | {value * 100:.0f}% |"
            )

    performance = report["performance"]
    lines.append("")
    lines.append(
        f"Speed and cost: {performance['live_calls']} live calls, "
        f"average {performance['avg_latency_ms']:g} ms, "
        f"p95 {performance['p95_latency_ms']:g} ms, "
        f"{performance['avg_input_tokens']:g} input and "
        f"{performance['avg_output_tokens']:g} output tokens per call."
    )
    lines.append("")
    lines.append(
        "Prompt versions: " + ", ".join(
            f"{task} {data['prompt_version']}"
            for task, data in report["tasks"].items()
        )
    )
    lines.append("")
    if not failures:
        lines.append("**Result: passed all thresholds**")
    elif enforced:
        lines.append("**Result: FAILED**")
    else:
        lines.append(
            "**Result: below the minimum scores (not enforced because of "
            "--report-only)**"
        )
    for failure in failures:
        lines.append(f"- {failure}")

    if comparison is not None:
        lines.extend(render_comparison(comparison, baseline_name))

    missed = [
        (task, d) for task, data in report["tasks"].items()
        for d in data["details"] if not d["passed"]
    ]
    if missed:
        lines.append("")
        lines.append("<details><summary>Cases that did not fully pass "
                     f"({len(missed)})</summary>\n")
        for task, detail in missed:
            lines.append(f"- `{task}/{detail['id']}`")
            lines.extend(f"  - {problem}" for problem in detail["problems"])
        lines.append("\n</details>")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="write the full JSON report here")
    parser.add_argument("--summary", help="write a markdown summary here")
    parser.add_argument(
        "--thresholds", default=str(THRESHOLD_FILE),
        help="JSON file with minimum scores"
    )
    parser.add_argument(
        "--budgets", default=str(BUDGET_FILE),
        help="JSON file with speed and token limits per engine kind"
    )
    parser.add_argument(
        "--baseline",
        help="an earlier report (--out file, for example from main) to "
             "compare with; shown for information, never fails the run"
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="print the scores but do not fail when they are below the "
             "minimums (useful when trying a real model for the first time)"
    )
    args = parser.parse_args(argv)

    try:
        report = run_all()
    except ProviderError as error:
        print(f"Cannot run the evaluation: {error}", file=sys.stderr)
        return 2

    thresholds = json.loads(Path(args.thresholds).read_text("utf-8"))
    budgets = json.loads(Path(args.budgets).read_text("utf-8"))
    failures = check_thresholds(report, thresholds) + check_budgets(
        report, budgets
    )

    comparison = None
    baseline_note = ""
    if args.baseline:
        baseline_path = Path(args.baseline)
        try:
            baseline = json.loads(baseline_path.read_text("utf-8"))
            comparison = compare_reports(report, baseline)
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            baseline_note = (
                f"\n_No usable baseline at `{baseline_path}`, so no "
                "comparison is shown._"
            )

    table = render_table(
        report, failures, enforced=not args.report_only,
        comparison=comparison, baseline_name="main",
    ) + baseline_note

    print(table)

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), "utf-8")
    if args.summary:
        Path(args.summary).write_text(table + "\n", "utf-8")

    return 1 if failures and not args.report_only else 0


if __name__ == "__main__":
    sys.exit(main())
