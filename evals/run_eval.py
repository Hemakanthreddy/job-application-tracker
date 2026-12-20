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
from app.ai.service import AIOutputError, response_cache, run_task, usage_log

EVAL_DIR = Path(__file__).resolve().parent
DATASET_DIR = EVAL_DIR / "datasets"
THRESHOLD_FILE = EVAL_DIR / "thresholds.json"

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

def run_all() -> dict:
    response_cache.clear()  # a cached answer would hide a regression
    usage_log.clear()

    report: dict = {"provider": get_provider().name, "tasks": {}}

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
    return report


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


def render_table(
    report: dict, failures: list[str], enforced: bool = True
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
    failures = check_thresholds(report, thresholds)
    table = render_table(report, failures, enforced=not args.report_only)

    print(table)

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), "utf-8")
    if args.summary:
        Path(args.summary).write_text(table + "\n", "utf-8")

    return 1 if failures and not args.report_only else 0


if __name__ == "__main__":
    sys.exit(main())
