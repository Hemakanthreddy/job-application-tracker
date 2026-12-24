"""Retrain the email model and decide whether the new one replaces the old.

Usage:
    python -m ml.promote                   # train a candidate, compare, report
    python -m ml.promote --apply           # also replace models/email_status
    python -m ml.promote --work build/ml   # where to write the files

It trains a candidate in <work>/candidate and compares it with the model that
is committed in models/email_status, using the hand-written test emails.

The candidate is promoted only if it is better:
  * its macro F1 is higher than the current model's by at least --min-gain
    (default 0.01, one point), and
  * its accuracy is not lower than the current model's.

Files written to <work>:
    decision.json   what was decided and why
    summary.md      the same as a table, for the GitHub job summary
    candidate/      the newly trained model (always)
    promoted/       a copy of the candidate, only when it is promoted

With --apply the candidate is also copied over models/email_status. CI never
does that: it uploads promoted/ as an artifact and a person commits it.

Honest limit: the choice uses the 50-email test set. Promoting on it again and
again slowly fits the model to that set, so keep the margin and, when real
labelled emails exist, add a separate fresh test set.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from ml import train

CURRENT_DIR = train.DEFAULT_OUT
DEFAULT_MIN_GAIN = 0.01


def decide(current: dict | None, candidate: dict, min_gain: float) -> dict:
    """Compare two metadata dicts and say whether to promote the candidate."""
    new = candidate["test_metrics"]
    result = {
        "candidate_version": candidate["version"],
        "candidate_accuracy": new["accuracy"],
        "candidate_macro_f1": new["macro_f1"],
        "current_version": None,
        "current_accuracy": None,
        "current_macro_f1": None,
        "min_gain": min_gain,
        "data_changed": None,
    }
    if current is None:
        result.update(promote=True, reason="No current model exists.")
        return result

    old = current["test_metrics"]
    result.update(
        current_version=current["version"],
        current_accuracy=old["accuracy"],
        current_macro_f1=old["macro_f1"],
        data_changed=(
            current["data"]["train_sha256"] != candidate["data"]["train_sha256"]
            or current["data"]["test_sha256"] != candidate["data"]["test_sha256"]
        ),
    )
    gain = round(new["macro_f1"] - old["macro_f1"], 4)
    result["macro_f1_change"] = gain
    result["accuracy_change"] = round(new["accuracy"] - old["accuracy"], 4)

    if new["accuracy"] < old["accuracy"]:
        result.update(
            promote=False,
            reason="Accuracy is lower than the current model, so it is not promoted.",
        )
    elif gain < min_gain:
        result.update(
            promote=False,
            reason=(
                f"Macro F1 changed by {gain:+.2%}; at least {min_gain:+.2%} is "
                "needed, so the current model is kept."
            ),
        )
    else:
        result.update(
            promote=True, reason=f"Macro F1 improved by {gain:+.2%}."
        )
    return result


def render(decision: dict) -> str:
    def pct(value):
        return "-" if value is None else f"{value:.1%}"

    verdict = "PROMOTE" if decision["promote"] else "KEEP CURRENT MODEL"
    lines = [
        "## Email model retraining",
        "",
        f"**Decision: {verdict}.** {decision['reason']}",
        "",
        "| | Current | Candidate |",
        "|---|---|---|",
        f"| Version | {decision['current_version'] or '-'} "
        f"| {decision['candidate_version']} |",
        f"| Accuracy | {pct(decision['current_accuracy'])} "
        f"| {pct(decision['candidate_accuracy'])} |",
        f"| Macro F1 | {pct(decision['current_macro_f1'])} "
        f"| {pct(decision['candidate_macro_f1'])} |",
        "",
    ]
    if decision["data_changed"]:
        lines.append("The training or test data differs from the current model's.")
    elif decision["data_changed"] is False:
        lines.append("The data is the same as the current model's.")
    if decision["promote"]:
        lines += [
            "",
            "Download the `email-model-promoted` artifact, copy `model.json` and "
            "`metadata.json` into `models/email_status/`, and commit them.",
        ]
    return "\n".join(lines) + "\n"


def run(work: Path, min_gain: float, apply: bool, seed: int, current_dir: Path):
    work = Path(work)
    candidate_dir = work / "candidate"
    if candidate_dir.exists():
        shutil.rmtree(candidate_dir)
    candidate = train.run_training(candidate_dir, seed)

    metadata_file = Path(current_dir) / "metadata.json"
    current = None
    if metadata_file.is_file():
        current = json.loads(metadata_file.read_text("utf-8"))
    decision = decide(current, candidate, min_gain)

    promoted_dir = work / "promoted"
    if promoted_dir.exists():
        shutil.rmtree(promoted_dir)
    if decision["promote"]:
        shutil.copytree(candidate_dir, promoted_dir)
        if apply:
            shutil.copytree(candidate_dir, current_dir, dirs_exist_ok=True)

    (work / "decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    summary = render(decision)
    (work / "summary.md").write_text(summary, encoding="utf-8")
    return decision, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", default="build/ml", help="output folder")
    parser.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN)
    parser.add_argument("--seed", type=int, default=train.DEFAULT_SEED)
    parser.add_argument(
        "--apply", action="store_true",
        help="copy a promoted model over models/email_status",
    )
    args = parser.parse_args(argv)

    _, summary = run(
        Path(args.work), args.min_gain, args.apply, args.seed, CURRENT_DIR
    )
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
