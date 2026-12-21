"""Turn "not helpful" chat feedback into candidate evaluation cases.

Usage:
    python -m evals.feedback_to_cases
    python -m evals.feedback_to_cases --feedback data/ai_feedback.jsonl \
        --out data/chat_candidates.json

Each unhelpful question becomes a candidate. A person must then write what a
good reply should (or should not) mention, and move the case into
evals/datasets/chat.json. The candidates file is never used by the quality
gate, so unreviewed feedback cannot change the scores.
"""

import argparse
import json
import sys
from pathlib import Path

from app.ai.feedback import feedback_path

# Inside data/ (not committed): it holds the questions people asked.
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "chat_candidates.json"


def build_candidates(entries: list[dict], existing_messages: set[str]) -> list[dict]:
    """One candidate per distinct unhelpful question, newest wins."""
    seen = {message.strip().lower() for message in existing_messages}
    candidates = []

    for entry in reversed(entries):
        if entry.get("rating") != "down":
            continue
        message = str(entry.get("message", "")).strip()
        key = message.lower()
        if not message or key in seen:
            continue
        seen.add(key)
        candidates.append({
            "id": f"feedback-{len(candidates) + 1}",
            "message": message,
            "bad_reply": entry.get("reply", ""),
            "comment": entry.get("comment", ""),
            "provider": entry.get("provider", ""),
            "contains": [],
            "excludes": [],
            "note": "Fill in contains/excludes, then move this case into "
                    "chat.json (remove bad_reply, comment, provider, note).",
        })

    return candidates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--feedback", default=str(feedback_path()))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    source = Path(args.feedback)
    if not source.exists():
        print(f"No feedback file at {source}. Rate some chat replies first.")
        return 0

    entries = []
    for line in source.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    chat_file = Path(__file__).parent / "datasets" / "chat.json"
    known = {case["message"] for case in json.loads(chat_file.read_text("utf-8"))}
    candidates = build_candidates(entries, known)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(candidates, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"Wrote {len(candidates)} candidate case(s) to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
