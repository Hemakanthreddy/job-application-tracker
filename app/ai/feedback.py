"""Thumbs up / down feedback on AI replies.

Feedback is only recorded when the user clicks a button. Each entry is one
line of JSON in a local file (default: data/ai_feedback.jsonl, which is not
committed to git). The file holds the question, the reply and the rating so a
bad reply can be turned into a new test case later. It never holds the saved
applications that were given to the AI engine.
"""

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from app.ai.schemas import FeedbackInput, FeedbackSummary

DEFAULT_FILE = Path(__file__).resolve().parents[2] / "data" / "ai_feedback.jsonl"
MAX_ENTRIES_READ = 10_000


def feedback_path() -> Path:
    """Where feedback is stored. Read each time so tests can change it."""
    configured = os.environ.get("AI_FEEDBACK_FILE", "").strip()
    return Path(configured) if configured else DEFAULT_FILE


class FeedbackStore:
    def __init__(self):
        self._lock = threading.Lock()

    def add(self, task: str, item: FeedbackInput) -> dict:
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "task": task,
            "rating": item.rating,
            "message": item.message.strip(),
            "reply": item.reply,
            "provider": item.provider,
            "prompt_version": item.prompt_version,
            "comment": (item.comment or "").strip(),
        }
        path = feedback_path()

        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

        return entry

    def entries(self) -> list[dict]:
        path = feedback_path()

        with self._lock:
            if not path.exists():
                return []
            lines = path.read_text(encoding="utf-8").splitlines()

        found = []
        for line in lines[-MAX_ENTRIES_READ:]:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # skip a damaged line instead of failing
            if isinstance(entry, dict) and entry.get("rating") in ("up", "down"):
                found.append(entry)

        return found

    def summary(self) -> FeedbackSummary:
        entries = self.entries()
        helpful = sum(1 for e in entries if e["rating"] == "up")
        total = len(entries)

        return FeedbackSummary(
            total=total,
            helpful=helpful,
            not_helpful=total - helpful,
            helpful_rate=round(helpful * 100 / total, 1) if total else 0.0,
        )


feedback_store = FeedbackStore()
