import json
from pathlib import Path

import pytest

from app.ai.feedback import FeedbackStore, feedback_path
from app.ai.service import response_cache, usage_log
from evals import feedback_to_cases

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "mock")
    response_cache.clear()
    usage_log.clear()
    yield
    response_cache.clear()
    usage_log.clear()


def rate(client, rating="up", **overrides):
    body = {
        "rating": rating,
        "message": "How many interviews do I have?",
        "reply": "You have 2 applications in Interview.",
        "provider": "mock",
        "prompt_version": "v1",
    }
    body.update(overrides)
    return client.post("/ai/feedback", json=body)


def stored_lines():
    path = feedback_path()
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


# ---------- saving ----------

def test_feedback_is_saved_as_one_json_line(client):
    response = rate(client, "down", comment="Wrong count")

    assert response.status_code == 201
    assert response.json() == {"status": "saved"}
    [entry] = stored_lines()
    assert entry["rating"] == "down"
    assert entry["task"] == "chat"
    assert entry["message"] == "How many interviews do I have?"
    assert entry["reply"] == "You have 2 applications in Interview."
    assert entry["comment"] == "Wrong count"
    assert entry["provider"] == "mock"
    assert entry["at"].startswith("20")


def test_each_rating_adds_a_line(client):
    rate(client, "up")
    rate(client, "down")

    assert [e["rating"] for e in stored_lines()] == ["up", "down"]


def test_unicode_text_is_kept(client):
    rate(client, "up", message="¿Cuántas entrevistas tengo? 面接")

    assert stored_lines()[0]["message"] == "¿Cuántas entrevistas tengo? 面接"


@pytest.mark.parametrize("body", [
    {},
    {"rating": "meh", "message": "x", "reply": "y"},
    {"rating": "up", "message": "", "reply": "y"},
    {"rating": "up", "message": "x", "reply": ""},
    {"rating": "up", "message": "x" * 501, "reply": "y"},
    {"rating": "up", "message": "x", "reply": "y" * 2001},
    {"rating": "up", "message": "x", "reply": "y", "comment": "c" * 301},
    {"rating": "up", "message": "x", "reply": "y", "provider": "p" * 101},
])
def test_invalid_feedback_is_rejected_and_not_saved(client, body):
    assert client.post("/ai/feedback", json=body).status_code == 422
    assert not feedback_path().exists()


def test_unwritable_file_gives_a_clear_error(client, monkeypatch, tmp_path):
    # A directory cannot be opened as a file, so writing fails.
    monkeypatch.setenv("AI_FEEDBACK_FILE", str(tmp_path))

    response = rate(client)

    assert response.status_code == 503
    assert "not writable" in response.json()["detail"]


def test_chatting_alone_never_records_feedback(client, make_application):
    make_application(company="Acme")

    client.post("/ai/chat", json={"message": "how many applications?"})

    assert not feedback_path().exists()


def test_saved_application_data_is_not_in_the_feedback_file(client, make_application):
    make_application(company="SecretCorp", notes="salary 99")
    reply = client.post(
        "/ai/chat", json={"message": "how many applications?"}
    ).json()["result"]["reply"]

    rate(client, "up", message="how many applications?", reply=reply)

    assert "SecretCorp" not in feedback_path().read_text("utf-8")


def test_the_data_folder_is_not_committed():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    # Only the top-level folder: a plain "data/" would also hide ml/data/.
    assert "/data/" in ignored
    assert "data/" not in ignored


# ---------- summary ----------

def test_summary_when_empty(client):
    assert client.get("/ai/feedback/summary").json() == {
        "total": 0, "helpful": 0, "not_helpful": 0, "helpful_rate": 0.0,
    }


def test_summary_counts_and_rate(client):
    for rating in ("up", "up", "down"):
        rate(client, rating)

    assert client.get("/ai/feedback/summary").json() == {
        "total": 3, "helpful": 2, "not_helpful": 1, "helpful_rate": 66.7,
    }


def test_damaged_lines_are_skipped():
    path = feedback_path()
    path.write_text(
        'not json\n{"rating": "up"}\n{"rating": "wow"}\n[1, 2]\n\n',
        encoding="utf-8",
    )

    summary = FeedbackStore().summary()

    assert summary.total == 1
    assert summary.helpful == 1


# ---------- turning feedback into test cases ----------

def entry(rating, message, reply="a reply", **extra):
    return {"rating": rating, "message": message, "reply": reply, **extra}


def test_only_unhelpful_distinct_questions_become_candidates():
    entries = [
        entry("up", "good question"),
        entry("down", "What should I do next?", comment="too vague"),
        entry("down", "what should i do next?"),
        entry("down", "Which are in progress?"),
    ]

    candidates = feedback_to_cases.build_candidates(entries, set())

    messages = [c["message"] for c in candidates]
    assert len(candidates) == 2
    assert "good question" not in messages
    assert sum(m.lower() == "what should i do next?" for m in messages) == 1
    assert all(c["contains"] == [] and c["excludes"] == [] for c in candidates)
    assert candidates[0]["id"] == "feedback-1"


def test_questions_already_in_the_dataset_are_skipped():
    entries = [entry("down", "Hello"), entry("down", "New question")]

    candidates = feedback_to_cases.build_candidates(entries, {"hello"})

    assert [c["message"] for c in candidates] == ["New question"]


def test_script_writes_the_candidates_file(client, tmp_path, capsys):
    rate(client, "down", message="Something the bot got wrong")
    rate(client, "up", message="Something fine")
    out = tmp_path / "candidates.json"

    code = feedback_to_cases.main(["--out", str(out)])

    assert code == 0
    written = json.loads(out.read_text("utf-8"))
    assert [c["message"] for c in written] == ["Something the bot got wrong"]
    assert "1 candidate" in capsys.readouterr().out


def test_script_without_feedback_does_nothing(tmp_path, capsys):
    out = tmp_path / "candidates.json"

    code = feedback_to_cases.main(["--out", str(out)])

    assert code == 0
    assert not out.exists()
    assert "No feedback file" in capsys.readouterr().out


def test_candidates_never_feed_the_quality_gate():
    datasets = {p.name for p in (ROOT / "evals" / "datasets").glob("*.json")}

    assert "chat_candidates.json" not in datasets


# ---------- the page ----------

def test_chat_script_sends_feedback_and_writes_text_only():
    script = (FRONTEND / "app.js").read_text(encoding="utf-8")
    chat_part = script[script.index("Chat assistant (floating button)"):]

    assert '"/ai/feedback"' in chat_part
    assert "innerHTML" not in chat_part


def test_monitoring_page_shows_the_helpful_rate():
    html = (FRONTEND / "monitoring.html").read_text(encoding="utf-8")
    script = (FRONTEND / "monitoring.js").read_text(encoding="utf-8")

    assert 'id="stat-helpful"' in html
    assert "/ai/feedback/summary" in script
