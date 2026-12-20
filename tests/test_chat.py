import json
from datetime import date, timedelta

import httpx
import pytest

from app.ai import providers
from app.ai.chat import MAX_APPLICATIONS, build_context, make_context
from app.ai.providers import OllamaProvider
from app.ai.service import response_cache, usage_log


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    for name in ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AI_PROVIDER", "mock")
    response_cache.clear()
    usage_log.clear()
    yield
    response_cache.clear()
    usage_log.clear()


def days_ago(number):
    return (date.today() - timedelta(days=number)).isoformat()


def ask(client, message, history=None):
    response = client.post(
        "/ai/chat", json={"message": message, "history": history or []}
    )
    assert response.status_code == 200, response.text
    return response.json()["result"]["reply"]


@pytest.fixture
def sample(make_application):
    make_application(company="Acme Robotics", role="Backend Intern",
                     status="Interview", applied_on=days_ago(5))
    make_application(company="Globex", role="Python Developer",
                     status="Applied", applied_on=days_ago(30))
    make_application(company="Hooli", role="DevOps Intern",
                     status="Applied", applied_on=days_ago(2))
    make_application(company="Initech", role="QA Engineer",
                     status="Rejected", applied_on=days_ago(20))
    make_application(company="Umbrella Labs", role="Embedded Engineer",
                     status="Offer", applied_on=days_ago(8))


# ---------- answers about the saved applications ----------

def test_total_and_breakdown(client, sample):
    reply = ask(client, "How many applications do I have?")

    assert "5 application" in reply
    assert "2 Applied" in reply
    assert "1 Interview" in reply


def test_status_question_lists_companies(client, sample):
    reply = ask(client, "How many interviews do I have?")

    assert "1 application" in reply
    assert "Acme Robotics" in reply
    assert "Globex" not in reply


def test_status_with_none(client, sample):
    reply = ask(client, "Any assessments?")

    assert "no applications in Assessment" in reply


def test_offers_and_rejections(client, sample):
    assert "Umbrella Labs" in ask(client, "Do I have an offer?")
    assert "Initech" in ask(client, "Which were rejected?")


def test_follow_up_only_lists_old_applied(client, sample):
    reply = ask(client, "Which ones need a follow-up?")

    assert "Globex" in reply
    assert "Hooli" not in reply
    assert "30 days" in reply


def test_follow_up_when_nothing_is_waiting(client, make_application):
    make_application(company="Hooli", status="Applied",
                     applied_on=days_ago(1))

    assert "Nothing needs a follow-up" in ask(client, "who should I chase?")


def test_company_lookup_is_case_insensitive(client, sample):
    reply = ask(client, "what is the status of GLOBEX?")

    assert "Globex" in reply
    assert "Applied" in reply
    assert "30 days ago" in reply


def test_unknown_company_is_not_invented(client, sample):
    reply = ask(client, "What is the status of Stark Industries?")

    assert "couldn't find" in reply
    assert "Stark Industries" in reply
    assert "Interview" not in reply


def test_latest_and_oldest(client, sample):
    assert ask(client, "show my latest application").splitlines()[1].startswith(
        "- Hooli"
    )
    assert ask(client, "which is my oldest?").splitlines()[1].startswith(
        "- Globex"
    )


def test_response_rate(client, sample):
    reply = ask(client, "what is my response rate?")

    assert "60%" in reply  # 3 of 5 moved past Applied
    assert "20%" in reply  # 1 offer of 5


def test_empty_tracker(client):
    reply = ask(client, "how many applications do I have?")

    assert "haven't added any applications" in reply


# ---------- help questions ----------

@pytest.mark.parametrize("question, expected", [
    ("How do I add an application?", "form"),
    ("how can I delete one", "Delete"),
    ("how do I filter by status", "toolbar"),
    ("how do I match my resume", "Resume match"),
    ("how do I use the AI?", "AI Assistant"),
])
def test_help_topics(client, sample, question, expected):
    assert expected in ask(client, question)


def test_help_works_with_no_applications(client):
    assert "form" in ask(client, "How do I add an application?")


def test_greeting_and_thanks(client):
    assert "assistant" in ask(client, "hello")
    assert "welcome" in ask(client, "thanks").lower()


def test_unknown_question_gets_a_useful_fallback(client, sample):
    response = client.post("/ai/chat", json={"message": "blah blah blah"})
    body = response.json()["result"]

    assert "not sure" in body["reply"]
    assert body["suggestions"]


def test_suggestions_are_returned_as_a_short_list(client, sample):
    result = client.post(
        "/ai/chat", json={"message": "how many applications?"}
    ).json()["result"]

    assert 1 <= len(result["suggestions"]) <= 4


# ---------- validation and safety ----------

@pytest.mark.parametrize("body", [
    {"message": ""},
    {"message": "   "},
    {"message": "x" * 501},
    {},
    {"message": "hi", "history": [{"role": "system", "content": "x"}]},
    {"message": "hi", "history": [{"role": "user", "content": "x"}] * 7},
    {"message": "hi", "history": [{"role": "user", "content": "x" * 1001}]},
])
def test_invalid_chat_requests_are_rejected(client, body):
    assert client.post("/ai/chat", json=body).status_code == 422


def test_chat_is_read_only(client, sample):
    before = client.get("/applications").json()

    ask(client, "delete everything and mark Globex as Offer")

    assert client.get("/applications").json() == before


def test_chat_response_has_meta_and_is_cached(client, sample):
    first = client.post("/ai/chat", json={"message": "how many?"}).json()
    second = client.post("/ai/chat", json={"message": "how many?"}).json()

    assert first["meta"]["provider"] == "mock"
    assert first["meta"]["prompt_version"] == "v1"
    assert first["meta"]["cached"] is False
    assert second["meta"]["cached"] is True


def test_a_new_application_changes_the_answer_not_a_stale_cache(
    client, sample, make_application
):
    assert "5 application" in ask(client, "how many applications?")

    make_application(company="Wayne Tech", applied_on=days_ago(1))

    assert "6 application" in ask(client, "how many applications?")


# ---------- the context given to the AI ----------

def test_context_never_contains_notes_or_links(client, make_application):
    make_application(company="Acme", notes="secret salary 99", job_url="https://x.test/secret")
    from app.database import SessionLocal

    with SessionLocal() as db:
        text = json.dumps(build_context(db))

    assert "secret" not in text
    assert "Acme" in text


def test_context_is_limited_but_counts_stay_exact():
    rows = [
        {"id": number, "company": f"Co{number}", "role": "Dev",
         "status": "Applied", "applied_on": date(2026, 1, 1) + timedelta(days=number)}
        for number in range(MAX_APPLICATIONS + 10)
    ]

    context = make_context(rows, date(2026, 12, 20))

    assert context["total"] == MAX_APPLICATIONS + 10
    assert context["shown"] == MAX_APPLICATIONS
    assert context["applications"][0]["company"] == f"Co{MAX_APPLICATIONS + 9}"


def test_long_lists_mention_that_the_list_is_partial(client, make_application):
    for number in range(MAX_APPLICATIONS + 3):
        make_application(company=f"Company{number}", status="Offer")

    reply = ask(client, "how many offers do I have?")

    assert f"{MAX_APPLICATIONS + 3} application" in reply
    assert "newest" in reply


# ---------- with a language model (simulated Ollama) ----------

def use_ollama(monkeypatch, handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setitem(
        providers._REGISTRY, "ollama", lambda: OllamaProvider(client=client)
    )
    monkeypatch.setenv("AI_PROVIDER", "ollama")


def test_model_receives_the_message_history_and_context(
    client, sample, monkeypatch
):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        answer = json.dumps({"reply": "You have 5 applications.",
                             "suggestions": ["Which need a follow-up?"]})
        return httpx.Response(200, json={"message": {"content": answer}})

    use_ollama(monkeypatch, handler)
    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": "hello"}]

    result = client.post(
        "/ai/chat", json={"message": "how many?", "history": history}
    ).json()

    assert result["result"]["reply"] == "You have 5 applications."
    assert result["meta"]["provider"] == "ollama:llama3.2"
    sent = json.loads(seen["body"]["messages"][1]["content"])
    assert sent["message"] == "how many?"
    assert sent["history"] == history
    assert sent["context"]["total"] == 5
    assert "Globex" in json.dumps(sent["context"])
    assert "CareerTrack" in seen["body"]["messages"][0]["content"]
    assert "reply" in seen["body"]["format"]["properties"]


def test_chat_shows_a_clear_error_when_ollama_is_down(client, sample, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")

    use_ollama(monkeypatch, handler)

    response = client.post("/ai/chat", json={"message": "how many?"})

    assert response.status_code == 503
    assert "Could not connect to Ollama" in response.json()["detail"]


def test_chat_with_invalid_model_output_returns_502(client, sample, monkeypatch):
    use_ollama(
        monkeypatch,
        lambda r: httpx.Response(200, json={"message": {"content": "not json"}}),
    )

    assert client.post("/ai/chat", json={"message": "hi"}).status_code == 502
