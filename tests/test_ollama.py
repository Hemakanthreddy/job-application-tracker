"""Tests for the Ollama provider.

No real Ollama is needed. A fake one is built from httpx.MockTransport, so the
exact requests the app sends and the errors it shows can be checked.
"""

import json

import httpx
import pytest

from app.ai import heuristics, providers
from app.ai.providers import LLMRequest, OllamaProvider, ProviderError
from app.ai.service import response_cache, usage_log

JOB_TEXT = (
    "Backend Developer Intern at Acme Robotics\n"
    "Location: Hyderabad\nWe use Python, FastAPI and Docker.\n"
)
GOOD_ANSWER = json.dumps(heuristics.extract_job(JOB_TEXT))


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    for name in ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AI_PROVIDER", "mock")
    response_cache.clear()
    usage_log.clear()
    yield
    response_cache.clear()
    usage_log.clear()


def chat_reply(content, prompt_tokens=11, output_tokens=7):
    return httpx.Response(200, json={
        "message": {"role": "assistant", "content": content},
        "prompt_eval_count": prompt_tokens,
        "eval_count": output_tokens,
    })


def make_provider(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaProvider(client=client, **kwargs)


def use_ollama(monkeypatch, handler, **kwargs):
    """Make the app use an Ollama that answers through `handler`."""
    monkeypatch.setitem(
        providers._REGISTRY, "ollama", lambda: make_provider(handler, **kwargs)
    )
    monkeypatch.setenv("AI_PROVIDER", "ollama")


def sample_request():
    return LLMRequest(
        task="extract_job", prompt_version="v1",
        system_prompt="Extract job details.",
        payload={"text": JOB_TEXT},
        output_schema={"type": "object", "properties": {"role": {}}},
    )


# ---------- the request that is sent ----------

def test_request_shape():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["body"] = json.loads(request.content)
        return chat_reply(GOOD_ANSWER)

    make_provider(handler).generate(sample_request())

    body = seen["body"]
    assert seen["method"] == "POST"
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert body["model"] == "llama3.2"
    assert body["stream"] is False
    assert body["format"] == {"type": "object", "properties": {"role": {}}}
    assert body["options"]["temperature"] == 0
    system, user = body["messages"]
    assert system["role"] == "system"
    assert system["content"].startswith("Extract job details.")
    assert '"properties"' in system["content"]  # schema also in the prompt
    assert user == {"role": "user", "content": json.dumps({"text": JOB_TEXT})}


def test_format_is_plain_json_without_a_schema():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return chat_reply("{}")

    request = LLMRequest("draft", "v1", "Write.", {"a": 1})
    make_provider(handler).generate(request)

    assert seen["body"]["format"] == "json"


def test_token_counts_come_from_ollama():
    provider = make_provider(lambda r: chat_reply(GOOD_ANSWER, 123, 45))

    response = provider.generate(sample_request())

    assert response.text == GOOD_ANSWER
    assert (response.input_tokens, response.output_tokens) == (123, 45)


def test_token_counts_are_estimated_when_missing():
    provider = make_provider(
        lambda r: httpx.Response(200, json={"message": {"content": "{}"}})
    )

    response = provider.generate(sample_request())

    assert response.input_tokens >= 1
    assert response.output_tokens >= 1


# ---------- settings ----------

def test_settings_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example.test:9999/")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "30")

    provider = OllamaProvider()

    assert provider.base_url == "http://example.test:9999"
    assert provider.model == "qwen2.5:3b"
    assert provider.timeout == 30
    assert provider.name == "ollama:qwen2.5:3b"


def test_defaults():
    provider = OllamaProvider()

    assert provider.base_url == "http://localhost:11434"
    assert provider.model == "llama3.2"
    assert provider.timeout == 120


@pytest.mark.parametrize("bad", ["abc", "0", "-5"])
def test_invalid_timeout_is_rejected(monkeypatch, bad):
    monkeypatch.setenv("OLLAMA_TIMEOUT", bad)

    with pytest.raises(ProviderError, match="OLLAMA_TIMEOUT"):
        OllamaProvider()


def test_invalid_url_is_rejected(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "localhost:11434")

    with pytest.raises(ProviderError, match="http://"):
        OllamaProvider()


# ---------- end to end through the API ----------

def test_full_flow_through_the_api(client, monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return chat_reply(GOOD_ANSWER, 50, 20)

    use_ollama(monkeypatch, handler)

    first = client.post("/ai/extract-job", json={"text": JOB_TEXT})
    second = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert first.status_code == 200
    assert first.json()["result"]["company"] == "Acme Robotics"
    assert first.json()["meta"]["provider"] == "ollama:llama3.2"
    assert first.json()["meta"]["cached"] is False
    assert second.json()["meta"]["cached"] is True
    assert len(calls) == 1  # the second answer came from the cache

    usage = client.get("/ai/usage").json()
    assert usage["total_calls"] == 2
    assert usage["cache_hits"] == 1
    assert usage["input_tokens"] == 50


def test_cache_is_separate_per_model(client, monkeypatch):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)["model"])
        return chat_reply(GOOD_ANSWER)

    use_ollama(monkeypatch, handler, model="model-a")
    client.post("/ai/extract-job", json={"text": JOB_TEXT})
    use_ollama(monkeypatch, handler, model="model-b")
    client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert calls == ["model-a", "model-b"]


def test_invalid_json_is_retried_once_then_502(client, monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return chat_reply("Sure! Here is the job: not json")

    use_ollama(monkeypatch, handler)

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 502
    assert len(calls) == 2
    assert client.get("/ai/usage").json()["failures"] >= 1


def test_invalid_json_then_valid_json_succeeds(client, monkeypatch):
    answers = iter(["oops", GOOD_ANSWER])
    use_ollama(monkeypatch, lambda r: chat_reply(next(answers)))

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 200


# ---------- clear errors ----------

def test_ollama_not_running_shows_a_clear_error(client, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")

    use_ollama(monkeypatch, handler)

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 503
    assert "Could not connect to Ollama" in response.json()["detail"]
    assert "Is Ollama running" in response.json()["detail"]
    assert client.get("/ai/usage").json()["failures"] == 1


def test_failed_calls_are_not_cached(client, monkeypatch):
    state = {"up": False}

    def handler(request):
        if not state["up"]:
            raise httpx.ConnectError("refused")
        return chat_reply(GOOD_ANSWER)

    use_ollama(monkeypatch, handler)

    assert client.post("/ai/extract-job", json={"text": JOB_TEXT}).status_code == 503
    state["up"] = True
    assert client.post("/ai/extract-job", json={"text": JOB_TEXT}).status_code == 200


def test_timeout_shows_a_clear_error(client, monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("slow")

    use_ollama(monkeypatch, handler, timeout=7)

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 503
    assert "did not answer within 7 seconds" in response.json()["detail"]


def test_missing_model_tells_you_how_to_download_it(client, monkeypatch):
    def handler(request):
        return httpx.Response(404, json={"error": "model 'llama3.2' not found"})

    use_ollama(monkeypatch, handler)

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 503
    assert "ollama pull llama3.2" in response.json()["detail"]


def test_server_error_is_reported_with_its_message(client, monkeypatch):
    use_ollama(
        monkeypatch,
        lambda r: httpx.Response(500, json={"error": "out of memory"}),
    )

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 503
    assert "HTTP 500" in response.json()["detail"]
    assert "out of memory" in response.json()["detail"]


@pytest.mark.parametrize("reply", [
    httpx.Response(200, json={"unexpected": True}),
    httpx.Response(200, json=["a list"]),
    httpx.Response(200, text="not json at all"),
])
def test_unexpected_responses_are_errors(client, monkeypatch, reply):
    use_ollama(monkeypatch, lambda r: reply)

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 503
    assert "Ollama returned" in response.json()["detail"]


def test_bad_settings_show_a_clear_error(client, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "soon")

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 503
    assert "OLLAMA_TIMEOUT" in response.json()["detail"]


def test_unknown_provider_shows_a_clear_error(client, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nonsense")

    response = client.post("/ai/extract-job", json={"text": JOB_TEXT})

    assert response.status_code == 503
    assert "nonsense" in response.json()["detail"]


# ---------- /ai/status ----------

def test_status_for_the_built_in_engine(client):
    body = client.get("/ai/status").json()

    assert body["provider"] == "mock"
    assert body["engine"] == "rule-based"
    assert body["model"] is None


def test_status_check_for_the_built_in_engine(client):
    body = client.get("/ai/status?check=true").json()

    assert body["reachable"] is True
    assert body["model_available"] is True


def test_status_without_check_does_not_call_ollama(client, monkeypatch):
    calls = []
    use_ollama(monkeypatch, lambda r: calls.append(r) or chat_reply("{}"))

    body = client.get("/ai/status").json()

    assert body["provider"] == "ollama:llama3.2"
    assert body["engine"] == "language model"
    assert body["model"] == "llama3.2"
    assert calls == []


def tags(*names):
    return lambda request: httpx.Response(
        200, json={"models": [{"name": n, "model": n} for n in names]}
    )


def test_status_check_model_ready(client, monkeypatch):
    use_ollama(monkeypatch, tags("llama3.2:latest"))

    body = client.get("/ai/status?check=true").json()

    assert body["reachable"] is True
    assert body["model_available"] is True
    assert "ready" in body["message"]


def test_status_check_model_missing(client, monkeypatch):
    use_ollama(monkeypatch, tags("mistral:latest"))

    body = client.get("/ai/status?check=true").json()

    assert body["reachable"] is True
    assert body["model_available"] is False
    assert "ollama pull llama3.2" in body["message"]


def test_status_check_ollama_down(client, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")

    use_ollama(monkeypatch, handler)

    body = client.get("/ai/status?check=true").json()

    assert body["reachable"] is False
    assert body["model_available"] is False
    assert "Could not connect to Ollama" in body["message"]


def test_status_with_a_specific_model_tag(client, monkeypatch):
    use_ollama(monkeypatch, tags("qwen2.5:3b"), model="qwen2.5:3b")

    assert client.get("/ai/status?check=true").json()["model_available"] is True


def test_status_with_bad_provider_setting(client, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nonsense")

    assert client.get("/ai/status").status_code == 503
