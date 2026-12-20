import re
from pathlib import Path

import pytest

from app.ai.schemas import UsageEvent
from app.ai.service import UsageLog, _percentile, response_cache, usage_log

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "mock")
    response_cache.clear()
    usage_log.clear()
    yield
    response_cache.clear()
    usage_log.clear()


def event(**overrides):
    values = {
        "task": "extract_job", "prompt_version": "v1", "provider": "mock",
        "latency_ms": 100.0, "input_tokens": 10, "output_tokens": 5,
        "cached": False, "success": True,
    }
    values.update(overrides)
    return UsageEvent(**values)


# ---------- the numbers ----------

def test_percentile_uses_nearest_rank():
    values = [float(n) for n in range(1, 101)]

    assert _percentile(values, 95) == 95.0
    assert _percentile(values, 50) == 50.0
    assert _percentile([7.0], 95) == 7.0
    assert _percentile([], 95) == 0.0


def test_empty_log_summary_is_all_zeros():
    summary = UsageLog().summary()

    assert summary.total_calls == 0
    assert summary.cache_hit_rate == 0.0
    assert summary.failure_rate == 0.0
    assert summary.p95_live_latency_ms == 0.0
    assert summary.by_task == []
    assert summary.recent == []


def test_rates_and_latency_ignore_cached_and_failed_calls():
    log = UsageLog()
    log.record(event(latency_ms=100.0))
    log.record(event(latency_ms=300.0))
    log.record(event(latency_ms=0.0, cached=True))
    log.record(event(latency_ms=5000.0, success=False))

    summary = log.summary()

    assert summary.total_calls == 4
    assert summary.live_calls == 2
    assert summary.cache_hit_rate == 25.0
    assert summary.failure_rate == 25.0
    # Only the two live calls count, so the cached 0 ms and the failed
    # 5000 ms do not distort the speed figures.
    assert summary.avg_live_latency_ms == 200.0
    assert summary.max_live_latency_ms == 300.0
    assert summary.p95_live_latency_ms == 300.0


def test_groups_by_task_and_by_provider():
    log = UsageLog()
    log.record(event(task="extract_job", provider="mock", latency_ms=10.0))
    log.record(event(task="chat", provider="mock", latency_ms=30.0))
    log.record(event(task="chat", provider="ollama:llama3.2", latency_ms=900.0,
                     input_tokens=100, output_tokens=40))
    log.record(event(task="chat", provider="ollama:llama3.2", success=False))

    summary = log.summary()
    tasks = {group.name: group for group in summary.by_task}
    providers = {group.name: group for group in summary.by_provider}

    assert tasks["chat"].calls == 3
    assert tasks["chat"].failures == 1
    assert tasks["extract_job"].calls == 1
    assert providers["ollama:llama3.2"].calls == 2
    assert providers["ollama:llama3.2"].avg_live_latency_ms == 900.0
    assert providers["ollama:llama3.2"].input_tokens == 110
    assert providers["mock"].avg_live_latency_ms == 20.0


def test_history_is_limited_and_reported():
    log = UsageLog(size=3)
    for number in range(5):
        log.record(event(latency_ms=float(number)))

    summary = log.summary()

    assert summary.total_calls == 3
    assert summary.history_limit == 3


def test_recent_is_newest_first_and_can_be_limited():
    log = UsageLog()
    for number in range(5):
        log.record(event(latency_ms=float(number)))

    assert log.summary(recent=2).recent[0].latency_ms == 4.0
    assert len(log.summary(recent=2).recent) == 2
    assert log.summary(recent=0).recent == []


def test_events_get_a_timestamp_and_the_log_a_start_time():
    log = UsageLog()
    log.record(event())

    summary = log.summary()

    assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", summary.recent[0].at)
    assert summary.since


# ---------- through the API ----------

def test_usage_endpoint_reports_the_new_fields(client):
    text = "Backend Developer Intern at Acme Robotics. Python and Docker."
    client.post("/ai/extract-job", json={"text": text})
    client.post("/ai/extract-job", json={"text": text})
    client.post("/ai/chat", json={"message": "how many applications do I have?"})

    body = client.get("/ai/usage").json()

    assert body["total_calls"] == 3
    assert body["cache_hits"] == 1
    assert body["cache_hit_rate"] == 33.3
    assert body["live_calls"] == 2
    assert {group["name"] for group in body["by_task"]} == {"extract_job", "chat"}
    assert body["by_provider"][0]["name"] == "mock"
    assert "Acme Robotics" not in str(body)


def test_usage_recent_parameter_is_validated(client):
    assert client.get("/ai/usage?recent=5").status_code == 200
    assert client.get("/ai/usage?recent=-1").status_code == 422
    assert client.get("/ai/usage?recent=101").status_code == 422


def test_provider_failures_show_up_in_the_numbers(client, monkeypatch):
    import httpx

    from app.ai import providers

    def refuse(request):
        raise httpx.ConnectError("refused")

    http = httpx.Client(transport=httpx.MockTransport(refuse))
    monkeypatch.setitem(
        providers._REGISTRY, "ollama",
        lambda: providers.OllamaProvider(client=http),
    )
    monkeypatch.setenv("AI_PROVIDER", "ollama")

    client.post("/ai/chat", json={"message": "hello"})

    body = client.get("/ai/usage").json()
    assert body["failures"] == 1
    assert body["failure_rate"] == 100.0
    assert body["live_calls"] == 0


# ---------- the page ----------

def test_monitoring_page_is_served(client):
    response = client.get("/monitoring")

    assert response.status_code == 200
    assert response.text.startswith("<!DOCTYPE html>")
    assert "AI Monitoring" in response.text


def test_monitoring_assets_are_served(client):
    assert client.get("/static/monitoring.js").status_code == 200
    assert client.get("/static/monitoring.css").status_code == 200


def test_monitoring_script_only_uses_ids_that_exist():
    html = (FRONTEND / "monitoring.html").read_text(encoding="utf-8")
    script = (FRONTEND / "monitoring.js").read_text(encoding="utf-8")

    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    used = set(re.findall(r'\b(?:el|setText|fillRows)\("([^"]+)"', script))

    assert used
    assert used - html_ids == set()
    assert len(re.findall(r'\bid="([^"]+)"', html)) == len(html_ids)


def test_monitoring_script_never_writes_html():
    script = (FRONTEND / "monitoring.js").read_text(encoding="utf-8")

    assert "innerHTML" not in script
    assert "insertAdjacentHTML" not in script


def test_dashboard_links_to_the_monitoring_page():
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")

    assert 'href="/monitoring"' in html
