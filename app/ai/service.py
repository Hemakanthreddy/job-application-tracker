"""Guardrails around every model call.

For each request this layer: loads the versioned prompt, checks the cache,
calls the provider, validates the answer against a Pydantic schema (with one
retry), and records a usage event. Input text is never written to the usage
log, so personal data such as resumes is not stored.
"""

import hashlib
import json
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from datetime import UTC, datetime

from pydantic import BaseModel, ValidationError

from app.ai.prompts import load_prompt
from app.ai.providers import (
    LLMRequest,
    LLMResponse,
    ProviderError,
    get_provider,
)
from app.ai.schemas import AIMeta, UsageEvent, UsageGroup, UsageSummary

logger = logging.getLogger("app.ai")

CACHE_SIZE = 256
USAGE_HISTORY = 500


class AIOutputError(RuntimeError):
    """The model did not return output that matches the expected schema."""


def _percentile(values: list[float], percent: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return ordered[rank - 1]


def _rate(part: int, whole: int) -> float:
    return round(part * 100 / whole, 1) if whole else 0.0


def _is_live(event: UsageEvent) -> bool:
    return event.success and not event.cached


def _group(name: str, events: list[UsageEvent]) -> UsageGroup:
    live = [e.latency_ms for e in events if _is_live(e)]
    return UsageGroup(
        name=name,
        calls=len(events),
        cache_hits=sum(e.cached for e in events),
        failures=sum(not e.success for e in events),
        avg_live_latency_ms=round(sum(live) / len(live), 1) if live else 0.0,
        input_tokens=sum(e.input_tokens for e in events),
        output_tokens=sum(e.output_tokens for e in events),
    )


class UsageLog:
    def __init__(self, size: int = USAGE_HISTORY):
        self._size = size
        self._events: deque[UsageEvent] = deque(maxlen=size)
        self._lock = threading.Lock()
        self._since = datetime.now(UTC).isoformat(timespec="seconds")

    def record(self, event: UsageEvent) -> None:
        with self._lock:
            self._events.append(event)

        logger.info(
            "ai_call task=%s prompt=%s provider=%s cached=%s success=%s "
            "latency_ms=%.1f tokens_in=%d tokens_out=%d",
            event.task, event.prompt_version, event.provider, event.cached,
            event.success, event.latency_ms, event.input_tokens,
            event.output_tokens,
        )

    def events(self) -> list[UsageEvent]:
        """A copy of the recorded events, oldest first."""
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._since = datetime.now(UTC).isoformat(timespec="seconds")

    def summary(self, recent: int = 20) -> UsageSummary:
        with self._lock:
            events = list(self._events)
            since = self._since

        calls = len(events)
        live = [e.latency_ms for e in events if _is_live(e)]
        failures = sum(not e.success for e in events)
        cache_hits = sum(e.cached for e in events)

        by_task: dict[str, list[UsageEvent]] = {}
        by_provider: dict[str, list[UsageEvent]] = {}
        for event in events:
            by_task.setdefault(event.task, []).append(event)
            by_provider.setdefault(event.provider, []).append(event)

        return UsageSummary(
            total_calls=calls,
            cache_hits=cache_hits,
            failures=failures,
            avg_latency_ms=(
                round(sum(e.latency_ms for e in events) / calls, 2)
                if calls else 0.0
            ),
            input_tokens=sum(e.input_tokens for e in events),
            output_tokens=sum(e.output_tokens for e in events),
            calls_by_task={name: len(items) for name, items in by_task.items()},
            recent=events[-recent:][::-1] if recent else [],
            live_calls=len(live),
            cache_hit_rate=_rate(cache_hits, calls),
            failure_rate=_rate(failures, calls),
            avg_live_latency_ms=(
                round(sum(live) / len(live), 1) if live else 0.0
            ),
            p95_live_latency_ms=round(_percentile(live, 95), 1),
            max_live_latency_ms=round(max(live), 1) if live else 0.0,
            history_limit=self._size,
            since=since,
            by_task=[_group(n, items) for n, items in sorted(by_task.items())],
            by_provider=[
                _group(n, items) for n, items in sorted(by_provider.items())
            ],
        )


class ResponseCache:
    """Small in-memory LRU cache so identical requests cost nothing."""

    def __init__(self, size: int = CACHE_SIZE):
        self._size = size
        self._data: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def set(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._size:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


usage_log = UsageLog()
response_cache = ResponseCache()


def _cache_key(task: str, version: str, provider: str, payload: dict) -> str:
    raw = json.dumps(
        [task, version, provider, payload], sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse(response: LLMResponse, schema: type[BaseModel]) -> BaseModel:
    try:
        return schema.model_validate_json(response.text)
    except (ValidationError, ValueError) as error:
        raise AIOutputError(f"Invalid model output: {error}") from error


def run_task(
    task: str,
    payload: dict,
    schema: type[BaseModel],
) -> tuple[BaseModel, AIMeta]:
    version, system_prompt = load_prompt(task)
    provider = get_provider()
    key = _cache_key(task, version, provider.name, payload)

    cached = response_cache.get(key)
    if cached is not None:
        usage_log.record(UsageEvent(
            task=task, prompt_version=version, provider=provider.name,
            latency_ms=0.0, input_tokens=0, output_tokens=0,
            cached=True, success=True,
        ))
        return (
            schema.model_validate(cached),
            AIMeta(prompt_version=version, provider=provider.name, cached=True),
        )

    request = LLMRequest(
        task=task,
        prompt_version=version,
        system_prompt=system_prompt,
        payload=payload,
        output_schema=schema.model_json_schema(),
    )

    started = time.perf_counter()
    input_tokens = output_tokens = 0
    last_error: AIOutputError | None = None

    for _attempt in range(2):  # one retry on invalid output
        try:
            response = provider.generate(request)
        except ProviderError:
            # Not reachable, model missing, timeout... Nothing to retry, and
            # nothing to cache. Record it and show the message to the user.
            usage_log.record(UsageEvent(
                task=task, prompt_version=version, provider=provider.name,
                latency_ms=(time.perf_counter() - started) * 1000,
                input_tokens=input_tokens, output_tokens=output_tokens,
                cached=False, success=False,
            ))
            raise

        input_tokens += response.input_tokens
        output_tokens += response.output_tokens

        try:
            result = _parse(response, schema)
        except AIOutputError as error:
            last_error = error
            continue

        usage_log.record(UsageEvent(
            task=task, prompt_version=version, provider=provider.name,
            latency_ms=(time.perf_counter() - started) * 1000,
            input_tokens=input_tokens, output_tokens=output_tokens,
            cached=False, success=True,
        ))
        response_cache.set(key, result.model_dump())

        return (
            result,
            AIMeta(prompt_version=version, provider=provider.name, cached=False),
        )

    usage_log.record(UsageEvent(
        task=task, prompt_version=version, provider=provider.name,
        latency_ms=(time.perf_counter() - started) * 1000,
        input_tokens=input_tokens, output_tokens=output_tokens,
        cached=False, success=False,
    ))
    raise last_error  # type: ignore[misc]
