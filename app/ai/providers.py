"""Provider-neutral model interface.

The rest of the app only talks to the LLMProvider protocol. Today the only
built-in provider is "mock" (rule-based, free, deterministic). To use a
real model later, write a class with a ``generate`` method and register it:

    register_provider("my-llm", MyProvider)

then run the app with AI_PROVIDER=my-llm. No other code needs to change.
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from app.ai import heuristics


class ProviderNotConfiguredError(RuntimeError):
    """Raised when AI_PROVIDER names a provider that is not registered."""


@dataclass(frozen=True)
class LLMRequest:
    task: str
    prompt_version: str
    system_prompt: str
    payload: dict


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int


class LLMProvider(Protocol):
    name: str

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Return the model's raw text, which must be a JSON object."""


def estimate_tokens(text: str) -> int:
    """Rough estimate (about 4 characters per token) for usage tracking."""
    return max(1, len(text) // 4)


class MockProvider:
    """Deterministic rule-based provider. No network, no API key, no cost."""

    name = "mock"

    def generate(self, request: LLMRequest) -> LLMResponse:
        payload = request.payload

        if request.task == "extract_job":
            result = heuristics.extract_job(payload["text"])
        elif request.task == "parse_email":
            result = heuristics.analyse_email(payload["text"])
        elif request.task == "match_resume":
            result = heuristics.match_resume(
                payload["resume_text"], payload["job_text"]
            )
        elif request.task == "draft":
            result = heuristics.draft_message(payload)
        else:
            raise ValueError(f"Unknown task: {request.task}")

        text = json.dumps(result)
        prompt_text = request.system_prompt + json.dumps(payload)

        return LLMResponse(
            text=text,
            input_tokens=estimate_tokens(prompt_text),
            output_tokens=estimate_tokens(text),
        )


_REGISTRY: dict[str, Callable[[], LLMProvider]] = {"mock": MockProvider}


def register_provider(name: str, factory: Callable[[], LLMProvider]) -> None:
    _REGISTRY[name] = factory


def get_provider() -> LLMProvider:
    name = os.getenv("AI_PROVIDER", "mock").strip().lower()

    try:
        return _REGISTRY[name]()
    except KeyError:
        available = ", ".join(sorted(_REGISTRY))
        raise ProviderNotConfiguredError(
            f"AI_PROVIDER '{name}' is not available. Registered providers: "
            f"{available}."
        ) from None
