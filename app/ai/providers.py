"""Provider-neutral model interface.

The rest of the app only talks to the LLMProvider protocol. Two providers are
built in:

* ``mock``   - rule-based, free, deterministic. The default, and what CI uses.
* ``ollama`` - a real language model running on your own computer through
               Ollama (https://ollama.com). Free, and your text never leaves
               your machine.

Choose one with AI_PROVIDER in .env. To add another provider, write a class
with a ``generate`` method and register it:

    register_provider("my-llm", MyProvider)

No other code needs to change.
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

from app.ai import chat, email_model, heuristics

# Lets AI_PROVIDER and OLLAMA_* in .env apply to the app and to the
# evaluation script. It never overrides variables already set in the
# environment (so tests and CI stay in control).
load_dotenv()


class ProviderError(RuntimeError):
    """The provider could not produce an answer.

    The message is written for the person using the app, for example
    "Could not connect to Ollama...", so the API shows it as is.
    """


class ProviderNotConfiguredError(ProviderError):
    """AI_PROVIDER or a related setting is missing or wrong."""


@dataclass(frozen=True)
class LLMRequest:
    task: str
    prompt_version: str
    system_prompt: str
    payload: dict
    # JSON schema of the answer we expect. Real models use it to produce
    # well-formed output; the mock provider ignores it.
    output_schema: dict | None = None


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ProviderStatus:
    provider: str
    model: str | None
    reachable: bool
    model_available: bool
    message: str


class LLMProvider(Protocol):
    name: str

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Return the model's raw text, which must be a JSON object.

        Raise ProviderError, with a message a person can act on, when no
        answer can be produced (not reachable, model missing, timeout...).
        """


def estimate_tokens(text: str) -> int:
    """Rough estimate (about 4 characters per token) for usage tracking."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------- mock

class MockProvider:
    """Deterministic rule-based provider. No network, no API key, no cost."""

    name = "mock"
    kind = "rule-based"
    model = None

    def generate(self, request: LLMRequest) -> LLMResponse:
        payload = request.payload

        if request.task == "extract_job":
            result = heuristics.extract_job(payload["text"])
        elif request.task == "parse_email":
            result = email_model.improve_analysis(
                payload["text"], heuristics.analyse_email(payload["text"])
            )
        elif request.task == "match_resume":
            result = heuristics.match_resume(
                payload["resume_text"], payload["job_text"]
            )
        elif request.task == "draft":
            result = heuristics.draft_message(payload)
        elif request.task == "chat":
            result = chat.chat_reply(payload)
        else:
            raise ValueError(f"Unknown task: {request.task}")

        text = json.dumps(result)
        prompt_text = request.system_prompt + json.dumps(payload)

        return LLMResponse(
            text=text,
            input_tokens=estimate_tokens(prompt_text),
            output_tokens=estimate_tokens(text),
        )

    def check(self) -> ProviderStatus:
        return ProviderStatus(
            provider=self.name,
            model=None,
            reachable=True,
            model_available=True,
            message="Built-in rule-based engine. No model or setup needed.",
        )


# -------------------------------------------------------------- ollama

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_OLLAMA_TIMEOUT = 120.0  # seconds; the first call loads the model
STATUS_CHECK_TIMEOUT = 5.0


def _timeout_from_env() -> float:
    raw = os.getenv("OLLAMA_TIMEOUT", "").strip()

    if not raw:
        return DEFAULT_OLLAMA_TIMEOUT

    try:
        value = float(raw)
    except ValueError:
        value = 0.0

    if value <= 0:
        raise ProviderNotConfiguredError(
            "OLLAMA_TIMEOUT must be a positive number of seconds, "
            f"for example 120 (got '{raw}')."
        )

    return value


class OllamaProvider:
    """A language model served by a local Ollama (https://ollama.com).

    Settings (all optional, normally in .env):
      OLLAMA_BASE_URL  default http://localhost:11434
      OLLAMA_MODEL     default llama3.2
      OLLAMA_TIMEOUT   seconds to wait for an answer, default 120
    """

    kind = "language model"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        client: httpx.Client | None = None,
    ):
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL
        ).strip().rstrip("/")
        self.model = (
            model or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
        ).strip()
        self.timeout = timeout if timeout is not None else _timeout_from_env()
        # The model is part of the name so cached answers and usage records
        # from different models are never mixed up.
        self.name = f"ollama:{self.model}"
        self._client = client

        if urlparse(self.base_url).scheme not in ("http", "https"):
            raise ProviderNotConfiguredError(
                "OLLAMA_BASE_URL must start with http:// or https:// "
                f"(got '{self.base_url}')."
            )

    # ----- HTTP -----

    def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        timeout: float | None = None,
    ) -> dict:
        url = f"{self.base_url}{path}"
        wait = timeout if timeout is not None else self.timeout

        try:
            if self._client is not None:
                response = self._client.request(
                    method, url, json=body, timeout=wait
                )
            else:
                with httpx.Client(timeout=wait) as client:
                    response = client.request(method, url, json=body)
        except httpx.ConnectError:
            raise ProviderError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Is Ollama running? Start it and try again."
            ) from None
        except httpx.TimeoutException:
            raise ProviderError(
                f"Ollama did not answer within {wait:g} seconds. The model "
                "may still be loading, or this computer is too slow for it. "
                "Try again, use a smaller model, or raise OLLAMA_TIMEOUT."
            ) from None
        except httpx.HTTPError as error:
            raise ProviderError(
                f"Could not talk to Ollama ({type(error).__name__})."
            ) from None

        if response.status_code >= 400:
            raise ProviderError(self._error_message(response))

        try:
            data = response.json()
        except ValueError:
            raise ProviderError("Ollama returned an unreadable response.") from None

        if not isinstance(data, dict):
            raise ProviderError("Ollama returned an unexpected response.")

        return data

    def _error_message(self, response: httpx.Response) -> str:
        try:
            detail = str(response.json().get("error", "")).strip()
        except (ValueError, AttributeError):
            detail = ""

        if response.status_code == 404 and "not found" in detail.lower():
            return (
                f"Ollama does not have the model '{self.model}'. "
                f"Download it with:  ollama pull {self.model}"
            )

        suffix = f": {detail[:200]}" if detail else ""
        return f"Ollama returned an error (HTTP {response.status_code}){suffix}"

    # ----- provider interface -----

    def generate(self, request: LLMRequest) -> LLMResponse:
        system_prompt = request.system_prompt

        if request.output_schema:
            # Ollama's docs advise repeating the schema in the prompt as
            # well as in "format", which keeps small models on track.
            system_prompt += (
                "\n\nThe JSON object must match this JSON schema:\n"
                + json.dumps(request.output_schema)
            )

        user_message = json.dumps(request.payload, ensure_ascii=False)

        data = self._request(
            "POST",
            "/api/chat",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "stream": False,
                "format": request.output_schema or "json",
                "options": {"temperature": 0},
            },
        )

        message = data.get("message")
        text = message.get("content") if isinstance(message, dict) else None

        if not isinstance(text, str):
            raise ProviderError("Ollama returned an unexpected response.")

        return LLMResponse(
            text=text,
            input_tokens=int(
                data.get("prompt_eval_count")
                or estimate_tokens(system_prompt + user_message)
            ),
            output_tokens=int(data.get("eval_count") or estimate_tokens(text)),
        )

    def check(self) -> ProviderStatus:
        """Is Ollama running, and has the chosen model been downloaded?"""
        try:
            data = self._request("GET", "/api/tags", timeout=STATUS_CHECK_TIMEOUT)
        except ProviderError as error:
            return ProviderStatus(
                provider=self.name, model=self.model, reachable=False,
                model_available=False, message=str(error),
            )

        models = data.get("models")
        names = {
            (item.get("name") or item.get("model") or "").removesuffix(":latest")
            for item in (models if isinstance(models, list) else [])
            if isinstance(item, dict)
        }
        available = self.model.removesuffix(":latest") in names

        message = (
            f"Ollama is running and the model '{self.model}' is ready."
            if available else
            f"Ollama is running, but the model '{self.model}' is not "
            f"downloaded. Run:  ollama pull {self.model}"
        )

        return ProviderStatus(
            provider=self.name, model=self.model, reachable=True,
            model_available=available, message=message,
        )


# ------------------------------------------------------------ registry

_REGISTRY: dict[str, Callable[[], LLMProvider]] = {
    "mock": MockProvider,
    "ollama": OllamaProvider,
}


def register_provider(name: str, factory: Callable[[], LLMProvider]) -> None:
    _REGISTRY[name] = factory


def get_provider() -> LLMProvider:
    name = os.getenv("AI_PROVIDER", "mock").strip().lower()

    try:
        factory = _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY))
        raise ProviderNotConfiguredError(
            f"AI_PROVIDER '{name}' is not available. Registered providers: "
            f"{available}."
        ) from None

    return factory()
