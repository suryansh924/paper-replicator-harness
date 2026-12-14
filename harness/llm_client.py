"""Thin OpenAI-compatible LLM client — docs/ARCHITECTURE.md §5.

Every provider below speaks the OpenAI chat-completions wire format, so
switching from Gemini to NIM/Groq/Cerebras/OpenRouter is a ProviderConfig
change, not a new code path. No LangChain/LiteLLM/vendor SDK — just the
plain `openai` client pointed at a different base_url, by design.

429 retry-with-backoff lives here, at the infrastructure layer. The rule:
"Rate-limit retries are infrastructure, not target failures."
A caller that gets RateLimitExhaustedError must not treat it as a
generation attempt — don't increment a target's attempt counter and don't
write it to artifacts/runs/.
"""

from __future__ import annotations

import base64
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

load_dotenv()


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str
    extra_body: dict | None = None


# One entry per provider in ARCHITECTURE.md §5. `model` is the default for
# that provider; callers can override per-call via LLMClient(model=...).
PROVIDERS: dict[str, ProviderConfig] = {
    "gemini": ProviderConfig(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-3.5-flash-lite",
        api_key_env="GEMINI_API_KEY",
    ),
    "nim": ProviderConfig(
        name="nim",
        base_url="https://integrate.api.nvidia.com/v1",
        model="meta/llama-3.1-70b-instruct",
        api_key_env="NIM_API_KEY",
    ),
    "groq": ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
    ),
    "cerebras": ProviderConfig(
        name="cerebras",
        base_url="https://api.cerebras.ai/v1",
        model="llama-3.3-70b",
        api_key_env="CEREBRAS_API_KEY",
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        # Earlier diagnostics (ARCHITECTURE.md §3.10) used GLM-5.2, whose free
        # model is gone; GLM-5.3:free was rate-limited upstream on 2026-12-14.
        # No reasoning effort is forced: xhigh used to spend the whole budget.
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        api_key_env="OPENROUTER_API_KEY",
    ),
    "modal": ProviderConfig(
        name="modal",
        # Per-account endpoint, so it comes from the environment (.env).
        base_url=os.environ.get("MODAL_BASE_URL", ""),
        model="Qwen/Qwen3.8-2.4T-A95B",
        # MODAL_API_KEY is "<token_id>.<token_secret>" from the Modal shared
        # endpoint's two proxy-token halves, combined into one .env value —
        # every other ProviderConfig assumes a single api_key_env.
        api_key_env="MODAL_API_KEY",
        extra_body={"reasoning_effort": "none"},
    ),
}

DEFAULT_PROVIDER = "gemini"

# Seconds for one request. The SDK's default is 600 s with two retries of its
# own, which let one hung request stall a run for half an hour under ours.
REQUEST_TIMEOUT = 300.0


class RateLimitExhaustedError(Exception):
    """All backoff retries against 429s, 5xx or connection errors were used up. This is an
    infrastructure failure, not evidence a target failed — callers must not
    count it against a target's retry budget (§3.5) or log it to
    artifacts/runs/."""


class ProviderAccountError(RateLimitExhaustedError):
    """The provider cannot serve the request at all: bad key, no credit, no
    access or no such model (401, 402, 403, 404). Not retried, and
    infrastructure like its parent, so it never fails a target."""


class LLMClient:
    """One provider/model pair per instance. Construct a new LLMClient to
    switch provider (e.g. failing over to OpenRouter mid-session) rather
    than mutating this one."""

    def __init__(
        self,
        provider: str = DEFAULT_PROVIDER,
        model: str | None = None,
        max_retries: int = 6,
        base_delay: float = 2.0,
        max_delay: float = 60.0,
    ):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; known: {sorted(PROVIDERS)}")
        cfg = PROVIDERS[provider]
        api_key = os.environ.get(cfg.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{cfg.api_key_env} is not set (checked environment and .env). "
                "Copy .env.example to .env and fill it in."
            )
        self.provider = cfg.name
        self.model = model or cfg.model
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.extra_body = cfg.extra_body
        # Retries are this class's job (_call_with_retry), so the SDK does none.
        self._client = OpenAI(
            api_key=api_key, base_url=cfg.base_url, timeout=REQUEST_TIMEOUT, max_retries=0
        )
        # Running totals for this client, so a run can report what it cost.
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
        extra_body: dict | None = None,
    ) -> str:
        """One chat-completion call, retried on 429 with exponential
        backoff + jitter. Returns the response text. json_mode requests
        response_format={"type": "json_object"} — confirmed supported by
        Gemini's OpenAI-compat endpoint, use over raw-text JSON prompting
        wherever the caller needs to parse the result."""
        response = self._call_with_retry(messages, temperature, max_tokens, json_mode, extra_body)
        self.usage["calls"] += 1
        reported = getattr(response, "usage", None)
        for key in ("prompt_tokens", "completion_tokens"):
            self.usage[key] += getattr(reported, key, 0) or 0
        if not response.choices:
            # Some providers answer 200 with an error body and no choices.
            raise RateLimitExhaustedError(f"{self.provider}/{self.model}: the reply held no choices")
        return response.choices[0].message.content or ""

    def complete_with_pdf(
        self,
        pdf_path: Path,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        """Native PDF ingestion (§5: "hand it the paper PDF directly").
        Gemini's OpenAI-compat layer has no documented PDF field, but
        accepts a PDF inlined as base64 in the `image_url` data-URI slot —
        a working, if undocumented, extension other Gemini users have
        confirmed. OpenRouter takes a `file` part and, with its free text
        parser, hands the text to models that cannot read PDFs. Other
        providers are not expected to accept either shape."""
        url = "data:application/pdf;base64," + base64.b64encode(Path(pdf_path).read_bytes()).decode()
        extra_body = None
        if self.provider == "openrouter":
            document = {"type": "file", "file": {"filename": "paper.pdf", "file_data": url}}
            extra_body = {"plugins": [{"id": "file-parser", "pdf": {"engine": "pdf-text"}}]}
        else:
            document = {"type": "image_url", "image_url": {"url": url}}
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}, document]}]
        return self.complete(
            messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode,
            extra_body=extra_body,
        )

    def _call_with_retry(self, messages, temperature, max_tokens, json_mode=False, extra_body=None):
        attempt = 0
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        if self.extra_body or extra_body:
            kwargs["extra_body"] = {**(self.extra_body or {}), **(extra_body or {})}
        while True:
            try:
                return self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
            # InternalServerError is every 5xx (a provider outage, e.g. 503):
            # infrastructure too, so it must never fail a target.
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
                attempt += 1
                if attempt > self.max_retries:
                    raise RateLimitExhaustedError(
                        f"{self.provider}/{self.model}: exceeded {self.max_retries} "
                        f"retries on repeated {type(exc).__name__}"
                    ) from exc
                delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
                delay *= 1 + random.random() * 0.25  # jitter, avoid thundering herd
                time.sleep(delay)
            except APIStatusError as exc:
                if exc.status_code not in (401, 402, 403, 404):
                    raise
                raise ProviderAccountError(
                    f"{self.provider}/{self.model}: HTTP {exc.status_code}, check the key, billing and model name"
                ) from exc
