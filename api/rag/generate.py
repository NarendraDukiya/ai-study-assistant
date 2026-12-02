"""LLM providers behind one interface, plus a fallback chain.

Every provider takes a system prompt and a user prompt and returns an LLMResult with token
counts and latency, so cost and speed can be compared across providers.
"""

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from api.config import Settings


class LLMError(Exception):
    """A provider failed (not running, timeout, bad key, empty answer...)."""


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)  # failures of providers tried before this one


class LLMProvider(Protocol):
    name: str

    def generate(self, system: str, user: str) -> LLMResult: ...

    def stream(self, system: str, user: str) -> Iterator["str | LLMResult"]:
        """Yield text pieces as they arrive, then one final LLMResult (full text + usage)."""
        ...


class OllamaProvider:
    name = "ollama"

    def __init__(self, url: str, model: str, timeout_s: float, temperature: float) -> None:
        self.url, self.model = url.rstrip("/"), model
        self.timeout_s, self.temperature = timeout_s, temperature

    def generate(self, system: str, user: str) -> LLMResult:
        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "options": {"temperature": self.temperature},
                },
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama: {type(exc).__name__}: {exc}") from exc
        data = resp.json()
        text = (data.get("message") or {}).get("content", "").strip()
        if not text:
            raise LLMError("ollama: empty answer")
        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def stream(self, system: str, user: str) -> Iterator[str | LLMResult]:
        t0 = time.perf_counter()
        parts: list[str] = []
        final: dict = {}
        try:
            with httpx.stream(
                "POST",
                f"{self.url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": True,
                    "options": {"temperature": self.temperature},
                },
                timeout=self.timeout_s,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    piece = (data.get("message") or {}).get("content", "")
                    if piece:
                        parts.append(piece)
                        yield piece
                    if data.get("done"):
                        final = data
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama: {type(exc).__name__}: {exc}") from exc
        text = "".join(parts).strip()
        if not text:
            raise LLMError("ollama: empty answer")
        yield LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=final.get("prompt_eval_count", 0),
            output_tokens=final.get("eval_count", 0),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


class GeminiProvider:
    name = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float,
        temperature: float,
        price_in: float = 0.0,
        price_out: float = 0.0,
    ) -> None:
        self.api_key, self.model = api_key, model
        self.timeout_s, self.temperature = timeout_s, temperature
        self.price_in, self.price_out = price_in, price_out

    RETRY_STATUS = {429, 500, 503}  # rate limit / transient server errors
    RETRY_WAITS_S = (5, 20, 60)

    @staticmethod
    def _retryable(status: int, body: str) -> bool:
        """Per-minute limits and overload clear in seconds; a daily quota doesn't, so fail fast."""
        return status in GeminiProvider.RETRY_STATUS and "PerDay" not in body

    def generate(self, system: str, user: str, json_mode: bool = False) -> LLMResult:
        t0 = time.perf_counter()
        config: dict = {"temperature": self.temperature}
        if json_mode:
            config["responseMimeType"] = "application/json"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": config,
        }
        try:
            for wait in (*self.RETRY_WAITS_S, None):
                resp = httpx.post(
                    self.URL.format(model=self.model),
                    headers={"x-goog-api-key": self.api_key},
                    json=body,
                    timeout=self.timeout_s,
                )
                if wait is None or not self._retryable(resp.status_code, resp.text):
                    break
                time.sleep(wait)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # The body says why (bad key, quota, unknown model); never log the key itself.
            raise LLMError(
                f"gemini: HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"gemini: {type(exc).__name__}: {exc}") from exc
        data = resp.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError):
            text = ""
        if not text:
            reason = (data.get("candidates") or [{}])[0].get("finishReason", "no candidates")
            raise LLMError(f"gemini: empty answer ({reason})")
        usage = data.get("usageMetadata", {})
        tin = usage.get("promptTokenCount", 0)
        tout = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=tin,
            output_tokens=tout,
            latency_ms=(time.perf_counter() - t0) * 1000,
            cost_usd=(tin * self.price_in + tout * self.price_out) / 1_000_000,
        )

    STREAM_URL = (
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
    )

    def stream(self, system: str, user: str) -> Iterator[str | LLMResult]:
        t0 = time.perf_counter()
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": self.temperature},
        }
        parts: list[str] = []
        usage: dict = {}
        try:
            for wait in (*self.RETRY_WAITS_S, None):
                with httpx.stream(
                    "POST",
                    self.STREAM_URL.format(model=self.model),
                    params={"alt": "sse"},
                    headers={"x-goog-api-key": self.api_key},
                    json=body,
                    timeout=self.timeout_s,
                ) as resp:
                    if resp.status_code >= 400:
                        resp.read()  # the error body says why (quota, bad key, ...)
                        if wait is not None and self._retryable(resp.status_code, resp.text):
                            time.sleep(wait)  # rate limited before any text was sent: retry
                            continue
                        raise LLMError(f"gemini: HTTP {resp.status_code}: {resp.text[:300]}")
                    for line in resp.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = json.loads(line[5:])
                        usage = data.get("usageMetadata", usage)
                        for cand in data.get("candidates", [])[:1]:
                            for part in (cand.get("content") or {}).get("parts", []):
                                if part.get("text"):
                                    parts.append(part["text"])
                                    yield part["text"]
                    break
        except httpx.HTTPError as exc:
            raise LLMError(f"gemini: {type(exc).__name__}: {exc}") from exc
        text = "".join(parts).strip()
        if not text:
            raise LLMError("gemini: empty answer")
        tin = usage.get("promptTokenCount", 0)
        tout = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        yield LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=tin,
            output_tokens=tout,
            latency_ms=(time.perf_counter() - t0) * 1000,
            cost_usd=(tin * self.price_in + tout * self.price_out) / 1_000_000,
        )


class FallbackProvider:
    """Try providers in order; return the first success, remembering earlier failures."""

    name = "fallback"

    def __init__(self, providers: list[LLMProvider]) -> None:
        if not providers:
            raise ValueError("no LLM providers configured")
        self.providers = providers

    def generate(self, system: str, user: str) -> LLMResult:
        errors: list[str] = []
        for p in self.providers:
            try:
                result = p.generate(system, user)
            except LLMError as exc:
                errors.append(str(exc))
                continue
            result.errors = errors
            return result
        raise LLMError("all providers failed: " + " | ".join(errors))

    def stream(self, system: str, user: str) -> Iterator[str | LLMResult]:
        """Fall back only if a provider fails before sending any text; a failure mid-answer
        can't be hidden from a client that already shows half of it, so it propagates."""
        errors: list[str] = []
        for p in self.providers:
            started = False
            try:
                for item in p.stream(system, user):
                    if isinstance(item, LLMResult):
                        item.errors = errors
                    else:
                        started = True
                    yield item
                return
            except LLMError as exc:
                if started:
                    raise
                errors.append(str(exc))
        raise LLMError("all providers failed: " + " | ".join(errors))


def build_provider(settings: Settings, only: str | None = None) -> FallbackProvider:
    """Providers from settings.llm_providers (or just `only`), skipping unconfigured ones."""
    names = [only] if only else [n.strip() for n in settings.llm_providers.split(",") if n.strip()]
    providers: list[LLMProvider] = []
    for n in names:
        if n == "ollama":
            providers.append(
                OllamaProvider(
                    settings.ollama_url,
                    settings.ollama_model,
                    settings.llm_timeout_s,
                    settings.llm_temperature,
                )
            )
        elif n == "gemini" and settings.gemini_api_key:
            models = [settings.gemini_model]
            if not only:
                extra = [m.strip() for m in settings.gemini_fallback_models.split(",")]
                models += [m for m in extra if m and m not in models]
            for model in models:
                providers.append(
                    GeminiProvider(
                        settings.gemini_api_key,
                        model,
                        settings.llm_timeout_s,
                        settings.llm_temperature,
                        settings.gemini_price_in,
                        settings.gemini_price_out,
                    )
                )
        elif n != "gemini":
            raise ValueError(f"unknown LLM provider: {n}")
    if not providers:
        raise LLMError(f"no usable LLM provider among {names} (is GEMINI_API_KEY set?)")
    return FallbackProvider(providers)
