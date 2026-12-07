"""LLM providers behind one interface, plus a fallback chain.

Every provider takes a system prompt and a user prompt and returns an LLMResult with token
counts and latency, so cost and speed can be compared across providers.

Agent mode adds generate_with_tools(): the model may answer, or ask for tools to be run. Tools and
conversation messages are described once, provider-neutrally (ToolSpec, ToolCall, the message
dicts below), and each provider converts them to its own wire format.

Neutral messages (after the system prompt):
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": list[ToolCall]}
    {"role": "tool", "name": str, "id": str, "content": str}   # result of one ToolCall
"""

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from api.config import Settings
from api.debug import no_catch

log = logging.getLogger(__name__)


def _pid(p) -> str:
    return f"{p.name}:{getattr(p, 'model', '')}"


def _failed(p, exc: Exception, rest: int) -> None:
    """A provider failed: raise it in no-catch mode, else log and let the chain move on."""
    if no_catch():
        log.error("%s failed and --no-catch is on: not falling back", _pid(p))
        raise exc
    log.warning(
        "%s failed: %s  -> %s", _pid(p), exc, "trying next provider" if rest else "none left"
    )


def _ok(p, r) -> None:
    log.debug(
        "%s ok  in=%s out=%s tokens  %.0f ms  cost=$%.6f",
        _pid(p),
        r.input_tokens,
        r.output_tokens,
        r.latency_ms,
        r.cost_usd,
    )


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


@dataclass
class ToolSpec:
    """A tool the model may call. `parameters` is a JSON schema kept to the subset both Ollama
    and Gemini accept (type, properties, required, description, minimum, maximum)."""

    name: str
    description: str
    parameters: dict | None = None  # None = no arguments


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str = ""
    # Gemini 3 signs each function call it makes and wants the signature sent back with it.
    signature: str | None = None


@dataclass
class ToolReply:
    """One model turn in a tool loop: final text, or tool calls to run (or both)."""

    text: str
    tool_calls: list[ToolCall]
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)


class LLMProvider(Protocol):
    name: str

    def generate(self, system: str, user: str) -> LLMResult: ...

    def generate_with_tools(
        self, system: str, messages: list[dict], tools: list[ToolSpec]
    ) -> ToolReply: ...

    def stream(self, system: str, user: str) -> Iterator["str | LLMResult"]:
        """Yield text pieces as they arrive, then one final LLMResult (full text + usage)."""
        ...


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        url: str,
        model: str,
        timeout_s: float,
        temperature: float,
        keep_alive: str = "30m",
        num_ctx: int = 4096,
        num_predict: int = 400,
    ) -> None:
        self.url, self.model = url.rstrip("/"), model
        self.timeout_s, self.temperature = timeout_s, temperature
        self.keep_alive, self.num_ctx, self.num_predict = keep_alive, num_ctx, num_predict

    def _body(self, system: str, user: str, stream: bool, num_predict: int | None = None) -> dict:
        # The system prompt goes first and never changes, so Ollama reuses its cached KV for it
        # and only has to read the sources + question of each request.
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": stream,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict if num_predict is None else num_predict,
            },
        }

    def warmup(self, system: str) -> None:
        """Load the model and fill the KV cache with the system prompt (1-token answer)."""
        try:
            httpx.post(
                f"{self.url}/api/chat",
                json=self._body(system, "Ready?", stream=False, num_predict=1),
                timeout=self.timeout_s,
            ).raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama warmup: {type(exc).__name__}: {exc}") from exc

    def generate(self, system: str, user: str) -> LLMResult:
        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.url}/api/chat",
                json=self._body(system, user, stream=False),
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

    @staticmethod
    def _messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant":
                msg: dict = {"role": "assistant", "content": m.get("content", "")}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {"function": {"name": c.name, "arguments": c.args}} for c in m["tool_calls"]
                    ]
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return out

    def generate_with_tools(
        self, system: str, messages: list[dict], tools: list[ToolSpec]
    ) -> ToolReply:
        body = self._body(system, "", stream=False)
        body["messages"] = [{"role": "system", "content": system}, *self._messages(messages)]
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters or {"type": "object", "properties": {}},
                },
            }
            for t in tools
        ]
        t0 = time.perf_counter()
        try:
            resp = httpx.post(f"{self.url}/api/chat", json=body, timeout=self.timeout_s)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama: {type(exc).__name__}: {exc}") from exc
        data = resp.json()
        msg = data.get("message") or {}
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):  # some models return the arguments as a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}  # the agent reports it back as an invalid call
            calls.append(ToolCall(fn.get("name", ""), args, c.get("id") or f"call_{i}"))
        text = (msg.get("content") or "").strip()
        if not text and not calls:
            raise LLMError("ollama: empty answer")
        return ToolReply(
            text=text,
            tool_calls=calls,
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
                json=self._body(system, user, stream=True),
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
        data = self._post(body)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError):
            text = ""
        if not text:
            reason = (data.get("candidates") or [{}])[0].get("finishReason", "no candidates")
            raise LLMError(f"gemini: empty answer ({reason})")
        tin, tout, cost = self._usage(data)
        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=tin,
            output_tokens=tout,
            latency_ms=(time.perf_counter() - t0) * 1000,
            cost_usd=cost,
        )

    def _post(self, body: dict) -> dict:
        """generateContent with retries on per-minute limits and overload."""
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
        return resp.json()

    def _usage(self, data: dict) -> tuple[int, int, float]:
        usage = data.get("usageMetadata", {})
        tin = usage.get("promptTokenCount", 0)
        tout = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
        return tin, tout, (tin * self.price_in + tout * self.price_out) / 1_000_000

    # Gemini 3 rejects a replayed function call without its signature. Calls made by another
    # provider (after a fallback) have none; Google documents this value for that case.
    DUMMY_SIGNATURE = "skip_thought_signature_validator"

    @classmethod
    def _contents(cls, messages: list[dict]) -> list[dict]:
        contents: list[dict] = []
        for m in messages:
            if m["role"] == "assistant":
                parts: list[dict] = [{"text": m["content"]}] if m.get("content") else []
                for c in m.get("tool_calls") or []:
                    call: dict = {"name": c.name, "args": c.args}
                    if c.id and not c.id.startswith("call_"):
                        call["id"] = c.id
                    sig = c.signature or cls.DUMMY_SIGNATURE
                    parts.append({"functionCall": call, "thoughtSignature": sig})
                contents.append({"role": "model", "parts": parts})
            elif m["role"] == "tool":
                resp: dict = {"name": m["name"], "response": {"result": m["content"]}}
                if m.get("id") and not m["id"].startswith("call_"):
                    resp["id"] = m["id"]
                part = {"functionResponse": resp}
                # All results of one model turn go back together in a single user turn.
                prev = contents[-1] if contents else None
                if prev and prev["role"] == "user" and "functionResponse" in prev["parts"][0]:
                    prev["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
            else:
                contents.append({"role": "user", "parts": [{"text": m["content"]}]})
        return contents

    def generate_with_tools(
        self, system: str, messages: list[dict], tools: list[ToolSpec]
    ) -> ToolReply:
        t0 = time.perf_counter()
        decls = []
        for t in tools:
            d: dict = {"name": t.name, "description": t.description}
            if t.parameters and t.parameters.get("properties"):
                d["parameters"] = t.parameters
            decls.append(d)
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": self._contents(messages),
            "tools": [{"functionDeclarations": decls}],
            "generationConfig": {"temperature": self.temperature},
        }
        data = self._post(body)
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError):
            parts = []
        texts, calls = [], []
        for i, part in enumerate(parts):
            if "functionCall" in part:
                fc = part["functionCall"]
                calls.append(
                    ToolCall(
                        fc.get("name", ""),
                        fc.get("args") or {},
                        fc.get("id") or f"call_{i}",
                        part.get("thoughtSignature"),
                    )
                )
            elif part.get("text") and not part.get("thought"):
                texts.append(part["text"])
        text = "".join(texts).strip()
        if not text and not calls:
            reason = (data.get("candidates") or [{}])[0].get("finishReason", "no candidates")
            raise LLMError(f"gemini: empty answer ({reason})")
        tin, tout, cost = self._usage(data)
        return ToolReply(
            text=text,
            tool_calls=calls,
            provider=self.name,
            model=self.model,
            input_tokens=tin,
            output_tokens=tout,
            latency_ms=(time.perf_counter() - t0) * 1000,
            cost_usd=cost,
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
        tin, tout, cost = self._usage({"usageMetadata": usage})
        yield LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=tin,
            output_tokens=tout,
            latency_ms=(time.perf_counter() - t0) * 1000,
            cost_usd=cost,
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
        for i, p in enumerate(self.providers):
            log.debug("LLM try %d/%d: %s (generate)", i + 1, len(self.providers), _pid(p))
            try:
                result = p.generate(system, user)
            except LLMError as exc:
                _failed(p, exc, len(self.providers) - i - 1)
                errors.append(str(exc))
                continue
            _ok(p, result)
            result.errors = errors
            return result
        raise LLMError("all providers failed: " + " | ".join(errors))

    def generate_with_tools(
        self, system: str, messages: list[dict], tools: list[ToolSpec]
    ) -> ToolReply:
        errors: list[str] = []
        for i, p in enumerate(self.providers):
            log.debug(
                "LLM try %d/%d: %s (tools, %d messages)",
                i + 1,
                len(self.providers),
                _pid(p),
                len(messages),
            )
            try:
                reply = p.generate_with_tools(system, messages, tools)
            except LLMError as exc:
                _failed(p, exc, len(self.providers) - i - 1)
                errors.append(str(exc))
                continue
            log.debug(
                "%s replied: %s",
                _pid(p),
                [f"{c.name}({c.args})" for c in reply.tool_calls] or f"text: {reply.text[:200]!r}",
            )
            reply.errors = errors
            return reply
        raise LLMError("all providers failed: " + " | ".join(errors))

    def stream(self, system: str, user: str) -> Iterator[str | LLMResult]:
        """Fall back only if a provider fails before sending any text; a failure mid-answer
        can't be hidden from a client that already shows half of it, so it propagates."""
        errors: list[str] = []
        for i, p in enumerate(self.providers):
            log.debug("LLM try %d/%d: %s (stream)", i + 1, len(self.providers), _pid(p))
            started = False
            t0 = time.perf_counter()
            try:
                for item in p.stream(system, user):
                    if isinstance(item, LLMResult):
                        item.errors = errors
                        _ok(p, item)
                    elif not started:
                        started = True
                        log.debug(
                            "%s first token after %.0f ms",
                            _pid(p),
                            (time.perf_counter() - t0) * 1000,
                        )
                    yield item
                return
            except LLMError as exc:
                if started:
                    log.error("%s failed mid-answer (can't fall back): %s", _pid(p), exc)
                    raise
                _failed(p, exc, len(self.providers) - i - 1)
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
                    settings.ollama_keep_alive,
                    settings.ollama_num_ctx,
                    settings.ollama_num_predict,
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
