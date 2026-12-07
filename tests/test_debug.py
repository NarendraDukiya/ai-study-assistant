"""Developer switches: --no-catch stops the LLM fallback chain from hiding errors."""

import pytest

from api.rag import generate
from api.rag.generate import FallbackProvider, LLMError, LLMResult


class Broken:
    name, model = "ollama", "test"

    def generate(self, system, user):
        raise LLMError("ollama: down")

    def stream(self, system, user):
        raise LLMError("ollama: down")
        yield  # pragma: no cover


class Works:
    name, model = "gemini", "test"

    def generate(self, system, user):
        return LLMResult(text="ok", provider=self.name, model=self.model)

    def stream(self, system, user):
        yield "ok"
        yield LLMResult(text="ok", provider=self.name, model=self.model)


def test_fallback_by_default(monkeypatch):
    monkeypatch.setattr(generate, "no_catch", lambda: False)
    chain = FallbackProvider([Broken(), Works()])
    r = chain.generate("s", "u")
    assert r.provider == "gemini" and r.errors == ["ollama: down"]
    assert list(chain.stream("s", "u"))[0] == "ok"


def test_no_catch_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(generate, "no_catch", lambda: True)
    chain = FallbackProvider([Broken(), Works()])
    with pytest.raises(LLMError, match="ollama: down"):
        chain.generate("s", "u")
    with pytest.raises(LLMError, match="ollama: down"):
        list(chain.stream("s", "u"))
