from api.config import Settings
from api.rag.cache import cache_key, normalize_question
from api.ratelimit import SlidingWindowLimiter


def test_normalize_question():
    assert normalize_question("  What is  Torque?? ") == "what is torque"


def test_cache_key_changes_with_settings():
    s = Settings()
    base = cache_key("What is torque?", s, mode="hybrid", k=5)
    assert cache_key("what is torque", s, mode="hybrid", k=5) == base
    assert cache_key("What is torque?", s, mode="vector", k=5) != base
    assert (
        cache_key("What is torque?", Settings(chunk_config="fixed-300-50"), mode="hybrid", k=5)
        != base
    )


def test_sliding_window_limiter():
    lim = SlidingWindowLimiter(limit=2, window_s=60)
    assert lim.allow("ip", now=0)[0] and lim.allow("ip", now=1)[0]
    ok, retry = lim.allow("ip", now=2)
    assert not ok and retry == 58
    assert lim.allow("other-ip", now=2)[0]  # per client
    assert lim.allow("ip", now=61)[0]  # first hit has left the window


def test_gemini_retries_rate_limits_but_not_daily_quota():
    from api.rag.generate import GeminiProvider

    assert GeminiProvider._retryable(429, '{"quotaId": "GenerateRequestsPerMinute"}')
    assert GeminiProvider._retryable(503, "overloaded")
    assert not GeminiProvider._retryable(429, '{"quotaId": "GenerateRequestsPerDayPerProject"}')
    assert not GeminiProvider._retryable(400, "bad request")


def test_gemini_fallback_models_only_when_not_forced():
    from api.config import Settings
    from api.rag.generate import build_provider

    s = Settings(
        llm_providers="gemini",
        gemini_api_key="k",
        gemini_model="a",
        gemini_fallback_models="b, a, c",
    )
    assert [p.model for p in build_provider(s).providers] == ["a", "b", "c"]
    assert [p.model for p in build_provider(s, only="gemini").providers] == ["a"]
