"""Developer switches: step-by-step request tracing and "no catch" mode.

    uv run python -m api.serve --debug        # both of the below
    uv run python -m api.serve --trace        # log every step of every request
    uv run python -m api.serve --no-catch     # errors raise with a full traceback

or set them in .env: DEBUG_TRACE=1, DEBUG_RAISE=1.

--trace logs, per request (each line tagged with a request id): the HTTP route and handler that
matched, the request body, cache hit/miss, retrieval (every chunk with its scores and pages), the
guardrail decision, the full prompt, each LLM provider tried (and why it failed), citations, agent
tool calls, the status code and total time.

--no-catch turns off the places that catch an error and carry on: answer cache and request-log
writes, schema setup, agent tool errors, the Ollama warm-up, and the LLM fallback chain (the first
provider's error raises instead of quietly trying Gemini). The error reaches the terminal with
its traceback and the client gets a 500.
"""

import contextvars
import logging
import sys

from api.config import get_settings

request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


def tracing() -> bool:
    return get_settings().debug_trace


def no_catch() -> bool:
    """True when caught errors should be raised again (use `if no_catch(): raise` in except)."""
    return get_settings().debug_raise


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.rid = request_id.get()
        return True


_NOISY = (
    "httpcore",
    "httpx",
    "urllib3",
    "sentence_transformers",
    "filelock",
    "watchfiles",
    "multipart",
    "psycopg",
    "huggingface_hub",
    "transformers",
)


def setup_logging() -> None:
    """Log format for the `api.*` loggers; DEBUG level (the trace) when DEBUG_TRACE is on."""
    s = get_settings()
    logger = logging.getLogger("api")
    if getattr(logger, "_configured", False):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s.%(msecs)03d %(levelname)-5s [%(rid)s] %(name)s: %(message)s", "%H:%M:%S"
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if s.debug_trace else logging.INFO)
    logger.propagate = False
    logger._configured = True  # type: ignore[attr-defined]
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
    if s.debug_trace or s.debug_raise:
        logger.info("developer mode: trace=%s no_catch=%s", s.debug_trace, s.debug_raise)
