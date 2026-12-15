"""LLM access with retries and model fallback.

`LLM` is the interface the agent depends on (easy to fake in tests). `GeminiLLM`
implements it with LangChain's Gemini client: every call tries the primary model and then
each fallback model, because free-tier models are frequently overloaded (HTTP 503).
"""

from __future__ import annotations

import logging
import threading
import time
import warnings
from collections.abc import Sequence
from typing import Any, Protocol, TypeVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from rag.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Some Gemini models ignore `temperature`; LangChain warns on every call.
warnings.filterwarnings("ignore", message=".*uses fixed sampling defaults.*")


class LLMUnavailableError(RuntimeError):
    """No configured model could produce a response (outage, quota, bad key)."""


class LLMQuotaExceededError(LLMUnavailableError):
    """Every model failed because its *daily* quota is used up.

    Kept apart from a temporary overload because retrying in a few seconds cannot help:
    the free tier resets once a day (midnight Pacific time).
    """


def is_daily_quota_error(exc: BaseException | None) -> bool:
    """True for a 429 RESOURCE_EXHAUSTED caused by a per-day limit (not per-minute)."""
    if exc is None:
        return False
    text = str(exc)
    rate_limited = "RESOURCE_EXHAUSTED" in text or "429" in text
    return rate_limited and "PerDay" in text


class LLM(Protocol):
    def structured(self, schema: type[T], messages: Sequence[BaseMessage]) -> T: ...

    def with_tools(self, tools: Sequence[Any], messages: Sequence[BaseMessage]) -> AIMessage: ...


class GeminiLLM:
    def __init__(self, settings: Settings) -> None:
        if settings.google_api_key is None:
            raise LLMUnavailableError("GOOGLE_API_KEY is not set (see .env.example)")
        self._settings = settings
        self._models = [settings.llm_model, *settings.llm_fallback_models]
        self._chats = {m: self._chat(m) for m in self._models}
        # Simple circuit breaker: a model that just failed is skipped for a cool-down period,
        # so one overloaded model does not add its timeout to every request.
        self._cooldown_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def _chat(self, model: str) -> BaseChatModel:
        from langchain_google_genai import ChatGoogleGenerativeAI

        s = self._settings
        assert s.google_api_key is not None
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=s.google_api_key,
            temperature=0,
            timeout=s.llm_timeout_s,
            max_retries=s.llm_max_retries,
        )

    def structured(self, schema: type[T], messages: Sequence[BaseMessage]) -> T:
        runnables = [c.with_structured_output(schema) for c in self._chats.values()]
        result = self._invoke(runnables, messages, what=schema.__name__)
        if not isinstance(result, schema):
            raise LLMUnavailableError(f"model returned no valid {schema.__name__}")
        return result

    def with_tools(self, tools: Sequence[Any], messages: Sequence[BaseMessage]) -> AIMessage:
        runnables = [c.bind_tools(list(tools)) for c in self._chats.values()]
        return cast(AIMessage, self._invoke(runnables, messages, what="tool call"))

    def _invoke(
        self, runnables: list[Runnable[Any, Any]], messages: Sequence[BaseMessage], what: str
    ) -> Any:
        last_error: Exception | None = None
        errors: list[Exception] = []
        candidates = list(zip(self._models, runnables, strict=True))
        now = time.monotonic()
        with self._lock:
            healthy = [c for c in candidates if self._cooldown_until.get(c[0], 0.0) <= now]
        # If every model is cooling down, try them all anyway rather than fail outright.
        for model, runnable in healthy or candidates:
            try:
                result = runnable.invoke(list(messages))
                if result is not None:
                    return result
                last_error = ValueError("empty response")
            except Exception as exc:  # provider errors are not a stable hierarchy
                last_error = exc
                errors.append(exc)
            logger.warning("LLM %s failed for %s: %s", model, what, _short(last_error))
            with self._lock:
                self._cooldown_until[model] = time.monotonic() + self._settings.llm_cooldown_s
        if errors and all(is_daily_quota_error(e) for e in errors):
            raise LLMQuotaExceededError(f"daily quota used up ({what}): {_short(last_error)}")
        raise LLMUnavailableError(f"all models failed ({what}): {_short(last_error)}")


def _short(exc: Exception | None) -> str:
    return (str(exc) if exc else "unknown error").splitlines()[0][:200]
