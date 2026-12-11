from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from app.schemas import ChatMessage


class ProviderError(Exception):
    """Raised when a provider fails and the router should try the next one."""


@dataclass
class ProviderResult:
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ProviderStreamChunk:
    """One OpenAI-style chat.completion.chunk delta from a provider."""

    model: str
    provider: str
    delta_role: str | None = None
    delta_content: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Provider(ABC):
    name: str

    @abstractmethod
    def chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = 1.0,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        raise NotImplementedError

    def chat_stream(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = 1.0,
        max_tokens: int | None = None,
    ) -> Iterator[ProviderStreamChunk]:
        """Default: non-stream chat wrapped as two chunk events (content + stop)."""
        result = self.chat(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        yield ProviderStreamChunk(
            model=result.model,
            provider=result.provider,
            delta_role="assistant",
            delta_content=result.content,
        )
        yield ProviderStreamChunk(
            model=result.model,
            provider=result.provider,
            finish_reason="stop",
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
