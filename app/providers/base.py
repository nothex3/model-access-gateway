from __future__ import annotations

from abc import ABC, abstractmethod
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
