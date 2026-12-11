from __future__ import annotations

from collections.abc import Iterator

from app.providers.base import (
    Provider,
    ProviderError,
    ProviderResult,
    ProviderStreamChunk,
)
from app.schemas import ChatMessage


def _estimate_tokens(text: str) -> int:
    # Rough public heuristic: ~4 chars per token.
    return max(1, len(text) // 4)


def _stub_content(
    *,
    model: str,
    messages: list[ChatMessage],
    max_tokens: int | None,
) -> str:
    last_user = next(
        (m.content for m in reversed(messages) if m.role == "user"),
        "",
    )
    content = f"[stub:{model}] {last_user}"
    if max_tokens is not None and max_tokens > 0:
        # Approximate char budget from token budget.
        content = content[: max_tokens * 4]
    return content


def _chunk_text(text: str, *, parts: int = 3) -> list[str]:
    """Split assistant text into several non-empty delta pieces."""
    if not text:
        return [""]
    parts = max(2, parts)
    if len(text) <= parts:
        return list(text)
    size = max(1, (len(text) + parts - 1) // parts)
    chunks = [text[i : i + size] for i in range(0, len(text), size)]
    return [c for c in chunks if c] or [text]


class StubProvider(Provider):
    """Deterministic local provider for demos and tests (no external LLM)."""

    name = "stub"

    def chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = 1.0,  # noqa: ARG002
        max_tokens: int | None = None,
    ) -> ProviderResult:
        content = _stub_content(model=model, messages=messages, max_tokens=max_tokens)
        prompt_text = "\n".join(m.content for m in messages)
        return ProviderResult(
            content=content,
            model=model,
            provider=self.name,
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(content),
        )

    def chat_stream(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = 1.0,  # noqa: ARG002
        max_tokens: int | None = None,
    ) -> Iterator[ProviderStreamChunk]:
        content = _stub_content(model=model, messages=messages, max_tokens=max_tokens)
        prompt_text = "\n".join(m.content for m in messages)
        pieces = _chunk_text(content, parts=3)
        for index, piece in enumerate(pieces):
            yield ProviderStreamChunk(
                model=model,
                provider=self.name,
                delta_role="assistant" if index == 0 else None,
                delta_content=piece,
            )
        yield ProviderStreamChunk(
            model=model,
            provider=self.name,
            finish_reason="stop",
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(content),
        )


class FailingProvider(Provider):
    """Always fails — used to exercise the fallback hook in tests."""

    name = "failing"

    def chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],  # noqa: ARG002
        temperature: float | None = 1.0,  # noqa: ARG002
        max_tokens: int | None = None,  # noqa: ARG002
    ) -> ProviderResult:
        raise ProviderError(f"Provider '{self.name}' failed for model '{model}'")


_REGISTRY: dict[str, Provider] = {
    "stub": StubProvider(),
    "failing": FailingProvider(),
}


def _ensure_openai_compatible_providers() -> None:
    """Register Groq / OpenRouter lazily so imports stay light for unit tests."""
    if "groq" in _REGISTRY and "openrouter" in _REGISTRY:
        return
    from app.providers.openai_compatible import (  # noqa: PLC0415
        build_default_openai_compatible_providers,
    )

    for provider in build_default_openai_compatible_providers().values():
        _REGISTRY.setdefault(provider.name, provider)


def get_provider(name: str) -> Provider:
    _ensure_openai_compatible_providers()
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise ProviderError(f"Unknown provider: {name}") from exc


def register_provider(provider: Provider) -> None:
    """Extension hook for custom / fallback providers."""
    _REGISTRY[provider.name] = provider
