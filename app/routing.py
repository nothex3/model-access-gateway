from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from app.config import load_models_config
from app.providers import (
    ProviderError,
    ProviderResult,
    ProviderStreamChunk,
    get_provider,
)
from app.schemas import ChatMessage


@dataclass
class RouteAttempt:
    provider: str
    model: str
    ok: bool
    error: str | None = None


@dataclass
class RouteResult:
    result: ProviderResult
    attempts: list[RouteAttempt]


def resolve_model_name(requested: str | None) -> str:
    cfg = load_models_config()
    if requested:
        return requested
    return cfg.get("defaults", {}).get("model", "stub-chat")


def _provider_chain(logical: str) -> list[dict]:
    cfg = load_models_config()
    models = cfg.get("models") or {}
    entry = models.get(logical)
    if not entry:
        # Unknown logical model: try stub with the given name.
        return [{"name": "stub", "model": logical}]
    return list(entry.get("providers") or [])


def route_chat(
    *,
    model: str | None,
    messages: list[ChatMessage],
    temperature: float | None = 1.0,
    max_tokens: int | None = None,
) -> RouteResult:
    """Try providers in config order; first success wins (fallback hook)."""
    logical = resolve_model_name(model)
    chain = _provider_chain(logical)

    if not chain:
        raise ProviderError(f"No providers configured for model '{logical}'")

    attempts: list[RouteAttempt] = []
    last_error: Exception | None = None
    for step in chain:
        provider_name = step["name"]
        provider_model = step.get("model") or logical
        try:
            provider = get_provider(provider_name)
            result = provider.chat(
                model=provider_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            # Surface the logical model name in the OpenAI-style response.
            result.model = logical
            attempts.append(
                RouteAttempt(provider=provider_name, model=provider_model, ok=True)
            )
            return RouteResult(result=result, attempts=attempts)
        except ProviderError as exc:
            last_error = exc
            attempts.append(
                RouteAttempt(
                    provider=provider_name,
                    model=provider_model,
                    ok=False,
                    error=str(exc),
                )
            )

    raise ProviderError(
        f"All providers failed for model '{logical}': {last_error}"
    )


def route_chat_stream(
    *,
    model: str | None,
    messages: list[ChatMessage],
    temperature: float | None = 1.0,
    max_tokens: int | None = None,
) -> Iterator[ProviderStreamChunk]:
    """Stream from the first provider that starts successfully; fallback only pre-stream."""
    logical = resolve_model_name(model)
    chain = _provider_chain(logical)

    if not chain:
        raise ProviderError(f"No providers configured for model '{logical}'")

    last_error: Exception | None = None
    for step in chain:
        provider_name = step["name"]
        provider_model = step.get("model") or logical
        yielded = False
        try:
            provider = get_provider(provider_name)
            for chunk in provider.chat_stream(
                model=provider_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                yielded = True
                chunk.model = logical
                yield chunk
            return
        except ProviderError as exc:
            last_error = exc
            if yielded:
                # Bytes already sent to the client — cannot safely fall back.
                raise
            continue

    raise ProviderError(
        f"All providers failed for model '{logical}': {last_error}"
    )
