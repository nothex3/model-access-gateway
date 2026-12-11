from __future__ import annotations

from dataclasses import dataclass

from app.config import load_models_config
from app.providers import ProviderError, ProviderResult, get_provider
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


def route_chat(
    *,
    model: str | None,
    messages: list[ChatMessage],
    temperature: float | None = 1.0,
    max_tokens: int | None = None,
) -> RouteResult:
    """Try providers in config order; first success wins (fallback hook)."""
    cfg = load_models_config()
    logical = resolve_model_name(model)
    models = cfg.get("models") or {}
    entry = models.get(logical)
    if not entry:
        # Unknown logical model: try stub with the given name.
        chain = [{"name": "stub", "model": logical}]
    else:
        chain = entry.get("providers") or []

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
