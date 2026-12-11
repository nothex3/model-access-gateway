from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/gateway.db"
    models_config_path: str = "config/models.yaml"
    admin_token: str = "dev-admin-token"
    default_rpm: int = 60
    default_rpd: int = 10_000
    default_quota_mode: str = "hard"  # hard | warn


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_models_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path or get_settings().models_config_path)
    if not cfg_path.exists():
        return {
            "defaults": {"model": "stub-chat"},
            "models": {
                "stub-chat": {"providers": [{"name": "stub", "model": "stub-chat"}]}
            },
        }
    with cfg_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data
