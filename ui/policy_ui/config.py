"""UI settings, from environment variables (prefix UI_)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class UISettings:
    api_url: str = "http://localhost:8000"
    api_key: str | None = None
    company_name: str = "ApexNova Commerce Group"
    owner_name: str = "Fenia"
    chat_timeout_s: float = 120.0  # an answer can take ~50 s when models are overloaded
    upload_timeout_s: float = 300.0

    @property
    def greeting(self) -> str:
        return (
            f"Hello! I'm {self.owner_name}'s assistant for employee questions. "
            f"Feel free to ask anything about {self.company_name}'s policy!"
        )

    @classmethod
    def from_env(cls) -> UISettings:
        env = os.environ
        return cls(
            api_url=env.get("UI_API_URL", cls.api_url).rstrip("/"),
            # Same variable as the API's, so one .env works for both locally.
            api_key=env.get("UI_API_KEY") or env.get("API_KEY") or None,
            company_name=env.get("UI_COMPANY_NAME", cls.company_name),
            owner_name=env.get("UI_OWNER_NAME", cls.owner_name),
        )
