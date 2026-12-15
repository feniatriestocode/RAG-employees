"""Streamlit glue shared by the pages: one API client per server process, status checks."""

from __future__ import annotations

from typing import Any

import streamlit as st

from policy_ui.client import PolicyApiClient
from policy_ui.config import UISettings


@st.cache_resource
def get_settings() -> UISettings:
    return UISettings.from_env()


@st.cache_resource
def get_client() -> PolicyApiClient:
    return PolicyApiClient(get_settings())


@st.cache_data(ttl=15, show_spinner=False)
def api_status() -> dict[str, Any]:
    return get_client().ready()


@st.cache_data(ttl=60, show_spinner=False)
def policy_versions() -> list[dict[str, Any]]:
    return get_client().policies()


def status_line() -> tuple[str, str]:
    """(icon, text) describing whether answers can be produced right now."""
    ready = api_status()
    checks = ready.get("checks", {})
    if checks.get("api") == "unreachable":
        return ":material/cloud_off:", "API unreachable"
    if checks.get("database", "ok") != "ok":
        return ":material/error:", "Database unavailable"
    if checks.get("llm") == "demo":
        return ":material/science:", "Demo mode (offline AI)"
    if ready.get("status") == "ok":
        return ":material/check_circle:", "Connected"
    return ":material/error:", "Not ready: " + ", ".join(f"{k} {v}" for k, v in checks.items())
