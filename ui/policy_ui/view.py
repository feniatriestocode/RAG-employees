"""What to show for an API response or error. Pure functions, no Streamlit, easy to test."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from policy_ui.client import ApiError, ErrorKind

Tone = Literal["info", "warning", "error"]

_YEAR = re.compile(r"\b(19|20)\d\d\b")


@dataclass(frozen=True)
class Banner:
    tone: Tone
    title: str
    body: str = ""


@dataclass(frozen=True)
class Badge:
    label: str
    note: str | None = None  # shown when the version is not an exact match


@dataclass(frozen=True)
class ErrorView:
    tone: Tone
    title: str
    body: str
    can_retry: bool


# Statuses other than "answered" get a banner, so the employee knows how to read the reply.
_STATUS_BANNERS: dict[str, Banner] = {
    "not_covered": Banner(
        "info",
        "The policy doesn't cover this",
        "Nothing in the policy answers it, so I won't guess. Please check with your manager.",
    ),
    "unverified": Banner(
        "warning",
        "I couldn't verify this answer",
        "A draft didn't pass the check against the policy text, so it isn't shown. "
        "Try asking again or rephrasing.",
    ),
    "no_matching_version": Banner(
        "info", "No policy version for that period", "Here are the versions I do have."
    ),
    "clarification_needed": Banner("info", "I need a bit more detail"),
    "out_of_scope": Banner("info", "That's outside what I can help with"),
}

_VERIFICATION_NOTES = {
    "passed": "Checked against the cited policy text",
    "partial": "Checked against the policy text. Points it couldn't back up were removed",
    "citations_only": "Citations checked. The extra fact check was unavailable",
}


def status_banner(response: dict[str, Any]) -> Banner | None:
    return _STATUS_BANNERS.get(str(response.get("status")))


def version_badges(response: dict[str, Any]) -> list[Badge]:
    badges: list[Badge] = []
    for v in response.get("policy_versions", []):
        title = v.get("title")
        if not title:
            continue
        year = _YEAR.search(title)
        label = f"{year.group(0)} policy" if year else title
        note = None if v.get("exact", True) else (v.get("note") or None)
        if all(b.label != label for b in badges):
            badges.append(Badge(label, note))
    return badges


def verification_note(response: dict[str, Any]) -> str | None:
    if response.get("status") != "answered":
        return None
    return _VERIFICATION_NOTES.get(str(response.get("verification", {}).get("status")))


def with_refs(item: dict[str, Any]) -> str:
    refs = "".join(f" [{r}]" for r in item.get("citation_refs", []))
    return f"{item.get('text', '').strip()}{refs}"


def answer_markdown(response: dict[str, Any]) -> str:
    """The answer body: decision in bold, actions as bullets, with citation numbers.

    Falls back to the API's own Markdown for replies without structure (clarifications...).
    Sources and versions are rendered separately, so they are not repeated here.
    """
    decision = response.get("decision")
    if not decision or response.get("status") != "answered":
        return _strip_footer(str(response.get("answer", "")))
    lines = [f"**{with_refs(decision)}**"]
    actions = response.get("actions", [])
    if actions:
        lines.append("")
        lines += [f"- {with_refs(a)}" for a in actions]
    return "\n".join(lines)


def _strip_footer(markdown: str) -> str:
    """Drop the 'Based on' and 'Sources' parts of the API's Markdown (shown as badges)."""
    for marker in ("\n_Based on", "\n**Sources**"):
        if marker in markdown:
            markdown = markdown.split(marker, 1)[0]
    return markdown.strip()


def error_view(error: ApiError, *, timezone: str | None, now: datetime | None = None) -> ErrorView:
    kind = error.kind
    if kind is ErrorKind.QUOTA:
        when = reset_time(error.retry_after_s, timezone=timezone, now=now)
        return ErrorView(
            "warning",
            "I've used up today's free AI quota",
            f"It resets at {when}. Please ask again after that."
            if when
            else "It resets once a day. Please try again later.",
            can_retry=False,
        )
    if kind is ErrorKind.OVERLOADED:
        return ErrorView(
            "warning",
            "The AI model is busy right now",
            "This happens on the free tier. Give it a few seconds and try again.",
            can_retry=True,
        )
    if kind is ErrorKind.TIMEOUT:
        return ErrorView("warning", "That took too long", "The answer didn't arrive in time.", True)
    if kind is ErrorKind.UNREACHABLE:
        return ErrorView("error", "I can't reach the assistant's server", error.message, True)
    if kind is ErrorKind.UNAUTHORIZED:
        return ErrorView(
            "error", "Access denied", "The UI's API key is missing or wrong (UI_API_KEY).", False
        )
    if kind is ErrorKind.INVALID:
        return ErrorView("warning", "I couldn't use that", error.message, False)
    if kind is ErrorKind.TOO_LARGE:
        return ErrorView("warning", "That file is too large", error.message, False)
    reference = f" (reference {error.request_id})" if error.request_id else ""
    return ErrorView(
        "error", "Something went wrong on my side", f"Please try again{reference}.", True
    )


def reset_time(
    retry_after_s: int | None, *, timezone: str | None, now: datetime | None = None
) -> str | None:
    """'10:00' in the viewer's time zone (or UTC), from a Retry-After in seconds."""
    if retry_after_s is None:
        return None
    try:
        tz = ZoneInfo(timezone) if timezone else UTC
    except (ZoneInfoNotFoundError, ValueError):
        tz = UTC
    at = (now or datetime.now(UTC)) + timedelta(seconds=retry_after_s + 30)
    at = at.replace(second=0, microsecond=0)  # round to the minute: 09:59:59 is 10:00
    label = at.astimezone(tz).strftime("%H:%M")
    return label if tz is not UTC else f"{label} UTC"
