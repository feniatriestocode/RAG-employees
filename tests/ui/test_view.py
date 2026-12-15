"""What the UI shows for each kind of answer and error."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from policy_ui.client import ApiError, ErrorKind
from policy_ui.view import (
    answer_markdown,
    error_view,
    reset_time,
    status_banner,
    verification_note,
    version_badges,
)


def response(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "answered",
        "answer": (
            "**Decline the refund.** [1]\n\n_Based on: Guidelines - 2020._\n\n**Sources**\n[1]"
        ),
        "decision": {"text": "Decline the refund.", "citation_refs": [1]},
        "actions": [{"text": "Offer a manager.", "citation_refs": [1, 2]}],
        "citations": [],
        "policy_versions": [
            {"version_id": "v20", "title": "Guidelines - 2020", "note": "", "exact": True}
        ],
        "verification": {"status": "passed", "issues": []},
    }
    return base | overrides


def test_answer_has_bold_decision_and_cited_actions() -> None:
    assert answer_markdown(response()) == (
        "**Decline the refund. [1]**\n\n- Offer a manager. [1] [2]"
    )


def test_unstructured_reply_drops_the_footer_shown_elsewhere() -> None:
    reply = response(status="clarification_needed", decision=None)
    assert answer_markdown(reply) == "**Decline the refund.** [1]"


def test_version_badge_and_fallback_note() -> None:
    fallback = {
        "version_id": "v22",
        "title": "Guidelines - 2022",
        "note": "No 2023 edition: the 2022 version was in effect.",
        "exact": False,
    }
    badges = version_badges(response(policy_versions=[fallback]))
    assert [(b.label, b.note) for b in badges] == [("2022 policy", fallback["note"])]


def test_versions_without_a_title_get_no_badge() -> None:
    missing = {"version_id": None, "title": None, "note": "before 2020", "exact": False}
    assert version_badges(response(policy_versions=[missing])) == []


def test_banners_only_for_unusual_outcomes() -> None:
    assert status_banner(response()) is None
    banner = status_banner(response(status="unverified"))
    assert banner is not None and banner.tone == "warning"
    assert status_banner(response(status="not_covered")) is not None


def test_verification_note() -> None:
    assert verification_note(response()) == "Checked against the cited policy text"
    assert verification_note(response(status="not_covered")) is None


def test_quota_error_says_when_to_come_back_and_offers_no_retry() -> None:
    now = datetime(2026, 12, 15, 23, 0, tzinfo=UTC)
    quota = ApiError(ErrorKind.QUOTA, "used up", 429, retry_after_s=9 * 3600 - 1)
    shown = error_view(quota, timezone="Europe/Athens", now=now)
    assert not shown.can_retry
    assert "10:00" in shown.body  # 08:00 UTC is 10:00 in Athens


def test_overload_and_network_errors_can_be_retried() -> None:
    for kind in (ErrorKind.OVERLOADED, ErrorKind.UNREACHABLE, ErrorKind.TIMEOUT):
        assert error_view(ApiError(kind, "x"), timezone=None).can_retry


def test_server_error_shows_the_reference_not_the_details() -> None:
    shown = error_view(ApiError(ErrorKind.SERVER, "trace", request_id="req-9"), timezone=None)
    assert "req-9" in shown.body and "trace" not in shown.body


def test_reset_time_without_a_known_timezone_is_utc() -> None:
    now = datetime(2026, 12, 15, 23, 0, tzinfo=UTC)
    assert reset_time(9 * 3600, timezone="Not/AZone", now=now) == "08:00 UTC"
    assert reset_time(None, timezone=None) is None
