"""The Streamlit pages, run headless with AppTest against a fake API client."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from policy_ui import shared
from policy_ui.client import ApiError, ErrorKind

UI = Path(__file__).parents[2] / "ui"

ANSWER: dict[str, Any] = {
    "session_id": "s",
    "status": "answered",
    "answer": "**Decline.** [1]",
    "decision": {"text": "Decline the refund.", "citation_refs": [1]},
    "actions": [],
    "citations": [
        {
            "ref": 1,
            "chunk_id": "c1",
            "document": "Guidelines - 2020",
            "version_label": "2020",
            "section": "§1 Refund Policy",
            "pages": "p. 1",
            "quote": "Refunds are permitted within 7 days.",
        }
    ],
    "policy_versions": [
        {"version_id": "v", "title": "Guidelines - 2020", "note": "", "exact": True}
    ],
    "verification": {"status": "passed", "issues": []},
}


class FakeClient:
    def __init__(self) -> None:
        self.replies: list[dict[str, Any] | ApiError] = []
        self.asked: list[tuple[str, str | None]] = []
        self.uploads: list[str] = []

    def chat(self, message: str, session_id: str | None) -> dict[str, Any]:
        self.asked.append((message, session_id))
        reply = self.replies.pop(0)
        if isinstance(reply, ApiError):
            raise reply
        return reply

    def history(self, session_id: str) -> list[dict[str, str]]:
        return [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]

    def policies(self) -> list[dict[str, Any]]:
        return [
            {
                "version_id": "v",
                "family_id": "f",
                "title": "Guidelines - 2024",
                "version_label": "2024",
                "year": 2024,
                "effective_from": "2024-01-01",
                "effective_to": None,
                "page_count": 5,
            }
        ]

    def ready(self) -> dict[str, Any]:
        return {"status": "ok", "checks": {"database": "ok", "llm": "demo"}}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeClient]:
    client = FakeClient()
    monkeypatch.setattr(shared, "get_client", lambda: client)
    shared.policy_versions.clear()
    yield client


def chat_page() -> AppTest:
    return AppTest.from_file(str(UI / "views" / "chat.py"), default_timeout=10)


def texts(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_greeting_and_examples(fake: FakeClient) -> None:
    at = chat_page().run()
    assert "Hello! I'm Fenia's assistant for employee questions." in texts(at)
    assert len([b for b in at.button if b.key and b.key.startswith("example-")]) == 3


def test_question_gets_a_cited_answer(fake: FakeClient) -> None:
    fake.replies.append(ANSWER)
    at = chat_page().run()
    at.chat_input[0].set_value("Can I refund?").run()
    assert fake.asked[0][0] == "Can I refund?"
    assert "**Decline the refund. [1]**" in texts(at)
    assert at.expander[0].label == "Sources (1)"


def test_session_is_kept_across_questions(fake: FakeClient) -> None:
    fake.replies += [ANSWER, ANSWER]
    at = chat_page().run()
    at.chat_input[0].set_value("First").run()
    at.chat_input[0].set_value("And in 2024?").run()
    assert fake.asked[0][1] == fake.asked[1][1] is not None


def test_overload_shows_retry_and_retry_asks_again(fake: FakeClient) -> None:
    fake.replies += [ApiError(ErrorKind.OVERLOADED, "busy"), ANSWER]
    at = chat_page().run()
    at.chat_input[0].set_value("Can I refund?").run()
    assert "The AI model is busy right now" in at.warning[0].value
    at.button(key="retry-1").click().run()
    assert [q for q, _ in fake.asked] == ["Can I refund?", "Can I refund?"]
    assert not at.warning
    assert "**Decline the refund. [1]**" in texts(at)


def test_quota_offers_no_retry(fake: FakeClient) -> None:
    fake.replies.append(ApiError(ErrorKind.QUOTA, "used up", 429, retry_after_s=3600))
    at = chat_page().run()
    at.chat_input[0].set_value("Can I refund?").run()
    assert "free AI quota" in at.warning[0].value
    assert not [b for b in at.button if b.key and b.key.startswith("retry-")]


def test_conversation_is_restored_from_the_url(fake: FakeClient) -> None:
    at = chat_page()
    at.query_params["session"] = "abc123"
    at.run()
    assert "Earlier question" in texts(at) and "Earlier answer" in texts(at)


def test_new_conversation_clears_the_chat(fake: FakeClient) -> None:
    fake.replies.append(ANSWER)
    at = chat_page().run()
    at.chat_input[0].set_value("Can I refund?").run()
    first = at.session_state["session_id"]
    at.sidebar.button[0].click().run()
    assert at.session_state["session_id"] != first
    assert at.session_state["messages"] == []


def test_documents_page_lists_versions(fake: FakeClient) -> None:
    at = AppTest.from_file(str(UI / "views" / "documents.py"), default_timeout=10).run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert at.expander[0].label == "Uploaded the wrong file?"
    assert at.selectbox[0].options == ["Guidelines - 2024"]
