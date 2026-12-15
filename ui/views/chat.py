"""Chat page: questions, cited answers, and what to do when something fails."""

from __future__ import annotations

import re
import uuid
from html import escape
from typing import Any

import streamlit as st

from policy_ui import theme, view
from policy_ui.client import ApiError
from policy_ui.shared import get_client, get_settings

ASSISTANT = ":material/support_agent:"
USER = ":material/person:"
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
EXAMPLES = [
    "Based on the 2020 policy, can I refund a purchase from 10 days ago without a receipt?",
    "What does the current policy say about checking a customer's ID?",
    "How did the refund window change between 2020 and 2024?",
]

settings = get_settings()
client = get_client()
state = st.session_state


# ---------------------------------------------------------------- session


def start_session(session_id: str | None = None) -> None:
    """New conversation, or resume one from the URL (?session=...) after a page reload."""
    state.session_id = session_id or uuid.uuid4().hex
    state.messages = []
    if session_id:
        try:
            for turn in client.history(session_id):
                key = "text" if turn["role"] == "user" else "markdown"
                state.messages.append({"role": turn["role"], key: turn["content"]})
        except ApiError:
            pass  # the conversation just starts empty
    st.query_params["session"] = state.session_id


if "session_id" not in state:
    from_url = st.query_params.get("session")
    start_session(from_url if from_url and SESSION_ID.match(from_url) else None)


def ask(question: str, *, retry: bool = False) -> None:
    state.pending = {"question": question, "retry": retry}


# ---------------------------------------------------------------- rendering


def render_response(response: dict[str, Any]) -> None:
    badges = view.version_badges(response)
    if badges:
        st.html(theme.badges_html([b.label for b in badges]))
        for note in [b.note for b in badges if b.note]:
            st.html(f'<p class="pa-note">{escape(note)}</p>')
    banner = view.status_banner(response)
    if banner:
        show = st.warning if banner.tone == "warning" else st.info
        show(f"**{banner.title}**" + (f"  \n{banner.body}" if banner.body else ""))
    body = view.answer_markdown(response)
    if body:
        st.markdown(body)
    citations = response.get("citations", [])
    if citations:
        with st.expander(f"Sources ({len(citations)})", icon=":material/menu_book:"):
            for c in citations:
                head = f"[{c['ref']}] {c['document']} · {c['section']} · {c['pages']}"
                st.html(
                    f'<div class="pa-source"><div class="pa-source-head">{escape(head)}</div>'
                    f'<div class="pa-quote">“{escape(c["quote"])}”</div></div>'
                )
    checked = view.verification_note(response)
    if checked:
        st.html(f'<p class="pa-check">✓ {escape(checked)}</p>')


def render_error(message: dict[str, Any], index: int) -> None:
    error: ApiError = message["error"]
    shown = view.error_view(error, timezone=st.context.timezone)
    show = {"info": st.info, "warning": st.warning, "error": st.error}[shown.tone]
    show(f"**{shown.title}**  \n{shown.body}")
    is_last = index == len(state.messages) - 1
    if (
        shown.can_retry
        and is_last
        and st.button("Try again", icon=":material/refresh:", key=f"retry-{index}")
    ):
        state.messages.pop()
        ask(message["question"], retry=True)
        st.rerun()


# ---------------------------------------------------------------- page

with st.sidebar:
    if st.button("New conversation", icon=":material/add_comment:", use_container_width=True):
        start_session()
        st.rerun()

st.html(
    theme.header_html(
        "Policy Assistant",
        f"Cited, version-aware answers from {settings.company_name}'s customer policy",
    )
)

with st.chat_message("assistant", avatar=ASSISTANT):
    st.markdown(settings.greeting)
    if not state.messages and "pending" not in state:
        st.html('<p class="pa-section">Try asking</p>')
        for i, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example-{i}", type="tertiary"):
                ask(example)
                st.rerun()

for i, message in enumerate(state.messages):
    is_user = message["role"] == "user"
    with st.chat_message(message["role"], avatar=USER if is_user else ASSISTANT):
        if is_user:
            st.markdown(message["text"])
        elif "error" in message:
            render_error(message, i)
        elif "response" in message:
            render_response(message["response"])
        else:
            st.markdown(message["markdown"])

if prompt := st.chat_input("Ask about a policy, e.g. a refund case in a specific year"):
    ask(prompt)

pending = state.pop("pending", None)
if pending:
    question = pending["question"]
    if not pending["retry"]:
        state.messages.append({"role": "user", "text": question})
        with st.chat_message("user", avatar=USER):
            st.markdown(question)
    with (
        st.chat_message("assistant", avatar=ASSISTANT),
        st.spinner("Looking through the policy and checking my sources..."),
    ):
        try:
            result = client.chat(question, state.session_id)
            state.messages.append({"role": "assistant", "response": result})
        except ApiError as exc:
            state.messages.append({"role": "assistant", "error": exc, "question": question})
    st.rerun()
