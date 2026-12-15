"""Entry point: `streamlit run ui/app.py` (the API must be running, see README)."""

from __future__ import annotations

import streamlit as st

from policy_ui import theme
from policy_ui.shared import get_settings, status_line

st.set_page_config(
    page_title="Policy Assistant",
    page_icon=":material/policy:",
    layout="centered",
    initial_sidebar_state="expanded",
)
st.html(theme.CSS)

pages = [
    st.Page("views/chat.py", title="Ask the policy", icon=":material/forum:", default=True),
    st.Page("views/documents.py", title="Policy documents", icon=":material/description:"),
]
navigation = st.navigation(pages)

with st.sidebar:
    st.caption(get_settings().company_name)
    icon, text = status_line()
    st.caption(f"{icon} {text}")

navigation.run()
