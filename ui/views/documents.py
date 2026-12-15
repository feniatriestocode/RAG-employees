"""Documents page: which policy versions are indexed, and uploading a new one."""

from __future__ import annotations

import streamlit as st

from policy_ui import theme, view
from policy_ui.client import ApiError
from policy_ui.shared import get_client, policy_versions

st.html(
    theme.header_html(
        "Policy documents",
        "The versions the assistant answers from, and a place to add new ones",
    )
)


def show_error(error: ApiError) -> None:
    shown = view.error_view(error, timezone=st.context.timezone)
    show = {"info": st.info, "warning": st.warning, "error": st.error}[shown.tone]
    show(f"**{shown.title}**  \n{shown.body}")


# ---------------------------------------------------------------- indexed versions

st.html('<p class="pa-section">Indexed versions</p>')
try:
    versions = policy_versions()
except ApiError as exc:
    show_error(exc)
    if st.button("Try again", icon=":material/refresh:"):
        policy_versions.clear()
        st.rerun()
else:
    if not versions:
        st.info("No policy documents yet. Upload the first one below.")
    else:
        st.dataframe(
            [
                {
                    "Document": v["title"],
                    "Version": v["version_label"],
                    "In effect from": v["effective_from"],
                    "Until": v["effective_to"] or "now (current)",
                    "Pages": v["page_count"],
                }
                for v in sorted(versions, key=lambda v: v["effective_from"], reverse=True)
            ],
            hide_index=True,
            use_container_width=True,
        )

# ---------------------------------------------------------------- upload

st.html('<p class="pa-section">Add a policy document</p>')
with st.form("upload", clear_on_submit=True, border=True):
    file = st.file_uploader("Policy PDF", type=["pdf"])
    st.caption(
        "The year, version and start date are read from the PDF. "
        "Only fill these in if they're missing or wrong in the document."
    )
    c1, c2, c3 = st.columns(3)
    year = c1.number_input("Year", min_value=1950, max_value=2100, value=None, step=1)
    label = c2.text_input("Version label", max_chars=40, placeholder="e.g. 2025")
    effective_from = c3.date_input("In effect from", value=None, format="YYYY-MM-DD")
    submitted = st.form_submit_button("Upload and index", icon=":material/upload_file:")

if submitted:
    if file is None:
        st.warning("Pick a PDF first.")
    else:
        with st.spinner(f"Reading and indexing {file.name}, this can take a minute..."):
            try:
                result = get_client().upload(
                    file.name,
                    file.getvalue(),
                    year=int(year) if year is not None else None,
                    version_label=label.strip() or None,
                    effective_from=effective_from,
                )
            except ApiError as exc:
                show_error(exc)
            else:
                policy_versions.clear()
                if result["status"] == "indexed":
                    st.success(
                        f"**{result['filename']}** is indexed ({result['chunks']} passages). "
                        "The assistant can answer from it now."
                    )
                else:
                    st.info(f"**{result['filename']}** was already indexed, nothing changed.")
                if st.button("Refresh the list", icon=":material/refresh:"):
                    st.rerun()
