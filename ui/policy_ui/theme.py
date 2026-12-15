"""The look of the presentation deck: palette, fonts and the blurred background.

Colors and fonts come from the deck's build script, so the UI and the slides match.
Base colors and fonts are set in `.streamlit/config.toml`; this adds what the theme
options can't express (background image, glass panels, badges).
"""

from __future__ import annotations

from html import escape

BACKGROUND = "#0A0A0F"
PANEL = "#17131F"
TEXT = "#F5F3FF"
MUTED = "#A1A1B5"
TEAL = "#85CED1"
VIOLET = "#A78BFA"
PINK = "#F472B6"
LAVENDER = "#C4B5FD"
ROSE = "#FDA4AF"
DARK_TEAL = "#5BB5B9"

HEADING_FONT = "'JetBrains Mono', ui-monospace, monospace"

CSS = f"""
<style>
.stApp {{
  background:
    linear-gradient(rgba(10, 10, 15, 0.25), rgba(10, 10, 15, 0.55)),
    url("app/static/bkg.jpg") center / cover fixed,
    {BACKGROUND};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{
  background: rgba(23, 19, 31, 0.82);
  backdrop-filter: blur(12px);
  border-right: 1px solid rgba(245, 243, 255, 0.06);
}}
[data-testid="stBottomBlockContainer"], [data-testid="stBottom"] > div {{
  background: transparent;
}}
[data-testid="stChatMessage"] {{
  background: rgba(23, 19, 31, 0.72);
  backdrop-filter: blur(10px);
  border: 1px solid rgba(245, 243, 255, 0.07);
  border-radius: 14px;
  padding: 0.9rem 1.1rem;
}}
[data-testid="stExpander"] details {{
  background: rgba(10, 10, 15, 0.45);
  border-color: rgba(245, 243, 255, 0.08);
  border-radius: 10px;
}}
.pa-title {{
  font-family: {HEADING_FONT};
  font-weight: 700;
  font-size: 1.9rem;
  color: {TEXT};
  margin: 0;
}}
.pa-subtitle {{ color: {MUTED}; margin: 0.2rem 0 1.2rem 0; }}
.pa-accent {{ color: {TEAL}; }}
.pa-badges {{ display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0 0 0.6rem 0; }}
.pa-badge {{
  font-family: {HEADING_FONT};
  font-size: 0.75rem;
  font-weight: 700;
  color: {BACKGROUND};
  border-radius: 999px;
  padding: 0.15rem 0.7rem;
}}
.pa-note {{ color: {MUTED}; font-size: 0.85rem; margin: -0.2rem 0 0.6rem 0; }}
.pa-check {{ color: {DARK_TEAL}; font-size: 0.8rem; margin-top: 0.5rem; }}
.pa-source {{ margin-bottom: 0.8rem; }}
.pa-source-head {{ font-family: {HEADING_FONT}; font-size: 0.8rem; color: {LAVENDER}; }}
.pa-quote {{
  border-left: 3px solid {VIOLET};
  padding: 0.2rem 0 0.2rem 0.8rem;
  color: {TEXT};
  font-style: italic;
}}
.pa-section {{
  font-family: {HEADING_FONT};
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: {PINK};
  text-transform: uppercase;
}}
</style>
"""

# Badge colors cycle like the year colors on the slides.
BADGE_COLORS = [PINK, TEAL, VIOLET, ROSE, LAVENDER]


def badges_html(labels: list[str]) -> str:
    pills = "".join(
        f'<span class="pa-badge" style="background:{BADGE_COLORS[i % len(BADGE_COLORS)]}">'
        f"{escape(label)}</span>"
        for i, label in enumerate(labels)
    )
    return f'<div class="pa-badges">{pills}</div>'


def header_html(title: str, subtitle: str) -> str:
    return f'<p class="pa-title">{escape(title)}</p><p class="pa-subtitle">{escape(subtitle)}</p>'
