"""ionoscan look and feel: palette, CSS and small HTML helpers. Edit the values below to retheme the app."""
from __future__ import annotations

import streamlit as st

# Estimated from the Figma screenshot. Confirm exact values with Figma Inspect and change them here.
PRIMARY = "#0F766E"
PRIMARY_SOFT = "#DCEFEA"
BG = "#F6F8F7"
CARD = "#FFFFFF"
BORDER = "#E1E8E5"
TEXT = "#16211F"
MUTED = "#5E6E69"
FONT = "Inter"            # Google font name; change if the design uses another one
RADIUS = "16px"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family={FONT.replace(' ', '+')}:wght@400;500;600;700&display=swap');
.stApp, .stApp :is(p, label, h1, h2, h3, h4, h5, h6, li, a, td, th, input, textarea, button, [data-testid="stMarkdownContainer"]) {{
  font-family: '{FONT}', system-ui, sans-serif; }}
/* keep Streamlit's icon font: icons are text ligatures and break if Inter is forced onto them */
span[data-testid="stIconMaterial"], [class*="material-symbols"], .material-icons, .material-symbols-rounded {{
  font-family: 'Material Symbols Rounded', 'Material Icons' !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1400px; }}
footer, #MainMenu {{ visibility: hidden; }}

h1, h2, h3 {{ color: {TEXT}; letter-spacing: -0.02em; font-weight: 650; }}
h2, h3 {{ font-size: 1.25rem; }}
.eyebrow {{ color: {PRIMARY}; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.25rem; }}
.page-title {{ font-size: 2.3rem; font-weight: 650; letter-spacing: -0.025em; color: {TEXT}; line-height: 1.15; margin: 0; }}
.page-sub {{ color: {MUTED}; font-size: 1rem; margin: 0.4rem 0 1.4rem 0; }}
.project-line {{ color: {MUTED}; font-size: 0.8rem; margin-bottom: 1rem; }}

[data-testid="stSidebar"] {{ background: {CARD}; border-right: 1px solid {BORDER}; }}
.brand {{ display: flex; align-items: center; gap: 0.6rem; margin: 0.2rem 0 1rem 0; }}
.brand-mark {{ width: 38px; height: 38px; border-radius: 11px; background: {PRIMARY}; color: #fff;
  display: flex; align-items: center; justify-content: center; font-size: 1.1rem; }}
.brand-name {{ font-size: 1.45rem; font-weight: 600; letter-spacing: -0.02em; color: {TEXT}; }}
.side-note {{ background: {PRIMARY_SOFT}33; border: 1px solid {PRIMARY_SOFT}; border-radius: {RADIUS};
  padding: 0.8rem 0.9rem; color: {MUTED}; font-size: 0.85rem; margin-top: 0.6rem; }}
.side-note b {{ color: {PRIMARY}; font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; }}

[data-testid="stVerticalBlockBorderWrapper"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {RADIUS}; }}
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {RADIUS}; padding: 0.9rem 1.1rem; }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
[data-testid="stMetricValue"] {{ font-weight: 600; letter-spacing: -0.02em; color: {TEXT}; }}

[data-testid="stFileUploaderDropzone"] {{ border: 1.5px dashed #C3D0CB; border-radius: {RADIUS}; background: #FBFCFB; padding: 1.2rem; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {PRIMARY}; }}

button[kind="primary"], [data-testid="stBaseButton-primary"] {{ background: {PRIMARY}; border-color: {PRIMARY}; border-radius: 12px; font-weight: 600; }}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {{ background: #0B5F58; border-color: #0B5F58; }}
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {{ border-radius: 12px; border-color: {BORDER}; }}

[data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom: 1px solid {BORDER}; }}
[data-baseweb="tab-highlight"] {{ background-color: {PRIMARY}; }}
[data-testid="stExpander"], [data-testid="stDataFrame"], [data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stExpander"] {{ border-color: {BORDER}; background: {CARD}; }}
[data-testid="stPlotlyChart"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: {RADIUS}; padding: 0.4rem; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, eyebrow: str, project: str) -> None:
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div><h1 class="page-title">{title}</h1>'
        f'<p class="page-sub">{subtitle}</p><div class="project-line">{project}</div>',
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.markdown(
        '<div class="brand"><div class="brand-mark">◈</div><div class="brand-name">ionoscan</div></div>',
        unsafe_allow_html=True,
    )


def sidebar_note() -> None:
    st.markdown(
        '<div class="side-note"><b>Research workspace</b><br>A clearer view of the ionosphere.<br>'
        '<span style="color:#0F766E">IRNSS / NavIC observations</span></div>',
        unsafe_allow_html=True,
    )
