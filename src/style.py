"""Estilo visual de la aplicación Streamlit (solo presentación, sin lógica)."""
import streamlit as st

PRIMARY = "#5B8CFF"
PRIMARY_DARK = "#0F2A6B"
SOFT = "#172036"
BORDER = "#2A3556"

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1500px; }}

.hero {{
    background: linear-gradient(135deg, {PRIMARY_DARK} 0%, #2A4FB8 100%);
    color: #FFFFFF; border-radius: 16px; padding: 1.6rem 2rem; margin-bottom: 1.2rem;
}}
.hero h1 {{ color: #FFFFFF; margin: 0; padding: 0; font-size: 2.2rem; }}
.hero p {{ margin: .35rem 0 0 0; font-size: 1.1rem; color: #E6ECFF; }}
.hero .meta {{ font-size: .9rem; color: #BFCDFB; margin-top: .6rem; }}

[data-testid="stMetric"] {{
    background: {SOFT}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 18px;
}}
[data-testid="stMetricLabel"] p {{ color: #9AA6C4; font-weight: 600; }}
[data-testid="stMetricValue"] {{ color: #A9C1FF; }}

.stTabs [data-baseweb="tab-list"] {{ gap: .1rem; flex-wrap: wrap; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: .5rem .55rem; border-radius: 8px 8px 0 0; }}
.stTabs [data-baseweb="tab"] p {{ font-size: .86rem; font-weight: 600; white-space: nowrap; }}
.stTabs [aria-selected="true"] {{ background: {SOFT}; }}

h2 {{ font-size: 1.75rem; color: #C9D7FF; }}
h3 {{ color: #C9D7FF; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}
[data-testid="stExpander"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}
.stButton > button, [data-testid="stFormSubmitButton"] button {{ border-radius: 10px; font-weight: 600; }}
hr {{ border-color: {BORDER}; }}
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, meta: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p><div class="meta">{meta}</div></div>',
        unsafe_allow_html=True,
    )
