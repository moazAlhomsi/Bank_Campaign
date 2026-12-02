"""Shared visual layer for the bank marketing app."""
import streamlit as st

CSS = """
<style>
:root {
  --obsidian: #07090D; --obsidian-2: #0D1219; --obsidian-3: #131B26;
  --hairline: #1E2938; --ink: #E8EEF6; --muted: #94A6BB;
  --cyan: #22D3EE; --emerald: #10B981; --amber: #F59E0B;
}
.stApp { background: var(--obsidian); color: var(--ink); }
.block-container { max-width: 1060px; padding-top: 2.5rem; padding-bottom: 4rem; }
h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -0.02em; }
p, label, .stMarkdown, .stCaption, li { color: var(--muted); }
[data-testid="stMetric"] {
  background: var(--obsidian-2); border: 1px solid var(--hairline);
  border-radius: 14px; padding: 16px 18px;
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--cyan); font-variant-numeric: tabular-nums; }
[data-testid="stSidebar"] { background: var(--obsidian-2); border-right: 1px solid var(--hairline); }
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stExpander"] { border: 1px solid var(--hairline); border-radius: 12px; background: var(--obsidian-2); }
[data-testid="stDataFrame"] { border: 1px solid var(--hairline); border-radius: 12px; }
div[data-baseweb="radio"] label { color: var(--ink) !important; }
.eyebrow {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--emerald); margin-bottom: 10px;
}
.lede { color: var(--muted); font-size: 15px; line-height: 1.75; max-width: 680px; }
.hero {
  background: linear-gradient(135deg, rgba(34,211,238,.09), rgba(16,185,129,.04) 55%, transparent);
  border: 1px solid var(--hairline); border-radius: 18px; padding: 26px 28px; margin-bottom: 20px;
}
.hero h1 { margin: 0 0 8px 0; font-size: 32px; }
.note {
  border-left: 2px solid var(--cyan); padding: 2px 0 2px 14px;
  color: var(--muted); font-size: 13px; line-height: 1.7;
}
hr { border-color: var(--hairline); }
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, lede: str, eyebrow: str = "UCI bank marketing · 45,211 contacts") -> None:
    st.markdown(
        f'<div class="hero"><p class="eyebrow">{eyebrow}</p>'
        f'<h1>{title}</h1><p class="lede">{lede}</p></div>',
        unsafe_allow_html=True,
    )
