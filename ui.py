"""Editorial visual layer for the bank campaign study."""
from __future__ import annotations

import streamlit as st

OBSIDIAN = "#07090D"
OBSIDIAN_2 = "#0D1219"
OBSIDIAN_3 = "#131B26"
HAIRLINE = "#1E2938"
INK = "#E8EEF6"
MUTED = "#94A6BB"
CYAN = "#22D3EE"
EMERALD = "#10B981"
AMBER = "#F59E0B"

CSS = """
<style>
:root {
  --obsidian: #07090D;
  --obsidian-2: #0D1219;
  --obsidian-3: #131B26;
  --hairline: #1E2938;
  --ink: #E8EEF6;
  --muted: #94A6BB;
  --cyan: #22D3EE;
  --emerald: #10B981;
  --amber: #F59E0B;
}
html, body, [class*="css"] {
  font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp { background: var(--obsidian); color: var(--ink); }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none; }
.block-container { max-width: 1220px; padding: 2.2rem 2.3rem 5rem; }
h1, h2, h3, h4 {
  font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
  color: var(--ink) !important;
  letter-spacing: -0.035em;
  font-weight: 500;
}
p, li, label, span, div { color: var(--ink); }
a { color: var(--cyan); text-decoration: none; border-bottom: 1px solid rgba(34,211,238,.35); }
a:hover { border-bottom-color: var(--cyan); }
a, button, .metric, .panel, .verdict, .stage {
  transition: color 180ms ease, background-color 180ms ease, border-color 180ms ease;
}
.masthead {
  display: flex; justify-content: space-between; align-items: baseline;
  gap: 1rem; padding: .2rem 0 1rem; border-bottom: 1px solid var(--hairline);
}
.wordmark { font-size: 12px; letter-spacing: .18em; font-weight: 600; color: var(--ink); }
.mastmeta { display: flex; gap: 1.4rem; color: var(--muted); font-size: 11px; }
.eyebrow {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color: var(--emerald); font-size: 10px; letter-spacing: .17em;
  text-transform: uppercase; margin-bottom: .9rem;
}
.hero { padding: clamp(3.8rem, 8vw, 7.5rem) 0 2.8rem; border-bottom: 1px solid var(--hairline); }
.display {
  font-size: clamp(3.2rem, 8vw, 7rem); line-height: .94; letter-spacing: -.065em;
  max-width: 980px; margin: 0 0 1.5rem;
}
.display em { font-style: italic; color: var(--cyan); font-weight: 400; }
.lede { color: var(--muted); font-size: clamp(1rem, 1.4vw, 1.18rem); line-height: 1.65; max-width: 700px; }
.hero-foot { display: flex; flex-wrap: wrap; gap: .7rem 1.7rem; margin-top: 2.1rem; color: var(--muted); font-size: 11px; }
.hero-foot strong { color: var(--ink); font-weight: 500; }
.metric-grid {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  border-top: 1px solid var(--hairline); border-bottom: 1px solid var(--hairline);
  margin: 2.1rem 0 3.2rem;
}
.metric { padding: 1.2rem 1.1rem 1.15rem; border-right: 1px solid var(--hairline); }
.metric:last-child { border-right: none; }
.metric-label { color: var(--muted); font-size: 10px; line-height: 1.4; margin-bottom: .55rem; }
.metric-value {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: clamp(1.4rem, 2.5vw, 2.05rem); color: var(--ink); line-height: 1; letter-spacing: -.04em;
}
.metric-value.cyan { color: var(--cyan); }
.metric-value.emerald { color: var(--emerald); }
.metric-value.amber { color: var(--amber); }
.metric-sub { color: var(--muted); font-size: 10px; line-height: 1.4; margin-top: .55rem; }
.section { padding: 2.6rem 0 .3rem; }
.section-head {
  display: grid; grid-template-columns: 74px minmax(0, 1fr); gap: 1.2rem;
  padding: 1.2rem 0 1.1rem; border-top: 1px solid var(--hairline);
}
.section-index {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color: var(--cyan); font-size: 11px; padding-top: .45rem;
}
.section-title { font-size: clamp(1.8rem, 3.3vw, 2.9rem); line-height: 1.03; margin: 0; }
.section-copy { color: var(--muted); font-size: .96rem; line-height: 1.65; max-width: 780px; margin: .65rem 0 0; }
.body-copy { color: var(--muted); font-size: .95rem; line-height: 1.7; }
.body-copy strong, .body-copy b { color: var(--ink); font-weight: 600; }
.panel {
  background: var(--obsidian-2); border: 1px solid var(--hairline);
  padding: 1.2rem 1.25rem; height: 100%;
}
.panel:hover { border-color: #34465B; }
.panel-title { color: var(--ink); font-size: 13px; font-weight: 600; margin-bottom: .35rem; }
.panel-copy { color: var(--muted); font-size: 12px; line-height: 1.6; }
.stage {
  border-top: 1px solid var(--hairline); padding: 1rem 0 0; min-height: 8rem;
}
.stage-number { color: var(--cyan); font-family: ui-monospace, monospace; font-size: 11px; }
.stage-title { color: var(--ink); font-size: 1.35rem; margin: .3rem 0 .3rem; }
.stage-copy { color: var(--muted); font-size: 12px; line-height: 1.6; }
.verdict { border: 1px solid var(--hairline); padding: 1.25rem 1.3rem 1.2rem; background: var(--obsidian-2); }
.verdict.accept { border-left: 3px solid var(--emerald); }
.verdict.reject { border-left: 3px solid var(--amber); }
.verdict-label { color: var(--muted); font-size: 10px; margin-bottom: .5rem; }
.verdict-value { font-size: clamp(1.8rem, 3.8vw, 2.8rem); line-height: 1; font-weight: 600; letter-spacing: -.05em; }
.verdict.accept .verdict-value { color: var(--emerald); }
.verdict.reject .verdict-value { color: var(--amber); }
.verdict-detail { color: var(--muted); font-size: 12px; line-height: 1.55; margin-top: .65rem; }
.probability {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: clamp(2.4rem, 5vw, 4.4rem); line-height: 1; letter-spacing: -.06em; color: var(--cyan);
}
.probability-label { color: var(--muted); font-size: 10px; margin-bottom: .5rem; }
.band { color: var(--muted); font-size: 11px; line-height: 1.5; margin-top: .55rem; }
.rule { border: none; border-top: 1px solid var(--hairline); margin: 1.2rem 0; }
.caption { color: var(--muted); font-size: 11px; line-height: 1.55; }
.tag {
  display: inline-block; border: 1px solid var(--hairline); color: var(--muted);
  font-size: 10px; padding: .18rem .45rem; margin-right: .3rem;
}
.tag.cyan { color: var(--cyan); border-color: rgba(34,211,238,.4); }
.tag.emerald { color: var(--emerald); border-color: rgba(16,185,129,.4); }
.footer {
  display: flex; justify-content: space-between; gap: 1rem; border-top: 1px solid var(--hairline);
  margin-top: 3.8rem; padding-top: 1rem; color: var(--muted); font-size: 10px;
}
[data-testid="stSidebar"] { background: var(--obsidian-2); border-right: 1px solid var(--hairline); }
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stRadioOption"] > div > div > div:first-child { display: none; }
[data-testid="stRadioOption"] > div > div { gap: 0; }
[data-testid="stRadioOption"] { padding: .1rem 0; border-bottom: 1px solid transparent; }
[data-testid="stRadioOption"]:has(input:checked) { border-bottom-color: var(--cyan); }
[data-testid="stRadioOption"]:has(input:checked) p { color: var(--cyan) !important; font-weight: 600; }
[data-testid="stSidebar"] .stRadio label {
  color: var(--muted) !important; padding: .38rem 0 .38rem .75rem;
  border-left: 2px solid transparent;
}
[data-testid="stSidebar"] .stRadio label:hover { color: var(--ink) !important; }
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
  color: var(--ink) !important; border-left-color: var(--cyan);
}
[data-testid="stMetric"] { background: var(--obsidian-2); border: 1px solid var(--hairline); padding: .9rem; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--cyan); font-family: ui-monospace, monospace; }
[data-testid="stDataFrame"] { border: 1px solid var(--hairline); }
div[data-testid="stExpander"] { border: 1px solid var(--hairline); background: var(--obsidian-2); border-radius: 0; }
div[data-testid="stAlert"] { background: var(--obsidian-2); border: 1px solid var(--hairline); color: var(--muted); }
.stSlider [data-baseweb="slider"] div { color: var(--cyan); }
button[kind="primary"] { background: var(--emerald); border-color: var(--emerald); color: #04120C; }
@media (max-width: 760px) {
  .block-container { padding: 1.2rem 1rem 4rem; }
  .mastmeta { display: none; }
  .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .metric:nth-child(2) { border-right: none; }
  .metric:nth-child(-n+2) { border-bottom: 1px solid var(--hairline); }
  .section-head { grid-template-columns: 42px minmax(0, 1fr); gap: .7rem; }
}
@media (prefers-reduced-motion: no-preference) {
  .hero, .section { animation: rise 420ms ease both; }
  @keyframes rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def masthead(artifact: dict) -> None:
    dataset = artifact.get("dataset", {})
    st.markdown(
        f"""
        <div class="masthead">
          <div class="wordmark">MOAZ / BANK CAMPAIGN</div>
          <div class="mastmeta">
            <span>UCI Bank Marketing</span>
            <span>{dataset.get('rows', 45211):,} contacts</span>
            <span>Portugal, 2008 to 2010</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, lede: str, eyebrow: str, stats: list[tuple[str, str]]) -> None:
    foot = "".join(f"<span><strong>{value}</strong> {label}</span>" for value, label in stats)
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{eyebrow}</div>
          <h1 class="display">{title}</h1>
          <p class="lede">{lede}</p>
          <div class="hero-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metrics(items: list[tuple[str, str, str, str]]) -> None:
    cards = []
    for label, value, sub, tone in items:
        cards.append(
            f'<div class="metric"><div class="metric-label">{label}</div>'
            f'<div class="metric-value {tone}">{value}</div>'
            f'<div class="metric-sub">{sub}</div></div>'
        )
    st.markdown(f'<div class="metric-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def section(number: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="section-head">
          <div class="section-index">{number}</div>
          <div><h2 class="section-title">{title}</h2><p class="section-copy">{copy}</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel(title: str, copy: str) -> None:
    st.markdown(
        f'<div class="panel"><div class="panel-title">{title}</div>'
        f'<div class="panel-copy">{copy}</div></div>',
        unsafe_allow_html=True,
    )


def verdict(accepted: bool, probability: float, threshold: float, detail: str) -> None:
    klass = "accept" if accepted else "reject"
    label = "Call" if accepted else "Do not call"
    st.markdown(
        f"""
        <div class="verdict {klass}">
          <div class="verdict-label">Decision at threshold {threshold:.2f}</div>
          <div class="verdict-value">{label}</div>
          <div class="verdict-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def footer(artifact: dict) -> None:
    st.markdown(
        f"""
        <div class="footer">
          <span>Moaz Alhomsi. Bank campaign study.</span>
          <span>{artifact.get('protocol', {}).get('outer_splits', 5)} outer folds. Artifact {artifact.get('schema_version', '')}.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _chart_config(chart):
    return (
        chart
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=MUTED, titleColor=MUTED, gridColor="#1A2432",
            domainColor=HAIRLINE, tickColor=HAIRLINE,
            labelFont="Inter", titleFont="Inter", labelFontSize=10, titleFontSize=10, titlePadding=10,
        )
        .configure_legend(
            labelColor=MUTED, titleColor=MUTED, labelFont="Inter", titleFont="Inter",
            labelFontSize=10, titleFontSize=10, orient="top",
        )
    )


def chart_style(chart, height: int = 300):
    return _chart_config(chart.properties(height=height, background="transparent"))


def facet_style(chart):
    return _chart_config(chart)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"
