"""Shared visual layer for the bank marketing app: obsidian, cyan, emerald."""
from html import escape

import streamlit as st
import streamlit.components.v1 as components

CSS = """
<style>
:root {
  --obsidian: #07090D; --obsidian-2: #0D1219; --obsidian-3: #131B26;
  --hairline: #1E2938; --ink: #E8EEF6; --muted: #94A6BB;
  --cyan: #22D3EE; --emerald: #10B981; --amber: #F59E0B;
}
.stApp { background: var(--obsidian); color: var(--ink); }
.block-container { max-width: 1040px; padding-top: 2.2rem; padding-bottom: 4rem; }
h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -0.035em; line-height: 1.08; }
p, label, .stMarkdown, .stCaption, li { color: var(--muted); }

@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
[data-testid="stVerticalBlock"] > div { animation: rise .45s cubic-bezier(.22,1,.36,1) both; }
@media (prefers-reduced-motion: reduce) {
  [data-testid="stVerticalBlock"] > div { animation: none; }
}

.hero {
  border: 1px solid var(--hairline); border-radius: 18px;
  padding: 30px 32px 26px; margin-bottom: 20px;
  background:
    radial-gradient(560px 240px at 90% -25%, rgba(34,211,238,.10), transparent 66%),
    var(--obsidian-2);
}
.hero .tag {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--cyan); margin: 0 0 14px 0;
}
.hero h1 {
  margin: 0 0 12px 0; font-size: clamp(30px, 4.6vw, 42px);
  letter-spacing: -0.04em; line-height: 1.02; max-width: 18ch;
}
.hero .lede { color: var(--muted); font-size: 15px; line-height: 1.72; max-width: 62ch; margin: 0; }

.tag {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--emerald); margin-bottom: 10px;
}
.lede { color: var(--muted); font-size: 15px; line-height: 1.75; max-width: 680px; }
.note {
  border-left: 2px solid var(--cyan); padding: 2px 0 2px 14px;
  color: var(--muted); font-size: 13px; line-height: 1.7;
}

[data-testid="stMetric"] {
  background: var(--obsidian-2); border: 1px solid var(--hairline);
  border-radius: 14px; padding: 16px 18px; transition: border-color .18s ease;
}
[data-testid="stMetric"]:hover { border-color: #2A3644; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] {
  color: var(--cyan); font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
}
[data-testid="stSidebar"] { background: var(--obsidian-2); border-right: 1px solid var(--hairline); }
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stExpander"] { border: 1px solid var(--hairline); border-radius: 12px; background: var(--obsidian-2); }
[data-testid="stDataFrame"] { border: 1px solid var(--hairline); border-radius: 12px; }
div[data-baseweb="radio"] label { color: var(--ink) !important; }
hr { border-color: var(--hairline); }
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(
    title: str,
    lede: str,
    eyebrow: str = "UCI bank marketing · 45,211 contacts",
    tag: str = "Campaign response",
) -> None:
    st.markdown(
        f'<div class="hero"><p class="tag">// {escape(tag)}</p>'
        f'<h1>{escape(title)}</h1><p class="lede">{escape(lede)}</p>'
        f'<p class="tag" style="color:#64748B;margin:14px 0 0 0">{escape(eyebrow)}</p></div>',
        unsafe_allow_html=True,
    )


def counter_band(items: list[tuple[str, float, str]], height: int = 116) -> None:
    """Counters that count up once, inside their own iframe.

    Streamlit strips <script> from markdown, so the animation lives in a
    components iframe with a transparent body. Reduced-motion visitors see
    the final numbers immediately.
    """
    cells = []
    for label, value, note in items:
        decimals = 0 if float(value).is_integer() else 3
        cells.append(
            f'<div class="cell"><div class="value" data-v="{value}" data-d="{decimals}">0</div>'
            f'<div class="label">{escape(label)}</div>'
            f'<div class="note">{escape(note)}</div></div>'
        )

    html = f"""
<div class="band">{''.join(cells)}</div>
<style>
  html, body {{ margin: 0; background: transparent; }}
  .band {{ display: grid; grid-template-columns: repeat({len(items)}, 1fr); gap: 12px;
           font-family: Inter, ui-sans-serif, system-ui, sans-serif; }}
  .cell {{ background: #0D1219; border: 1px solid #1E2938; border-radius: 14px; padding: 14px 16px; }}
  .value {{ color: #E8EEF6; font-size: 26px; font-weight: 650; letter-spacing: -.03em;
            font-variant-numeric: tabular-nums; line-height: 1; }}
  .label {{ color: #94A6BB; font-size: 10px; letter-spacing: .14em; text-transform: uppercase;
            margin-top: 8px; }}
  .note {{ color: #64748B; font-size: 10.5px; margin-top: 3px; line-height: 1.4; }}
</style>
<script>
  const fmt = (v, d) => v.toLocaleString('en-US',
    {{ minimumFractionDigits: d, maximumFractionDigits: d }});
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.querySelectorAll('.value').forEach((el) => {{
    const target = parseFloat(el.dataset.v || '0');
    const dec = parseInt(el.dataset.d || '0', 10);
    if (reduce) {{ el.textContent = fmt(target, dec); return; }}
    const t0 = performance.now(), dur = 850;
    const tick = (t) => {{
      const p = Math.min(1, (t - t0) / dur);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(target * eased, dec);
      if (p < 1) requestAnimationFrame(tick);
    }};
    requestAnimationFrame(tick);
  }});
</script>
"""
    components.html(html, height=height, scrolling=False)


def methodology(title: str, body: str) -> None:
    with st.expander(f"// {title}"):
        st.markdown(body)
