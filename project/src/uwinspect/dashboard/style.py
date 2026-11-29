"""Visual theme for the dashboard: deep-navy industrial look, cyan accent, Inter + JetBrains Mono.

One place for colours, chart styling and small HTML components, so every page looks the same.
Severity / Ri colours follow the usual inspection convention (blue = light, amber = moderate,
red = heavy) so a client reads them without a legend.
"""
from __future__ import annotations

import html

import altair as alt
import streamlit as st

NAVY = "#0A1F3C"
NAVY_DEEP = "#071830"
PANEL = "#0E2747"
PANEL_HI = "#123158"
CYAN = "#00B4D8"
TEXT = "#E8EEF6"
MUTED = "rgba(232,238,246,0.62)"
FAINT = "rgba(232,238,246,0.38)"
BORDER = "rgba(255,255,255,0.12)"

SEVERITY = {"Light": "#4F8EF7", "Moderate": "#F5B841", "Heavy": "#EF5350"}
PRIORITY = {"P1": "#EF5350", "P2": "#F5B841", "P3": "#4F8EF7"}
RI = {"Ri0": "#4F8EF7", "Ri1": "#F2E35B", "Ri2": "#F5B841", "Ri3": "#F39237", "Ri4": "#EE6A3C", "Ri5": "#E53935"}
CLASS = {"corrosion": "#EF5350", "defect": "#F39237", "paint_peel": "#F5B841", "marine_growth": "#4FD1A5",
         "ship_hull": "#7C8CF8", "anode": "#B794F4", "propeller": "#94A3B8", "sea_chest_grating": "#00B4D8",
         "over_board_valve": "#F06292", "bilge_keel": "#A1887F"}
BRANCH = {"original": "#94A3B8", "conservative": "#4FD1A5", "conservative_fusion": "#7C8CF8",
          "uvenet": "#00B4D8", "uvenet_s": "#5EC8E5", "undive": "#F5B841", "selective": "#F06292"}
PALETTE = [CYAN, "#7C8CF8", "#F5B841", "#EF5350", "#4FD1A5", "#B794F4", "#94A3B8", "#F06292"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root {{ --cyan:{CYAN}; --panel:{PANEL}; --border:{BORDER}; --muted:{MUTED}; }}
html, body, h1, h2, h3, h4, h5, h6, p, li, label, td, th, button, input, textarea, select,
[data-testid="stMarkdownContainer"] *, [data-testid="stSidebarNav"] span, [data-testid="stMetricValue"] div,
[data-testid="stCaptionContainer"], [data-baseweb="tab"] p {{
  font-family: 'Inter', system-ui, sans-serif !important; }}
.stApp {{
  background:
    radial-gradient(1200px 600px at 75% -10%, rgba(0,180,216,0.10), transparent 60%),
    radial-gradient(circle at 1px 1px, rgba(255,255,255,0.045) 1px, transparent 0) 0 0 / 26px 26px,
    linear-gradient(180deg, {NAVY} 0%, {NAVY_DEEP} 100%);
  color: {TEXT}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {NAVY_DEEP}; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebarNav"] a span {{ font-size: 0.92rem; }}
h1, h2, h3 {{ font-weight: 500 !important; letter-spacing: -0.025em; color: {TEXT}; }}
h1 {{ font-size: 2.6rem !important; line-height: 1.08 !important; }}
h2 {{ font-size: 1.7rem !important; }}
h3 {{ font-size: 1.2rem !important; }}
p, li {{ color: rgba(232,238,246,0.82); }}
code {{ font-family: 'JetBrains Mono', monospace !important; color: {CYAN}; background: rgba(0,180,216,0.08); }}
/* section label: 01  CAPABILITY */
.eyebrow {{ font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.22em;
  text-transform: uppercase; color: {FAINT}; margin: 1.6rem 0 0.3rem 0; }}
.eyebrow b {{ color: {CYAN}; font-weight: 500; margin-right: 0.8em; }}
.lede {{ color: {MUTED}; font-size: 1.02rem; max-width: 60rem; margin-bottom: 0.6rem; }}
.accent {{ color: {CYAN}; }}
/* hero */
.hero {{ padding: 2.2rem 0 1.4rem 0; border-bottom: 1px solid {BORDER}; margin-bottom: 1.2rem; }}
.hero h1 {{ font-size: 3.1rem !important; margin: 0.3rem 0 0.6rem 0; }}
/* big stat */
.stat {{ padding: 0.4rem 0; }}
.stat .num {{ font-size: 2.9rem; font-weight: 400; letter-spacing: -0.03em; color: {TEXT}; line-height: 1; }}
.stat .unit {{ color: {CYAN}; font-size: 1.6rem; margin-left: 0.1em; }}
.stat .lbl {{ font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; letter-spacing: 0.2em;
  text-transform: uppercase; color: {CYAN}; margin-top: 0.5rem; }}
.stat .sub {{ color: {MUTED}; font-size: 0.86rem; margin-top: 0.25rem; }}
/* KPI tile */
.kpi {{ background: linear-gradient(180deg, {PANEL_HI}, {PANEL}); border: 1px solid {BORDER};
  border-radius: 12px; padding: 0.85rem 1rem; height: 100%; }}
.kpi .k {{ font-size: 0.74rem; color: {MUTED}; }}
.kpi .v {{ font-size: 1.65rem; font-weight: 500; letter-spacing: -0.02em; margin-top: 0.15rem; }}
.kpi .d {{ font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: {FAINT}; margin-top: 0.1rem; }}
.kpi.hl {{ border-color: rgba(0,180,216,0.6); box-shadow: 0 0 0 1px rgba(0,180,216,0.25) inset; }}
/* cards */
.card {{ background: rgba(14,39,71,0.72); border: 1px solid {BORDER}; border-radius: 16px; padding: 1.1rem 1.2rem;
  height: 100%; }}
.card h4 {{ margin: 0.2rem 0 0.4rem 0; font-weight: 500; font-size: 1.05rem; color: {TEXT}; }}
.card p {{ font-size: 0.88rem; color: {MUTED}; margin: 0; }}
.card .n {{ font-family: 'JetBrains Mono', monospace; color: {CYAN}; font-size: 0.72rem; letter-spacing: 0.18em; }}
/* chips */
.chip {{ display: inline-block; padding: 0.12rem 0.6rem; border-radius: 999px; font-size: 0.74rem;
  font-family: 'JetBrains Mono', monospace; border: 1px solid; margin: 0 0.25rem 0.25rem 0; }}
.chips {{ margin: 0.4rem 0 0.2rem 0; }}
/* figure frame: FIG. 01 ............ CAPTION */
.figcap {{ display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem; letter-spacing: 0.2em; text-transform: uppercase; color: {FAINT};
  border-top: 1px solid {BORDER}; padding-top: 0.4rem; margin: 0.2rem 0 1rem 0; }}
/* scale bar (Ri0..Ri5 / severity) */
.scale {{ display: flex; gap: 6px; margin: 0.4rem 0 0.2rem 0; }}
.scale div {{ flex: 1; text-align: center; font-family: 'JetBrains Mono', monospace; font-size: 0.64rem;
  letter-spacing: 0.12em; color: {MUTED}; padding-top: 0.45rem; border-top: 4px solid; }}
/* stepper (pipeline) */
.steps {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin: 0.6rem 0 0.4rem 0; }}
.step {{ border: 1px solid {BORDER}; border-radius: 14px; padding: 0.9rem; background: rgba(14,39,71,0.6); }}
.step .n {{ font-family: 'JetBrains Mono', monospace; color: {CYAN}; font-size: 0.72rem; }}
.step h5 {{ margin: 0.3rem 0 0.3rem 0; font-weight: 500; font-size: 1rem; color: {TEXT}; }}
.step p {{ font-size: 0.8rem; color: {MUTED}; margin: 0; }}
.step.done {{ border-color: rgba(79,209,165,0.55); }}
.step.run {{ border-color: rgba(0,180,216,0.7); }}
@media (max-width: 900px) {{ .steps {{ grid-template-columns: 1fr 1fr; }} .hero h1 {{ font-size: 2.2rem !important; }} }}
/* Streamlit widgets */
[data-testid="stMetric"] {{ background: linear-gradient(180deg, {PANEL_HI}, {PANEL}); border: 1px solid {BORDER};
  border-radius: 12px; padding: 0.8rem 1rem; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED} !important; font-size: 0.78rem !important; }}
[data-testid="stMetricValue"] {{ font-weight: 500; letter-spacing: -0.02em; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ font-size: 0.86rem; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: {TEXT} !important; }}
[data-testid="stExpander"] {{ border: 1px solid {BORDER}; border-radius: 12px; background: rgba(14,39,71,0.45); }}
[data-testid="stDataFrame"], [data-testid="stImage"] img, video {{ border-radius: 12px; }}
.stButton button, .stDownloadButton button {{ border-radius: 999px !important; }}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{ background: {CYAN}; color: {NAVY};
  border: none; font-weight: 500; }}
/* monospace labels must win over the Inter rule above (same specificity, declared later) */
.eyebrow, .eyebrow *, .stat .lbl, .kpi .d, .card .n, .chip, .figcap, .figcap *, .scale div, .step .n, code {{
  font-family: 'JetBrains Mono', ui-monospace, monospace !important; }}
</style>
"""


def apply() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if hasattr(alt, "theme") and hasattr(alt.theme, "register"):   # Altair >= 5.5
        alt.theme.register("subsea", enable=True)(_altair_theme)
    else:
        alt.themes.register("subsea", _altair_theme)
        alt.themes.enable("subsea")


def chart(c, height: int | None = None) -> None:
    """Show an Altair chart with OUR theme (Streamlit's own chart theme would override it)."""
    if height:
        c = c.properties(height=height)
    st.altair_chart(c, use_container_width=True, theme=None)


def _altair_theme():
    axis = {"labelColor": MUTED, "titleColor": MUTED, "gridColor": "rgba(255,255,255,0.07)",
            "domainColor": "rgba(255,255,255,0.18)", "tickColor": "rgba(255,255,255,0.18)",
            "labelFont": "Inter", "titleFont": "Inter", "titleFontWeight": 400, "labelFontSize": 11,
            "titleFontSize": 11}
    return {"config": {
        "background": "transparent", "view": {"stroke": "transparent"},
        "font": "Inter", "axis": axis,
        "legend": {"labelColor": MUTED, "titleColor": MUTED, "labelFont": "Inter", "titleFont": "Inter",
                   "titleFontWeight": 400},
        "title": {"color": TEXT, "font": "Inter", "fontWeight": 500, "fontSize": 13, "anchor": "start"},
        "range": {"category": PALETTE},
        "bar": {"cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2},
        "header": {"labelColor": MUTED, "titleColor": MUTED},
    }}


def scale_for(mapping: dict[str, str]) -> alt.Scale:
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


# ---------------------------------------------------------------- small components
def _e(s) -> str:
    return html.escape(str(s))


def hero(eyebrow: str, title: str, accent: str = "", lede: str = "") -> None:
    st.markdown(f"""<div class="hero"><div class="eyebrow" style="margin-top:0"><b>●</b>{_e(eyebrow)}</div>
<h1>{_e(title)} <span class="accent">{_e(accent)}</span></h1>
<div class="lede">{_e(lede)}</div></div>""", unsafe_allow_html=True)


def eyebrow(num: str, text: str) -> None:
    st.markdown(f'<div class="eyebrow"><b>{_e(num)}</b>{_e(text)}</div>', unsafe_allow_html=True)


def lede(text: str) -> None:
    st.markdown(f'<div class="lede">{_e(text)}</div>', unsafe_allow_html=True)


def stat(col, num: str, unit: str, label: str, sub: str = "") -> None:
    col.markdown(f"""<div class="stat"><span class="num">{_e(num)}</span><span class="unit">{_e(unit)}</span>
<div class="lbl">{_e(label)}</div><div class="sub">{_e(sub)}</div></div>""", unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str]], highlight: int | None = None) -> None:
    """items: (label, value, detail)."""
    cols = st.columns(len(items))
    for k, (col, (lab, val, det)) in enumerate(zip(cols, items)):
        col.markdown(f'<div class="kpi{" hl" if k == highlight else ""}"><div class="k">{_e(lab)}</div>'
                     f'<div class="v">{_e(val)}</div><div class="d">{_e(det)}</div></div>', unsafe_allow_html=True)


def cards(items: list[tuple[str, str, str]]) -> None:
    """items: (number, title, text)."""
    cols = st.columns(len(items))
    for col, (n, t, p) in zip(cols, items):
        col.markdown(f'<div class="card"><div class="n">{_e(n)}</div><h4>{_e(t)}</h4><p>{_e(p)}</p></div>',
                     unsafe_allow_html=True)


def chips(values: dict[str, str], colours: dict[str, str]) -> str:
    return '<div class="chips">' + "".join(
        f'<span class="chip" style="color:{colours.get(k, MUTED)};border-color:{colours.get(k, MUTED)}55">'
        f'{_e(k)} · {_e(v)}</span>' for k, v in values.items()) + "</div>"


def scale_bar(mapping: dict[str, str]) -> None:
    st.markdown('<div class="scale">' + "".join(
        f'<div style="border-top-color:{c}">{_e(k)}</div>' for k, c in mapping.items()) + "</div>",
        unsafe_allow_html=True)


def figcap(num: str, caption: str) -> None:
    st.markdown(f'<div class="figcap"><span>FIG. {_e(num)}</span><span>{_e(caption)}</span></div>',
                unsafe_allow_html=True)


def steps(items: list[tuple[str, str, str, str]]) -> None:
    """items: (number, title, text, state in {'done','run',''})."""
    st.markdown('<div class="steps">' + "".join(
        f'<div class="step {s}"><div class="n">{_e(n)}{"  ✓" if s == "done" else ("  ●" if s == "run" else "")}</div>'
        f'<h5>{_e(t)}</h5><p>{_e(p)}</p></div>' for n, t, p, s in items) + "</div>", unsafe_allow_html=True)
