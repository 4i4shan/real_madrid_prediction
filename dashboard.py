"""
Real Madrid 2026-27 Analytics Dashboard — Premium Dark Theme
Run: streamlit run dashboard.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from math import pi

# ── Brand colours ───────────────────────────────────────────────
RM_BLUE   = "#00529F"
RM_GOLD   = "#FFD700"
BG_DARK   = "#0d1117"
BG_CARD   = "#161b22"
BG_CARD2  = "#1c2128"
BORDER    = "#30363d"
TXT_PRI   = "#e6edf3"
TXT_SEC   = "#8b949e"
GREEN     = "#2ecc71"
RED       = "#e74c3c"
ORANGE    = "#e67e22"

# ── Plotly base template ─────────────────────────────────────────
PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        font=dict(color=TXT_PRI, family="Inter, sans-serif", size=12),
        title=dict(font=dict(size=15, color=TXT_PRI, weight="bold"), x=0.01),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=BORDER, borderwidth=1,
                    font=dict(color=TXT_SEC)),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, tickcolor=TXT_SEC,
                   linecolor=BORDER, showgrid=True),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, tickcolor=TXT_SEC,
                   linecolor=BORDER, showgrid=True),
        colorway=[RM_BLUE, RM_GOLD, GREEN, RED, ORANGE, "#9b59b6", "#1abc9c"],
        margin=dict(l=16, r=16, t=48, b=16),
    )
)

st.set_page_config(
    page_title="Real Madrid Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ───────────────────────────────────────────────────
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
  }}

  /* Hide Streamlit default header bar */
  header[data-testid="stHeader"] {{ display: none !important; }}
  .stAppDeployButton {{ display: none !important; }}

  /* Main background */
  .stApp {{ background-color: {BG_DARK}; color: {TXT_PRI}; }}
  .block-container {{ padding: 1.5rem 2rem 2rem 2rem; max-width: 100%; }}

  /* Sidebar */
  [data-testid="stSidebar"] {{
    background-color: {BG_CARD} !important;
    border-right: 1px solid {BORDER};
  }}
  [data-testid="stSidebar"] * {{ color: {TXT_PRI} !important; }}
  [data-testid="stSidebarNav"] {{ display: none; }}

  /* Radio buttons → pill nav */
  div[role="radiogroup"] label {{
    background: {BG_CARD2};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px 14px;
    margin: 3px 0;
    cursor: pointer;
    transition: all 0.2s;
    display: block;
    font-size: 13px;
    color: {TXT_SEC} !important;
  }}
  div[role="radiogroup"] label:hover {{
    border-color: {RM_GOLD};
    color: {RM_GOLD} !important;
  }}
  div[role="radiogroup"] label[data-selected="true"],
  div[role="radiogroup"] input:checked + div {{
    border-color: {RM_GOLD} !important;
    color: {RM_GOLD} !important;
    background: rgba(255,215,0,0.08) !important;
  }}

  /* Metric cards */
  [data-testid="stMetric"] {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px 20px;
    transition: border-color 0.2s;
  }}
  [data-testid="stMetric"]:hover {{ border-color: {RM_GOLD}; }}
  [data-testid="stMetricLabel"] {{ color: {TXT_SEC} !important; font-size: 12px !important; text-transform: uppercase; letter-spacing: 0.05em; }}
  [data-testid="stMetricValue"] {{ color: {TXT_PRI} !important; font-size: 28px !important; font-weight: 700 !important; }}
  [data-testid="stMetricDelta"] {{ font-size: 12px !important; }}

  /* Dataframe */
  [data-testid="stDataFrame"] {{ border-radius: 10px; overflow: hidden; border: 1px solid {BORDER}; }}
  .stDataFrame {{ background: {BG_CARD}; }}

  /* Headers */
  h1, h2, h3 {{ color: {TXT_PRI} !important; font-weight: 600; }}

  /* Divider */
  hr {{ border-color: {BORDER} !important; }}

  /* Tabs / selectbox / multiselect */
  .stSelectbox > div > div,
  .stMultiSelect > div > div {{
    background: {BG_CARD2} !important;
    border: 1px solid {BORDER} !important;
    color: {TXT_PRI} !important;
    border-radius: 8px !important;
  }}
  .stSlider > div {{ color: {TXT_PRI}; }}

  /* Warning / info boxes */
  .stAlert {{ border-radius: 8px; }}

  /* Hide Plotly modebar (toolbar icons top-right of charts) */
  .modebar, .modebar-container {{ display: none !important; }}

  /* Section header pill */
  .section-pill {{
    display: inline-block;
    background: linear-gradient(90deg, {RM_BLUE}, rgba(0,82,159,0.4));
    border-left: 4px solid {RM_GOLD};
    border-radius: 0 8px 8px 0;
    padding: 6px 18px;
    margin: 8px 0 18px 0;
    font-size: 18px;
    font-weight: 700;
    color: {TXT_PRI};
    letter-spacing: 0.02em;
  }}

  /* KPI card */
  .kpi-card {{
    background: linear-gradient(135deg, {BG_CARD} 60%, rgba(0,82,159,0.15));
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.25s, transform 0.2s;
  }}
  .kpi-card:hover {{ border-color: {RM_GOLD}; transform: translateY(-2px); }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: {TXT_SEC}; margin-bottom: 6px; }}
  .kpi-value {{ font-size: 32px; font-weight: 800; color: {TXT_PRI}; line-height: 1; }}
  .kpi-delta {{ font-size: 12px; margin-top: 6px; }}
  .kpi-pos {{ color: {GREEN}; }}
  .kpi-neg {{ color: {RED}; }}

  /* Grade badge */
  .badge {{
    display: inline-block;
    padding: 3px 11px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.05em;
  }}

  /* Player card */
  .player-card {{
    background: {BG_CARD2};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 14px;
    transition: border-color 0.2s;
  }}
  .player-card:hover {{ border-color: {RM_GOLD}; }}
  .player-rank {{ font-size: 22px; font-weight: 800; color: {RM_GOLD}; min-width: 36px; text-align: center; }}
  .player-info {{ flex: 1; }}
  .player-name {{ font-weight: 600; font-size: 15px; color: {TXT_PRI}; }}
  .player-meta {{ font-size: 12px; color: {TXT_SEC}; margin-top: 2px; }}
  .player-score {{ font-size: 20px; font-weight: 800; color: {RM_BLUE}; }}

  /* Hero banner */
  .hero {{
    background: linear-gradient(135deg, #001f4d 0%, {RM_BLUE} 50%, #003d7a 100%);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    border: 1px solid rgba(255,215,0,0.3);
    display: flex;
    align-items: center;
    gap: 20px;
  }}
  .hero-title {{
    font-size: 28px;
    font-weight: 800;
    color: {TXT_PRI};
    letter-spacing: -0.02em;
    line-height: 1.2;
  }}
  .hero-subtitle {{
    font-size: 13px;
    color: rgba(230,237,243,0.65);
    margin-top: 6px;
  }}
  .hero-badge {{
    background: rgba(255,215,0,0.15);
    border: 1px solid rgba(255,215,0,0.4);
    border-radius: 8px;
    padding: 8px 16px;
    text-align: center;
    min-width: 80px;
  }}
  .hero-badge-val {{ font-size: 22px; font-weight: 800; color: {RM_GOLD}; }}
  .hero-badge-lbl {{ font-size: 10px; color: rgba(255,215,0,0.7); text-transform: uppercase; letter-spacing: 0.06em; }}
</style>
""", unsafe_allow_html=True)


# ── Helper: section header ───────────────────────────────────────
def section(title: str):
    st.markdown(f"<div class='section-pill'>{title}</div>", unsafe_allow_html=True)


# ── Helper: KPI row ──────────────────────────────────────────────
def kpi_row(items: list):
    """items = list of (label, value, delta, delta_positive)"""
    cols = st.columns(len(items))
    for col, (label, value, delta, pos) in zip(cols, items):
        delta_cls = "kpi-pos" if pos else "kpi-neg"
        delta_html = f"<div class='kpi-delta {delta_cls}'>{delta}</div>" if delta else ""
        col.markdown(f"""
        <div class='kpi-card'>
          <div class='kpi-label'>{label}</div>
          <div class='kpi-value'>{value}</div>
          {delta_html}
        </div>""", unsafe_allow_html=True)


# ── Helper: apply plotly theme ───────────────────────────────────
def apply_theme(fig, height=400, title=""):
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
        height=height,
    )
    if title:
        fig.update_layout(title=f"<b>{title}</b>")
    return fig


# ── Sidebar ──────────────────────────────────────────────────────
st.sidebar.markdown(f"""
<div style='text-align:center; padding: 16px 0 8px 0;'>
  <img src='https://upload.wikimedia.org/wikipedia/en/thumb/5/56/Real_Madrid_CF.svg/120px-Real_Madrid_CF.svg.png'
       width='72' style='margin-bottom:8px;'/>
  <div style='font-size:14px; font-weight:700; color:{TXT_PRI};'>Real Madrid CF</div>
  <div style='font-size:11px; color:{TXT_SEC}; margin-top:2px;'>Analytics Dashboard</div>
  <hr style='border-color:{BORDER}; margin:14px 0;'/>
</div>
""", unsafe_allow_html=True)

NAV_ICONS = {
    "Season Overview":       "📊",
    "Player Performance":    "👤",
    "Weakness Analysis":     "🔍",
    "Recruitment Profiles":  "📋",
    "Player Recommendations":"⭐",
    "Scoreline Probabilities":"⚽",
    "Monte Carlo Simulation":"🎲",
}

page = st.sidebar.radio(
    "Navigation",
    list(NAV_ICONS.keys()),
    format_func=lambda x: f"{NAV_ICONS[x]}  {x}",
    label_visibility="collapsed",
)

st.sidebar.markdown(f"""
<hr style='border-color:{BORDER}; margin:16px 0 12px 0;'/>
<div style='font-size:11px; color:{TXT_SEC}; text-align:center; padding-bottom:8px;'>
  Data: FBref · football-data.co.uk<br/>
  Seasons: 2020-21 → 2024-25<br/>
  <span style='color:{RM_GOLD};'>● La Liga · PL · Bundesliga · Serie A</span>
</div>
""", unsafe_allow_html=True)

# ── Data loaders ─────────────────────────────────────────────────
@st.cache_data
def load_rm():
    return pd.read_csv("data/rm_matches.csv", parse_dates=["Date"])

@st.cache_data
def load_players():
    p = "data/rm_player_stats.csv"
    if not os.path.exists(p): return None
    df = pd.read_csv(p)
    return df.loc[:, ~df.columns.duplicated()]

@st.cache_data
def load_mc():
    p = "outputs/monte_carlo_results.csv"
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_fdco():
    return pd.read_csv("data/laliga_fdco.csv", parse_dates=["Date"])

rm   = load_rm()
pdat = load_players()

SEASON_TYPE  = {"2020-21":"📉 Weak","2021-22":"🏆 Title","2022-23":"📉 Weak","2023-24":"🏆 Title","2024-25":"📉 Weak"}
SEASON_ORDER = ["2021-22","2022-23","2023-24","2024-25"]
DISPLAY = {
    "goals_p90":"Goals/90","assists_p90":"Assists/90","shots_p90":"Shots/90","sot_p90":"SoT/90",
    "conversion_sot":"Conversion (G/SoT)","availability_pct":"Availability %","minutes":"Minutes",
    "tackles_won":"Tackles Won","interceptions":"Interceptions","yellow_cards":"Yellow Cards",
    "fouls":"Fouls","plus_minus_90":"+/-90","on_off":"On-Off",
    "save_pct":"Save %","clean_sheet_pct":"Clean Sheet %","ga90":"GA/90",
}

GRADE_COLORS = {"A": "#2ecc71", "B": "#f1c40f", "C": ORANGE, "D": RED}


# ════════════════════════════════════════════════════════════════
# PAGE 1 — Season Overview
# ════════════════════════════════════════════════════════════════
if page == "Season Overview":
    st.markdown(f"""
    <div class='hero'>
      <div style='flex:1;'>
        <div class='hero-title'>⚽ Season Analysis<br/><span style='color:{RM_GOLD};'>2020 – 2025</span></div>
        <div class='hero-subtitle'>La Liga · Goals · xG · Win/Draw/Loss · Points trends</div>
      </div>
    </div>""", unsafe_allow_html=True)

    seasons = rm.groupby("Season").agg(
        Wins=("result",  lambda x: (x=="W").sum()),
        Draws=("result", lambda x: (x=="D").sum()),
        Losses=("result",lambda x: (x=="L").sum()),
        GF=("GF","sum"), GA=("GA","sum"), Points=("points","sum"),
        xG=("xG","sum"), xGA=("xGA","sum"),
    ).reset_index()
    seasons["GD"]   = seasons["GF"] - seasons["GA"]
    seasons["Type"] = seasons["Season"].map(SEASON_TYPE)

    last = seasons.iloc[-1]
    prev = seasons.iloc[-2]
    kpi_row([
        ("Points 2024-25",   str(int(last["Points"])), f"{int(last['Points']-prev['Points']):+d} vs prev", last["Points"] > prev["Points"]),
        ("Goals For",        str(int(last["GF"])),     f"{int(last['GF']-prev['GF']):+d} vs prev",        last["GF"] > prev["GF"]),
        ("Goals Against",    str(int(last["GA"])),     f"{int(last['GA']-prev['GA']):+d} vs prev",        last["GA"] < prev["GA"]),
        ("Goal Difference",  str(int(last["GD"])),     f"xGD {last['xG']-last['xGA']:.0f}",               last["GD"] > 0),
        ("xG / xGA",         f"{last['xG']:.0f} / {last['xGA']:.0f}", None, True),
    ])

    st.markdown("<br/>", unsafe_allow_html=True)
    section("Points per Season")
    bar_colors = [RM_GOLD if isinstance(t,str) and "Title" in t else RED for t in seasons["Type"]]
    fig = go.Figure(go.Bar(
        x=seasons["Season"], y=seasons["Points"], marker_color=bar_colors,
        text=seasons["Points"], textposition="outside",
        marker_line_color="rgba(0,0,0,0)",
    ))
    fig.add_hline(y=80, line_dash="dot", line_color=TXT_SEC, line_width=1,
                  annotation_text="Title bar ~80", annotation_font_color=TXT_SEC)
    apply_theme(fig, 360, "La Liga Points — 🏆 Gold = Title  ·  🔴 Red = Underperformed")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        section("Goals & xG")
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=seasons["Season"], y=seasons["GF"],  name="Goals For",     marker_color=RM_BLUE))
        fig2.add_trace(go.Bar(x=seasons["Season"], y=seasons["xG"],  name="xG",            marker_color="#5b9bd5", opacity=0.7))
        fig2.add_trace(go.Bar(x=seasons["Season"], y=seasons["GA"],  name="Goals Against", marker_color=RM_GOLD))
        fig2.add_trace(go.Bar(x=seasons["Season"], y=seasons["xGA"], name="xGA",           marker_color="#ffc000", opacity=0.7))
        apply_theme(fig2.update_layout(barmode="group"), 320)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        section("Result Distribution")
        fig3 = go.Figure()
        for val, color, name in [("Wins",GREEN,"Wins"),("Draws",ORANGE,"Draws"),("Losses",RED,"Losses")]:
            fig3.add_trace(go.Bar(x=seasons["Season"], y=seasons[val], name=name, marker_color=color))
        apply_theme(fig3.update_layout(barmode="stack"), 320)
        st.plotly_chart(fig3, use_container_width=True)

    section("Title vs Weak Season Averages")
    title_avg = seasons[seasons["Type"].str.contains("Title",na=False)][["GF","GA","Points","xG","xGA"]].mean()
    weak_avg  = seasons[seasons["Type"].str.contains("Weak",na=False)][["GF","GA","Points","xG","xGA"]].mean()
    comp = pd.DataFrame({"🏆 Title Seasons Avg": title_avg, "📉 Weak Seasons Avg": weak_avg}).T
    st.dataframe(comp.style.format("{:.1f}").background_gradient(cmap="Blues", axis=1), use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 2 — Player Performance
# ════════════════════════════════════════════════════════════════
elif page == "Player Performance":
    st.markdown(f"""
    <div class='hero'>
      <div style='flex:1;'>
        <div class='hero-title'>👤 Player Performance<br/><span style='color:{RM_GOLD};'>4-Season Deep Dive</span></div>
        <div class='hero-subtitle'>Individual stats · Injury map · Impact vs availability · Season trends</div>
      </div>
    </div>""", unsafe_allow_html=True)

    if pdat is None:
        st.warning("Run `python run_pipeline.py` to generate player data first.")
        st.stop()

    with st.container():
        col1, col2, col3 = st.columns(3)
        pos_filter    = col1.multiselect("Position", ["FWD","MID","DEF","GK"], default=["FWD","MID","DEF","GK"])
        season_filter = col2.multiselect("Season",   SEASON_ORDER,             default=SEASON_ORDER)
        min_min       = col3.slider("Min Minutes", 0, 3500, 500, 100)

    sub = pdat[
        pdat["pos_group"].isin(pos_filter) &
        pdat["season_label"].isin(season_filter) &
        (pdat["minutes"] >= min_min)
    ].copy()
    sub = sub.loc[:, ~sub.columns.duplicated()]
    sub["season_type"] = sub["season_label"].map(SEASON_TYPE)

    section("Player Rankings")
    metric_sel = st.selectbox("Rank by metric", list(DISPLAY.keys()), index=0,
                               format_func=lambda x: DISPLAY[x])
    if metric_sel in sub.columns:
        base_cols = ["player","pos_group","season_label","season_type","minutes",
                     "goals","assists","availability_pct","plus_minus_90"]
        show_cols = list(dict.fromkeys(base_cols + [metric_sel]))
        top = (sub[show_cols].dropna(subset=[metric_sel])
               .sort_values(metric_sel, ascending=False).head(20)
               .rename(columns=DISPLAY).reset_index(drop=True))
        top.index += 1
        st.dataframe(
            top.style
               .background_gradient(subset=[DISPLAY[metric_sel]], cmap="Blues")
               .format({DISPLAY["minutes"]:"{:.0f}", DISPLAY["goals_p90"]:"{:.3f}",
                        DISPLAY["availability_pct"]:"{:.1f}", DISPLAY["plus_minus_90"]:"{:.2f}"}),
            use_container_width=True,
        )

    section("Injury Map — Availability % by Player & Season")
    avail_data = pdat[pdat["pos_group"].isin(pos_filter)].copy()
    pivot = avail_data.pivot_table(index="player", columns="season_label", values="availability_pct", aggfunc="mean")
    pivot = pivot.dropna(thresh=2)
    pivot = pivot.loc[pivot.index.intersection(pivot.mean(axis=1).sort_values(ascending=False).index)].head(24)
    pivot = pivot.reindex(columns=[c for c in SEASON_ORDER if c in pivot.columns])
    fig_heat = px.imshow(pivot, text_auto=".0f", color_continuous_scale="RdYlGn",
                          range_color=[0,100], aspect="auto",
                          labels={"color":"Availability %", "x":"Season", "y":"Player"})
    apply_theme(fig_heat, 520, "Player Availability % — 🟢 Fit  ·  🔴 Injury-prone")
    st.plotly_chart(fig_heat, use_container_width=True)

    section("+/-90 Impact vs Availability")
    if "plus_minus_90" in sub.columns and "availability_pct" in sub.columns:
        sub2 = sub.dropna(subset=["plus_minus_90","availability_pct"])
        fig_sc = px.scatter(
            sub2, x="availability_pct", y="plus_minus_90",
            size="minutes", color="season_type", text="player",
            hover_data=["player","pos_group","goals","assists"],
            color_discrete_map={"🏆 Title": RM_GOLD, "📉 Weak": RED},
            labels={"availability_pct":"Availability %","plus_minus_90":"+/- per 90"}, size_max=38,
        )
        fig_sc.update_traces(textposition="top center", textfont_size=8, textfont_color=TXT_SEC)
        fig_sc.add_hline(y=0, line_dash="dash", line_color=BORDER)
        fig_sc.add_vline(x=50, line_dash="dot",  line_color=BORDER)
        apply_theme(fig_sc, 440, "Bubble = Minutes Played")
        st.plotly_chart(fig_sc, use_container_width=True)

    section("Individual Player Trend")
    all_p = sorted(pdat["player"].dropna().unique())
    sel_player = st.selectbox("Select player", all_p)
    prow = pdat[pdat["player"]==sel_player].sort_values("season_label")
    if not prow.empty:
        trend_metrics = [m for m in ["goals_p90","assists_p90","availability_pct","plus_minus_90","tackles_won","shots_p90"] if m in prow.columns]
        colors_line = [RM_GOLD, RM_BLUE, GREEN, RED, ORANGE, "#9b59b6"]
        fig_trend = go.Figure()
        for i, m in enumerate(trend_metrics):
            fig_trend.add_trace(go.Scatter(
                x=prow["season_label"], y=prow[m].fillna(0), mode="lines+markers",
                name=DISPLAY.get(m, m), line=dict(width=2.5, color=colors_line[i%6]),
                marker=dict(size=8, color=colors_line[i%6]),
            ))
        for s, t in SEASON_TYPE.items():
            if s in prow["season_label"].values:
                clr = "rgba(255,215,0,0.07)" if "Title" in t else "rgba(231,76,60,0.06)"
                fig_trend.add_vrect(x0=s, x1=s, fillcolor=clr, layer="below", line_width=0)
        apply_theme(fig_trend, 400, f"{sel_player} — Season-by-Season Metrics")
        st.plotly_chart(fig_trend, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 3 — Weakness Analysis
# ════════════════════════════════════════════════════════════════
elif page == "Weakness Analysis":
    st.markdown(f"""
    <div class='hero'>
      <div style='flex:1;'>
        <div class='hero-title'>🔍 Weakness Analysis<br/><span style='color:{RM_GOLD};'>Title vs Weak Seasons</span></div>
        <div class='hero-subtitle'>Metric gaps by position · 2021-22 & 2023-24 vs 2022-23 & 2024-25</div>
      </div>
    </div>""", unsafe_allow_html=True)

    if pdat is None:
        st.warning("Run `python run_pipeline.py` first.")
        st.stop()

    pos_sel = st.radio("Position group", ["FWD","MID","DEF","GK"], horizontal=True)
    metric_groups = {
        "FWD": ["goals_p90","assists_p90","shots_p90","sot_p90","conversion_sot","availability_pct","plus_minus_90"],
        "MID": ["goals_p90","assists_p90","tackles_won","interceptions","plus_minus_90","availability_pct","fouls"],
        "DEF": ["tackles_won","interceptions","plus_minus_90","availability_pct","fouls","yellow_cards"],
        "GK":  ["save_pct","clean_sheet_pct","ga90","availability_pct","plus_minus_90"],
    }
    metrics   = [m for m in metric_groups[pos_sel] if m in pdat.columns]
    title_df  = pdat[(pdat["outcome"]=="title") & (pdat["pos_group"]==pos_sel)]
    weak_df   = pdat[(pdat["outcome"]=="weak")  & (pdat["pos_group"]==pos_sel)]

    rows = []
    for m in metrics:
        t = title_df[m].dropna(); w = weak_df[m].dropna()
        if t.empty or w.empty: continue
        gap = t.mean() - w.mean()
        gap_pct = (gap / abs(t.mean()) * 100) if t.mean() else 0
        rows.append({"Metric":DISPLAY.get(m,m),"Title Avg":round(t.mean(),3),
                     "Weak Avg":round(w.mean(),3),"Gap":round(gap,3),"Gap %":round(gap_pct,1)})
    gap_df = pd.DataFrame(rows).sort_values("Gap %", ascending=False)

    col1, col2 = st.columns([1,1])
    with col1:
        section("Gap Table")
        def color_gap(val):
            if isinstance(val, float):
                return f"color:{GREEN};font-weight:600" if val>5 else (f"color:{RED};font-weight:600" if val<-5 else "")
            return ""
        st.dataframe(gap_df.style
                     .map(color_gap, subset=["Gap %"])
                     .format({"Title Avg":"{:.3f}","Weak Avg":"{:.3f}","Gap":"{:+.3f}","Gap %":"{:+.1f}%"}),
                     use_container_width=True)
    with col2:
        section("Gap Waterfall")
        bar_colors = [GREEN if g>0 else RED for g in gap_df["Gap"]]
        fig_gap = go.Figure(go.Bar(
            y=gap_df["Metric"], x=gap_df["Gap"], orientation="h",
            marker_color=bar_colors, marker_line_color="rgba(0,0,0,0)",
            text=[f"{g:+.3f}" for g in gap_df["Gap"]], textposition="outside",
            textfont=dict(color=TXT_PRI, size=11),
        ))
        fig_gap.add_vline(x=0, line_color=BORDER, line_width=1)
        apply_theme(fig_gap, 360, f"{pos_sel} — Metric Gap (Title − Weak)")
        st.plotly_chart(fig_gap, use_container_width=True)

    section("Side-by-Side Comparison")
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Bar(x=gap_df["Metric"], y=gap_df["Title Avg"], name="🏆 Title Seasons",
                               marker_color=RM_GOLD, text=gap_df["Title Avg"].round(2), textposition="outside"))
    fig_comp.add_trace(go.Bar(x=gap_df["Metric"], y=gap_df["Weak Avg"], name="📉 Weak Seasons",
                               marker_color=RM_BLUE, opacity=0.8, text=gap_df["Weak Avg"].round(2), textposition="outside"))
    for _, row in gap_df.iterrows():
        pct = row["Gap %"]
        fig_comp.add_annotation(
            x=row["Metric"], y=max(row["Title Avg"],row["Weak Avg"])*1.08,
            text=f"{pct:+.0f}%", showarrow=False,
            font=dict(size=10, color=GREEN if pct>0 else RED),
        )
    apply_theme(fig_comp.update_layout(barmode="group", xaxis_tickangle=-25), 420)
    st.plotly_chart(fig_comp, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 4 — Recruitment Profiles
# ════════════════════════════════════════════════════════════════
elif page == "Recruitment Profiles":
    st.markdown(f"""
    <div class='hero'>
      <div style='flex:1;'>
        <div class='hero-title'>📋 Recruitment Profiles<br/><span style='color:{RM_GOLD};'>What Does RM Need?</span></div>
        <div class='hero-subtitle'>Benchmarks from title seasons · Current squad graded A → D</div>
      </div>
    </div>""", unsafe_allow_html=True)

    if pdat is None:
        st.warning("Run `python run_pipeline.py` first.")
        st.stop()

    from player_profiler import build_profiles, generate_text_brief

    profiles = build_profiles(pdat)
    pos_sel  = st.radio("Position", list(profiles.keys()), horizontal=True)
    metrics  = profiles[pos_sel]

    section(f"{pos_sel} Scorecard")
    cols = st.columns(min(len(metrics), 4))
    for i, (m, v) in enumerate(metrics.items()):
        col  = cols[i % 4]
        clr  = GRADE_COLORS[v["grade"]]
        delta = v["current"] - v["benchmark"]
        dclr = GREEN if (delta >= 0) == v["higher_is_better"] else RED
        col.markdown(f"""
        <div class='kpi-card' style='border-color:{clr}33;'>
          <div class='kpi-label'>{v["label"]}</div>
          <div class='kpi-value' style='font-size:24px;'>{v['current']:.3f}</div>
          <div style='font-size:11px; color:{TXT_SEC}; margin:4px 0;'>Benchmark: {v['benchmark']:.3f}</div>
          <div style='font-size:12px; color:{dclr}; font-weight:600;'>{delta:+.3f}</div>
          <div style='margin-top:8px;'>
            <span class='badge' style='background:{clr}22; color:{clr}; border:1px solid {clr}44;'>Grade {v["grade"]}</span>
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    labels = [v["label"] for v in metrics.values()]
    bench  = [v["benchmark"] for v in metrics.values()]
    curr   = [v["current"]   for v in metrics.values()]

    with col1:
        section("Benchmark vs Current")
        fig_b = go.Figure()
        fig_b.add_trace(go.Bar(x=labels, y=bench, name="🏆 Benchmark", marker_color=RM_GOLD))
        fig_b.add_trace(go.Bar(x=labels, y=curr,  name="2024-25 Squad", marker_color=RM_BLUE, opacity=0.85))
        apply_theme(fig_b.update_layout(barmode="group", xaxis_tickangle=-25), 360)
        st.plotly_chart(fig_b, use_container_width=True)

    with col2:
        section("Radar — Squad vs Benchmark")
        N = len(labels)
        if N >= 3:
            all_v = bench + curr
            def norm_list(lst):
                mn, mx = min(all_v), max(all_v)
                return [(x-mn)/(mx-mn+1e-9) for x in lst]
            b_n = norm_list(bench) + norm_list(bench)[:1]
            c_n = norm_list(curr)  + norm_list(curr)[:1]
            theta = labels + [labels[0]]
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(r=b_n, theta=theta, fill="toself", name="Benchmark",
                                             line=dict(color=RM_GOLD, width=2.5),
                                             fillcolor="rgba(255,215,0,0.12)"))
            fig_r.add_trace(go.Scatterpolar(r=c_n, theta=theta, fill="toself", name="Current Squad",
                                             line=dict(color=RM_BLUE, width=2.5),
                                             fillcolor="rgba(0,82,159,0.12)"))
            fig_r.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                                 polar=dict(radialaxis=dict(visible=False, range=[0,1]),
                                            bgcolor=BG_CARD2,
                                            angularaxis=dict(color=TXT_SEC)),
                                 height=360)
            st.plotly_chart(fig_r, use_container_width=True)

    st.divider()
    section("Full Recruitment Brief")
    brief = generate_text_brief(profiles)
    st.markdown(f"""
    <div style='background:{BG_CARD2}; border:1px solid {BORDER}; border-radius:12px;
                padding:20px 24px; font-family:monospace; font-size:12px; color:{TXT_PRI};
                white-space:pre-wrap; overflow-x:auto; line-height:1.7;'>{brief}</div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# PAGE 5 — Player Recommendations
# ════════════════════════════════════════════════════════════════
elif page == "Player Recommendations":
    st.markdown(f"""
    <div class='hero'>
      <div style='flex:1;'>
        <div class='hero-title'>⭐ Player Recommendations<br/><span style='color:{RM_GOLD};'>4 Leagues · 1,281 Players</span></div>
        <div class='hero-subtitle'>Scored vs RM title benchmarks · La Liga · Premier League · Bundesliga · Serie A</div>
      </div>
    </div>""", unsafe_allow_html=True)

    if pdat is None:
        st.warning("Run `python run_pipeline.py` first.")
        st.stop()

    from player_profiler import build_profiles
    from player_recommender import load_full_league, score_players, POSITION_METRICS, LEAGUE_FLAGS

    @st.cache_data
    def get_recommendations():
        profiles    = build_profiles(pdat)
        all_players = load_full_league()
        results     = score_players(all_players, profiles, top_n=20)
        return results, all_players, profiles

    with st.spinner("Scoring 1,281 players across 4 leagues…"):
        rec_results, all_players, profiles = get_recommendations()

    col_pos, col_league = st.columns([1, 2])
    with col_pos:
        pos_sel = st.radio("Position to fill", list(rec_results.keys()), horizontal=True)
    all_leagues = sorted(all_players["league_name"].dropna().unique().tolist())
    with col_league:
        league_filter = st.multiselect(
            "League filter", all_leagues, default=all_leagues,
            format_func=lambda x: f"{LEAGUE_FLAGS.get(x,'')} {x}",
        )

    df_rec = rec_results[pos_sel].copy()
    if "league_name" in df_rec.columns and league_filter:
        df_rec = df_rec[df_rec["league_name"].isin(league_filter)].reset_index(drop=True)
        df_rec.index += 1

    if df_rec.empty:
        st.warning("No candidates found.")
        st.stop()

    if "league_name" in df_rec.columns:
        df_rec["League"] = df_rec["league_name"].map(
            lambda x: f"{LEAGUE_FLAGS.get(x,'')} {x}" if isinstance(x,str) else x)

    metric_defs = POSITION_METRICS[pos_sel]

    # ── Player cards (top 5) ────────────────────────────────────
    section(f"Top {pos_sel} Candidates")
    for i, (_, row) in enumerate(df_rec.head(5).iterrows()):
        score_bar = int(row["composite_score"] * 100)
        bar_color = RM_GOLD if i == 0 else RM_BLUE
        league_badge = row.get("League", "")
        age_str = f"Age {int(row['age'])}" if pd.notna(row.get("age")) else ""
        min_str = f"{int(row['minutes'])} min" if pd.notna(row.get("minutes")) else ""
        st.markdown(f"""
        <div class='player-card'>
          <div class='player-rank'>{'🥇' if i==0 else i+1}</div>
          <div class='player-info'>
            <div class='player-name'>{row['player']}</div>
            <div class='player-meta'>{row['team']} · {league_badge} · {age_str} · {min_str}</div>
          </div>
          <div style='text-align:right;'>
            <div class='player-score' style='color:{bar_color};'>{row["composite_score"]:.3f}</div>
            <div style='width:80px;height:6px;background:{BORDER};border-radius:3px;margin-top:6px;'>
              <div style='width:{score_bar}%;height:6px;background:{bar_color};border-radius:3px;'></div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

    # ── Full table ──────────────────────────────────────────────
    with st.expander("📄 Show full candidate table"):
        display_rename = {c: lbl for c, _, _, lbl in metric_defs if c in df_rec.columns}
        display_cols = (["player","team","League"] if "League" in df_rec.columns else ["player","team"]) + \
                       ["age","minutes","composite_score"] + \
                       [c for c,_,_,_ in metric_defs if c in df_rec.columns]
        display_cols = list(dict.fromkeys([c for c in display_cols if c in df_rec.columns]))
        styled = (df_rec[display_cols]
                  .rename(columns={**display_rename, "composite_score":"Score"})
                  .style.format({"Score":"{:.3f}","minutes":"{:.0f}","age":"{:.0f}",
                                  **{lbl:"{:.3f}" for lbl in display_rename.values()}})
                  .background_gradient(subset=["Score"], cmap="YlGn"))
        st.dataframe(styled, use_container_width=True)

    # ── Score bar ───────────────────────────────────────────────
    section("Composite Score Ranking")
    fig_bar = go.Figure(go.Bar(
        x=df_rec["composite_score"], y=df_rec["player"], orientation="h",
        marker=dict(color=df_rec["composite_score"], colorscale=[[0,"#1a3a5c"],[0.5,RM_BLUE],[1,RM_GOLD]],
                    line_color="rgba(0,0,0,0)"),
        text=[f"  {row.get('team','')} · {LEAGUE_FLAGS.get(row.get('league_name',''),'')}"
              for _,row in df_rec.iterrows()],
        textposition="outside", textfont=dict(color=TXT_SEC, size=10),
    ))
    apply_theme(fig_bar.update_layout(yaxis={"categoryorder":"total ascending"}),
                max(380, len(df_rec)*32), f"Best {pos_sel} Fits for Real Madrid")
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── Benchmark lines ─────────────────────────────────────────
    gap_metrics = [(c,lbl) for c,_,_,lbl in metric_defs
                   if c in df_rec.columns and c not in ("availability_pct","fouls","yellow_cards")][:5]
    if gap_metrics and pos_sel in profiles:
        section("Top-6 vs Title Benchmark")
        bench_vals = [profiles[pos_sel].get(c,{}).get("benchmark", np.nan) for c,_ in gap_metrics]
        labels_bm  = [lbl for _,lbl in gap_metrics]
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(x=labels_bm, y=bench_vals, name="RM Benchmark",
                                  marker_color=RM_GOLD, opacity=0.35))
        p_colors = ["#e74c3c","#3498db","#2ecc71","#9b59b6","#e67e22","#1abc9c"]
        for i, (_,row) in enumerate(df_rec.head(6).iterrows()):
            fig_cmp.add_trace(go.Scatter(
                x=labels_bm, y=[row.get(c,np.nan) for c,_ in gap_metrics],
                mode="lines+markers",
                name=f"{row['player'].split()[-1]} ({row.get('team','')[:3]})",
                line=dict(color=p_colors[i%6], width=2.5),
                marker=dict(size=9, color=p_colors[i%6]),
            ))
        apply_theme(fig_cmp.update_layout(barmode="overlay", xaxis_tickangle=-20), 420)
        st.plotly_chart(fig_cmp, use_container_width=True)

    # ── Deep-dive radar ─────────────────────────────────────────
    section("Player Deep-Dive")
    sel_player = st.selectbox("Select candidate", df_rec["player"].tolist())
    p_row = df_rec[df_rec["player"]==sel_player].iloc[0]
    col1, col2 = st.columns(2)

    with col1:
        league_txt = p_row.get("League", "")
        age_txt    = f"Age {int(p_row['age'])}" if pd.notna(p_row.get("age")) else ""
        st.markdown(f"""
        <div style='background:{BG_CARD2}; border:1px solid {BORDER}; border-radius:14px; padding:20px 24px; margin-bottom:12px;'>
          <div style='font-size:22px; font-weight:800; color:{TXT_PRI};'>{sel_player}</div>
          <div style='font-size:14px; color:{TXT_SEC}; margin:4px 0 16px 0;'>{p_row["team"]} · {league_txt} · {age_txt}</div>
          <div style='display:grid; grid-template-columns:1fr 1fr; gap:12px;'>
            <div><div style='font-size:11px; color:{TXT_SEC}; text-transform:uppercase;'>Minutes</div>
                 <div style='font-size:20px; font-weight:700; color:{TXT_PRI};'>{int(p_row.get("minutes",0))}</div></div>
            <div><div style='font-size:11px; color:{TXT_SEC}; text-transform:uppercase;'>Score</div>
                 <div style='font-size:20px; font-weight:700; color:{RM_GOLD};'>{p_row["composite_score"]:.3f}</div></div>
          </div>
        </div>""", unsafe_allow_html=True)
        sub_met = [(c,lbl) for c,_,_,lbl in metric_defs if c in df_rec.columns and c != "composite_score"][:6]
        for c, lbl in sub_met:
            val = p_row.get(c, np.nan)
            bench = profiles.get(pos_sel, {}).get(c, {}).get("benchmark", np.nan)
            if pd.notna(val) and pd.notna(bench):
                pct = min(val / (bench + 1e-9), 1.5)
                bar_w = min(int(pct * 60), 90)
                bar_clr = GREEN if pct >= 1.0 else (ORANGE if pct >= 0.75 else RED)
                st.markdown(f"""
                <div style='margin-bottom:10px;'>
                  <div style='display:flex; justify-content:space-between; font-size:12px; color:{TXT_SEC};'>
                    <span>{lbl}</span><span style='color:{TXT_PRI}; font-weight:600;'>{val:.3f} <span style='color:{TXT_SEC};font-weight:400;'>/ {bench:.3f}</span></span>
                  </div>
                  <div style='height:5px; background:{BORDER}; border-radius:3px; margin-top:4px;'>
                    <div style='width:{bar_w}%; height:5px; background:{bar_clr}; border-radius:3px;'></div>
                  </div>
                </div>""", unsafe_allow_html=True)

    with col2:
        radar_metrics = [(c,lbl) for c,_,_,lbl in metric_defs if c in df_rec.columns][:6]
        if len(radar_metrics) >= 3 and pos_sel in profiles:
            all_pos = all_players[all_players["pos_group"]==pos_sel]
            def norm_val(col, val):
                mn = all_pos[col].min(); mx = all_pos[col].max()
                return float(np.clip((val-mn)/(mx-mn+1e-9),0,1)) if mx > mn else 0.5
            r_labels = [lbl for _,lbl in radar_metrics]
            bench_r  = [norm_val(c, profiles[pos_sel].get(c,{}).get("benchmark",0)) for c,_ in radar_metrics]
            player_r = [norm_val(c, p_row.get(c,0) or 0) for c,_ in radar_metrics]
            bench_r  += bench_r[:1]; player_r += player_r[:1]
            theta = r_labels + [r_labels[0]]
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(r=bench_r, theta=theta, fill="toself", name="RM Benchmark",
                                             line=dict(color=RM_GOLD, width=2.5), fillcolor="rgba(255,215,0,0.1)"))
            fig_r.add_trace(go.Scatterpolar(r=player_r, theta=theta, fill="toself",
                                             name=sel_player.split()[-1],
                                             line=dict(color=RM_BLUE, width=2.5), fillcolor="rgba(0,82,159,0.15)"))
            fig_r.update_layout(**PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                                 polar=dict(radialaxis=dict(visible=False, range=[0,1]),
                                            bgcolor=BG_CARD2,
                                            angularaxis=dict(color=TXT_SEC, gridcolor=BORDER)),
                                 height=400)
            fig_r.update_layout(title=f"<b>{sel_player} vs RM Benchmark</b>")
            st.plotly_chart(fig_r, use_container_width=True)

    # ── Availability scatter ────────────────────────────────────
    section("Availability & Injury Risk")
    avail_cols = [c for c in ["player","team","minutes","availability_pct","plus_minus_90","composite_score"] if c in df_rec.columns]
    avail_df = df_rec[avail_cols].copy()
    if "availability_pct" in avail_df.columns and "plus_minus_90" in avail_df.columns:
        fig_av = px.scatter(avail_df, x="availability_pct", y="plus_minus_90",
                             size="minutes", text="player", color="composite_score",
                             color_continuous_scale=[[0,RED],[0.5,RM_GOLD],[1,GREEN]],
                             labels={"availability_pct":"Availability %","plus_minus_90":"+/- per 90","composite_score":"Score"},
                             size_max=42)
        fig_av.update_traces(textposition="top center", textfont_size=9, textfont_color=TXT_SEC)
        fig_av.add_hline(y=0, line_dash="dash", line_color=BORDER, opacity=0.6)
        apply_theme(fig_av, 420, f"{pos_sel} — Availability vs Impact (bubble = minutes)")
        st.plotly_chart(fig_av, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 6 — Scoreline Probabilities
# ════════════════════════════════════════════════════════════════
elif page == "Scoreline Probabilities":
    st.markdown(f"""
    <div class='hero'>
      <div style='flex:1;'>
        <div class='hero-title'>⚽ Scoreline Probabilities<br/><span style='color:{RM_GOLD};'>Poisson Goal Model</span></div>
        <div class='hero-subtitle'>Attack vs defence strengths · Expected goals · Match probability matrix</div>
      </div>
    </div>""", unsafe_allow_html=True)

    from models import PoissonGoalModel
    fdco = load_fdco()
    poisson_model = PoissonGoalModel().fit(fdco)
    teams = sorted(set(fdco["HomeTeam"].dropna()) | set(fdco["AwayTeam"].dropna()))

    col1, col2 = st.columns(2)
    with col1:
        home_team = st.selectbox("🏠 Home Team", teams,
                                  index=teams.index("Real Madrid") if "Real Madrid" in teams else 0)
    with col2:
        away_team = st.selectbox("✈️ Away Team", [t for t in teams if t != home_team], index=0)

    res = poisson_model.scoreline_probs(home_team, away_team)
    kpi_row([
        (f"{home_team} Win", f"{res['p_win']*100:.1f}%",  None, True),
        ("Draw",             f"{res['p_draw']*100:.1f}%", None, True),
        (f"{away_team} Win", f"{res['p_loss']*100:.1f}%", None, True),
    ])
    st.markdown(f"<div style='text-align:center; margin:12px 0; color:{TXT_SEC}; font-size:14px;'>"
                f"Expected goals: <b style='color:{RM_GOLD};'>{home_team} {res['mu_home']:.2f}</b>"
                f" &nbsp;—&nbsp; <b style='color:{RM_BLUE};'>{away_team} {res['mu_away']:.2f}</b></div>",
                unsafe_allow_html=True)

    section("Scoreline Probability Matrix")
    mat = pd.DataFrame(res["matrix"]*100,
                        index=[f"{home_team[:3]} {i}" for i in range(7)],
                        columns=[f"{away_team[:3]} {j}" for j in range(7)])
    fig = px.imshow(mat, text_auto=".1f", color_continuous_scale="Blues", aspect="auto",
                    labels={"color":"Prob %", "x":f"{away_team} Goals", "y":f"{home_team} Goals"})
    apply_theme(fig, 480, f"Scoreline Matrix — {home_team} vs {away_team} (%)")
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 7 — Monte Carlo
# ════════════════════════════════════════════════════════════════
elif page == "Monte Carlo Simulation":
    st.markdown(f"""
    <div class='hero'>
      <div style='flex:1;'>
        <div class='hero-title'>🎲 Monte Carlo Simulation<br/><span style='color:{RM_GOLD};'>10,000 Season Runs</span></div>
        <div class='hero-subtitle'>Poisson-based full season simulation · Title race · Points distribution</div>
      </div>
    </div>""", unsafe_allow_html=True)

    mc = load_mc()
    if mc is None:
        st.warning("Run `python run_pipeline.py` first.")
        st.stop()

    total = len(mc)
    title_pct = (mc["rm_position"]==1).sum()/total*100
    top2_pct  = (mc["rm_position"]<=2).sum()/total*100
    top4_pct  = (mc["rm_position"]<=4).sum()/total*100
    avg_pts   = mc["rm_points"].mean()

    kpi_row([
        ("Title Probability",    f"{title_pct:.1f}%",  f"Top-2: {top2_pct:.1f}%", title_pct > 15),
        ("Top-4 Probability",    f"{top4_pct:.1f}%",   None, top4_pct > 50),
        ("Avg Projected Points", f"{avg_pts:.0f}",     f"Median: {mc['rm_points'].median():.0f}", avg_pts > 75),
        ("Points Range (10-90%)",f"{mc['rm_points'].quantile(.1):.0f} – {mc['rm_points'].quantile(.9):.0f}", None, True),
    ])

    st.markdown("<br/>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        section("Points Distribution")
        fig1 = px.histogram(mc, x="rm_points", nbins=35, color_discrete_sequence=[RM_BLUE])
        fig1.add_vline(x=avg_pts, line_dash="dash", line_color=RM_GOLD,
                        annotation_text=f"Mean {avg_pts:.0f}", annotation_font_color=RM_GOLD)
        fig1.add_vline(x=80, line_dash="dot", line_color=RED, line_width=1,
                        annotation_text="~Title bar", annotation_font_color=RED)
        apply_theme(fig1, 360)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        section("Finish Position Distribution")
        pos_dist = mc["rm_position"].value_counts(normalize=True).sort_index()*100
        pos_dist = pos_dist.reindex(range(1,21), fill_value=0)
        p_colors = [RM_GOLD if i==1 else RM_BLUE if i<=4 else BG_CARD2 for i in pos_dist.index]
        fig2 = go.Figure(go.Bar(x=pos_dist.index, y=pos_dist.values, marker_color=p_colors,
                                 marker_line_color="rgba(0,0,0,0)"))
        apply_theme(fig2.update_layout(xaxis_title="Finish Position", yaxis_title="% of Simulations"), 360)
        st.plotly_chart(fig2, use_container_width=True)

    section("Title Race — Who Wins Most Often?")
    champ = mc["champion"].value_counts().head(8).reset_index()
    champ.columns = ["Team","Count"]
    champ["pct"] = (champ["Count"]/total*100).round(1)
    fig3 = px.bar(champ, x="Count", y="Team", orientation="h",
                   text=champ["pct"].map(lambda x: f"{x:.1f}%"),
                   color="Count", color_continuous_scale=[[0, BG_CARD2],[0.4, RM_BLUE],[1, RM_GOLD]])
    fig3.update_traces(textposition="outside", textfont_color=TXT_PRI)
    apply_theme(fig3.update_layout(yaxis={"categoryorder":"total ascending"},
                                    coloraxis_showscale=False), 380)
    st.plotly_chart(fig3, use_container_width=True)

    section("Points Distribution by Finish Bucket")
    mc["bucket"] = mc["rm_position"].apply(
        lambda p: "🥇 Champion" if p==1 else ("🥈 Top 2" if p<=2 else ("🏆 Top 4" if p<=4 else "5th+")))
    fig4 = px.violin(mc, x="bucket", y="rm_points", color="bucket", box=True,
                      color_discrete_map={"🥇 Champion":RM_GOLD,"🥈 Top 2":GREEN,"🏆 Top 4":RM_BLUE,"5th+":TXT_SEC},
                      category_orders={"bucket":["🥇 Champion","🥈 Top 2","🏆 Top 4","5th+"]})
    apply_theme(fig4.update_layout(showlegend=False), 380)
    st.plotly_chart(fig4, use_container_width=True)
