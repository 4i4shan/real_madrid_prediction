"""
EDA: season-level charts for Real Madrid 2020-21 → 2024-25.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid", palette="deep")

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "eda")
os.makedirs(OUT_DIR, exist_ok=True)

RM_BLUE = "#00529F"; RM_GOLD = "#FFD700"


def season_summary(rm: pd.DataFrame) -> pd.DataFrame:
    s = (rm.groupby("Season").agg(
            Matches=("result", "count"),
            Wins=("result",  lambda x: (x == "W").sum()),
            Draws=("result", lambda x: (x == "D").sum()),
            Losses=("result",lambda x: (x == "L").sum()),
            GF=("GF", "sum"), GA=("GA", "sum"),
            Points=("points", "sum"),
            xG=("xG", "sum"), xGA=("xGA", "sum"),
         ).reset_index())
    s["GD"] = s["GF"] - s["GA"]
    s["xGD"] = s["xG"] - s["xGA"]
    return s


def _save(name):
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_points_trend(s):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(s["Season"], s["Points"], marker="o", lw=2.5, color=RM_BLUE)
    ax.fill_between(s["Season"], s["Points"], alpha=0.12, color=RM_BLUE)
    for _, r in s.iterrows():
        ax.annotate(f'{int(r["Points"])}', (r["Season"], r["Points"]),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontsize=11, fontweight="bold")
    ax.axhline(80, color="red", ls="--", alpha=0.5, label="Title bar ~80 pts")
    ax.set_title("Real Madrid — La Liga Points per Season", fontsize=14, fontweight="bold")
    ax.set_xlabel("Season"); ax.set_ylabel("Points"); ax.legend()
    plt.tight_layout(); _save("points_trend.png")


def plot_goals_xg(s):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(s)); w = 0.2
    ax.bar(x - 1.5*w, s["GF"],  w, label="Goals For",     color=RM_BLUE)
    ax.bar(x - 0.5*w, s["xG"],  w, label="xG For",        color="#5b9bd5", alpha=0.8)
    ax.bar(x + 0.5*w, s["GA"],  w, label="Goals Against",  color=RM_GOLD)
    ax.bar(x + 1.5*w, s["xGA"], w, label="xGA Against",    color="#ffc000", alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(s["Season"])
    ax.set_title("Real Madrid — Goals & xG per Season", fontsize=14, fontweight="bold")
    ax.set_ylabel("Goals"); ax.legend()
    plt.tight_layout(); _save("goals_xg.png")


def plot_result_dist(rm):
    counts = rm.groupby(["Season", "result"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["W", "D", "L"], fill_value=0)
    counts.plot(kind="bar", stacked=True, color=["#2ecc71", "#f39c12", "#e74c3c"],
                figsize=(9, 5), edgecolor="white")
    plt.title("Real Madrid — Match Results per Season", fontsize=14, fontweight="bold")
    plt.xlabel("Season"); plt.ylabel("Matches")
    plt.legend(["Win", "Draw", "Loss"]); plt.xticks(rotation=30)
    plt.tight_layout(); _save("results_distribution.png")


def plot_home_away(rm):
    ha = rm.groupby(["Season", "venue"])["points"].mean().unstack()
    ha.plot(kind="bar", figsize=(9, 5), color=[RM_BLUE, "#e74c3c"], edgecolor="white")
    plt.title("Avg Points per Match — Home vs Away", fontsize=14, fontweight="bold")
    plt.xlabel("Season"); plt.ylabel("Avg Points"); plt.xticks(rotation=30)
    plt.tight_layout(); _save("home_vs_away.png")


def plot_xg_vs_actual(rm):
    last = rm[rm["Season"] == rm["Season"].dropna().unique()[-1]].copy().reset_index(drop=True)
    last["match"] = range(1, len(last) + 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(last["match"], last["GF"], color=RM_BLUE, lw=1.5, label="Goals Scored")
    ax.plot(last["match"], last["xG"].fillna(0), color=RM_BLUE, ls="--", alpha=0.6, label="xG")
    ax.plot(last["match"], last["GA"], color="red", lw=1.5, label="Goals Conceded")
    ax.plot(last["match"], last["xGA"].fillna(0), color="red", ls="--", alpha=0.6, label="xGA")
    ax.set_title("2024-25: Goals vs xG — Match by Match", fontsize=14, fontweight="bold")
    ax.set_xlabel("Match Number"); ax.set_ylabel("Goals"); ax.legend()
    plt.tight_layout(); _save("xg_vs_actual.png")


def plot_form_rolling(rm):
    rm = rm.copy().sort_values("Date").reset_index(drop=True)
    rm["rolling_pts"] = rm["points"].rolling(10, min_periods=3).mean()
    fig, ax = plt.subplots(figsize=(13, 5))
    for season in rm["Season"].dropna().unique():
        seg = rm[rm["Season"] == season]
        ax.plot(seg["Date"], seg["rolling_pts"], lw=2, label=season)
    ax.axhline(3, color="gray", ls=":", alpha=0.5, label="Perfect form (3.0)")
    ax.set_title("Real Madrid — Rolling 10-Match Avg Points", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Avg Points"); ax.legend(fontsize=9)
    plt.tight_layout(); _save("rolling_form.png")


def run_eda(rm: pd.DataFrame):
    s = season_summary(rm)
    print(s.to_string(index=False))
    plot_points_trend(s)
    plot_goals_xg(s)
    plot_result_dist(rm)
    plot_home_away(rm)
    plot_xg_vs_actual(rm)
    plot_form_rolling(rm)
    return s
