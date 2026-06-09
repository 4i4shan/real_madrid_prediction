"""
Compares Real Madrid's winning seasons (2021-22, 2023-24) vs weak seasons (2022-23, 2024-25)
at the positional and individual level to identify statistical gaps.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from math import pi

warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid")

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "analysis")
os.makedirs(OUT_DIR, exist_ok=True)

RM_BLUE = "#00529F"
RM_GOLD = "#FFD700"
RED     = "#e74c3c"
GREEN   = "#2ecc71"

# Metrics grouped by theme for gap analysis
METRIC_GROUPS = {
    "Attacking": ["goals_p90", "assists_p90", "shots_p90", "sot_p90", "conversion_sot"],
    "Fitness / Availability": ["availability_pct", "minutes"],
    "Defensive": ["tackles_won", "interceptions"],
    "Discipline": ["yellow_cards", "fouls"],
    "Impact": ["plus_minus_90", "on_off", "team_ppm"],
}

DISPLAY_NAMES = {
    "goals_p90": "Goals/90", "assists_p90": "Assists/90",
    "shots_p90": "Shots/90", "sot_p90": "SoT/90",
    "conversion_sot": "Conversion (G/SoT)",
    "availability_pct": "Availability %", "minutes": "Minutes",
    "tackles_won": "Tackles Won", "interceptions": "Interceptions",
    "yellow_cards": "Yellow Cards", "fouls": "Fouls",
    "plus_minus_90": "+/-90", "on_off": "On-Off Diff", "team_ppm": "Team PPM",
    "save_pct": "Save %", "clean_sheet_pct": "Clean Sheet %", "ga90": "GA/90",
}


def compute_gaps(df: pd.DataFrame) -> dict:
    """
    For each position group and metric, compute mean in title vs weak seasons.
    Returns dict: {pos_group → DataFrame with columns [metric, title_mean, weak_mean, gap, gap_pct]}
    """
    title = df[df["outcome"] == "title"]
    weak  = df[df["outcome"] == "weak"]

    gap_tables = {}
    for pos in ["FWD", "MID", "DEF", "GK"]:
        rows = []
        all_metrics = [m for grp in METRIC_GROUPS.values() for m in grp]
        if pos == "GK":
            all_metrics = ["save_pct", "clean_sheet_pct", "ga90",
                           "availability_pct", "plus_minus_90"]

        for metric in all_metrics:
            if metric not in df.columns:
                continue
            t_val = title[title["pos_group"] == pos][metric].dropna()
            w_val = weak[weak["pos_group"] == pos][metric].dropna()
            if t_val.empty or w_val.empty:
                continue
            t_mean = t_val.mean(); w_mean = w_val.mean()
            gap = t_mean - w_mean
            gap_pct = (gap / abs(t_mean) * 100) if t_mean != 0 else 0
            rows.append({
                "metric": metric,
                "title_mean": round(t_mean, 3),
                "weak_mean": round(w_mean, 3),
                "gap": round(gap, 3),
                "gap_pct": round(gap_pct, 1),
            })
        if rows:
            gap_tables[pos] = pd.DataFrame(rows).sort_values("gap_pct", ascending=False)

    return gap_tables


def plot_gap_bars(gap_tables: dict):
    """Bar chart showing metric gaps (title - weak) for each position."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Real Madrid: Metric Gaps — Winning Seasons vs Weak Seasons",
                 fontsize=15, fontweight="bold")

    pos_titles = {"FWD": "Forwards", "MID": "Midfielders", "DEF": "Defenders", "GK": "Goalkeepers"}

    for ax, (pos, title_str) in zip(axes.flatten(), pos_titles.items()):
        if pos not in gap_tables:
            ax.set_visible(False); continue

        gdf = gap_tables[pos].head(12)
        gdf = gdf[gdf["gap"].abs() > 0.001]
        if gdf.empty:
            ax.set_visible(False); continue

        colors = [GREEN if g > 0 else RED for g in gdf["gap"]]
        y_labels = [DISPLAY_NAMES.get(m, m) for m in gdf["metric"]]
        ax.barh(y_labels, gdf["gap"], color=colors, edgecolor="white", alpha=0.85)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{title_str}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Gap (Title − Weak)")

        legend = [
            mpatches.Patch(color=GREEN, label="Higher in title seasons (good)"),
            mpatches.Patch(color=RED,   label="Lower in title seasons (bad)"),
        ]
        ax.legend(handles=legend, fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "metric_gaps_by_position.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_player_radar(df: pd.DataFrame, players: list, season_codes: list, title: str, save_name: str):
    """Radar chart comparing specific players across seasons."""
    metrics = ["goals_p90", "assists_p90", "shots_p90", "availability_pct",
               "plus_minus_90", "tackles_won"]
    display = ["Goals/90", "Assists/90", "Shots/90", "Avail%", "+/-90", "Tackles"]

    N = len(metrics)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, axes = plt.subplots(1, min(len(players), 4), figsize=(5 * min(len(players), 4), 5),
                              subplot_kw=dict(polar=True))
    if len(players) == 1: axes = [axes]
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, player in zip(axes, players):
        ax.set_title(player, fontsize=10, pad=14)
        colors = [RM_BLUE, RM_GOLD, RED, GREEN]
        for i, sc in enumerate(season_codes):
            row = df[(df["player"] == player) & (df["season_code"] == sc)]
            if row.empty: continue
            row = row.iloc[0]
            # Normalise each metric to 0-1 for radar
            vals = []
            for m in metrics:
                col_vals = df[df["season_code"] == sc][m].dropna()
                if col_vals.empty or col_vals.std() == 0:
                    vals.append(0.5)
                else:
                    v = row.get(m, np.nan)
                    vals.append(float(np.clip((v - col_vals.min()) /
                                             (col_vals.max() - col_vals.min() + 1e-9), 0, 1)))
            vals += vals[:1]
            label = SEASON_META.get(sc, {}).get("label", sc)
            ax.plot(angles, vals, linewidth=2, color=colors[i % 4], label=label)
            ax.fill(angles, vals, alpha=0.08, color=colors[i % 4])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(display, fontsize=8)
        ax.set_yticklabels([]); ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.35, 1.1))

    plt.tight_layout()
    path = os.path.join(OUT_DIR, save_name)
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


SEASON_META = {
    "2122": {"label": "2021-22"},
    "2223": {"label": "2022-23"},
    "2324": {"label": "2023-24"},
    "2425": {"label": "2024-25"},
}


def plot_availability_heatmap(df: pd.DataFrame):
    """Heatmap: player × season availability % (injury proxy)."""
    # Pivot: players with data in ≥2 seasons, sort by avg availability
    pivot = df.pivot_table(index="player", columns="season_label",
                            values="availability_pct", aggfunc="mean")
    pivot = pivot.dropna(thresh=2)
    pivot = pivot.astype(float)
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    pivot = pivot.head(22)  # top 22 most available

    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="RdYlGn",
                vmin=0, vmax=100, ax=ax, cbar_kws={"label": "Availability %"},
                linewidths=0.3)
    ax.set_title("Player Availability % by Season (Injury Proxy)\nGreen = fit, Red = injured",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Season"); ax.set_ylabel("")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "availability_heatmap.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_impact_scatter(df: pd.DataFrame):
    """Scatter: +/-90 vs availability_pct, sized by minutes, colored by season type."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Player Impact (+/-90) vs Availability — Winning vs Weak Seasons",
                 fontsize=13, fontweight="bold")

    for ax, outcome, color, label in [
        (axes[0], "title", RM_BLUE, "Title Seasons (2021-22, 2023-24)"),
        (axes[1], "weak",  RED,     "Weak Seasons (2022-23, 2024-25)"),
    ]:
        sub = df[(df["outcome"] == outcome) &
                 df["plus_minus_90"].notna() & df["availability_pct"].notna()]
        if sub.empty: continue
        sizes = (sub["minutes"].fillna(500) / 50).clip(20, 200)
        ax.scatter(sub["availability_pct"], sub["plus_minus_90"],
                   s=sizes, alpha=0.65, color=color, edgecolors="white", linewidth=0.4)
        for _, row in sub.iterrows():
            if abs(row["plus_minus_90"]) > 1.5 or row["availability_pct"] > 80:
                ax.annotate(row["player"].split()[-1],
                            (row["availability_pct"], row["plus_minus_90"]),
                            fontsize=6.5, alpha=0.85, xytext=(3, 3),
                            textcoords="offset points")
        ax.axhline(0, color="gray", ls="--", alpha=0.5)
        ax.axvline(50, color="gray", ls=":", alpha=0.4)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Availability %"); ax.set_ylabel("+/-90 (Goal diff while on field)")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "impact_vs_availability.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_positional_comparison(df: pd.DataFrame):
    """Side-by-side bars: title vs weak season metrics by position."""
    key_metrics = {
        "FWD": ["goals_p90", "assists_p90", "shots_p90", "conversion_sot", "availability_pct"],
        "MID": ["goals_p90", "assists_p90", "tackles_won", "plus_minus_90", "availability_pct"],
        "DEF": ["tackles_won", "interceptions", "plus_minus_90", "availability_pct", "fouls"],
        "GK":  ["save_pct", "clean_sheet_pct", "ga90", "availability_pct"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Positional Performance: Title Seasons vs Weak Seasons",
                 fontsize=14, fontweight="bold")
    pos_labels = {"FWD": "Forwards", "MID": "Midfielders", "DEF": "Defenders", "GK": "Goalkeepers"}

    title_df = df[df["outcome"] == "title"]
    weak_df  = df[df["outcome"] == "weak"]

    for ax, (pos, metrics) in zip(axes.flatten(), key_metrics.items()):
        available = [m for m in metrics if m in df.columns]
        if not available: ax.set_visible(False); continue

        t_vals = [title_df[title_df["pos_group"] == pos][m].dropna().mean() for m in available]
        w_vals = [weak_df[weak_df["pos_group"] == pos][m].dropna().mean() for m in available]
        labels = [DISPLAY_NAMES.get(m, m) for m in available]

        x = np.arange(len(labels)); width = 0.35
        ax.bar(x - width/2, t_vals, width, label="Title seasons", color=RM_GOLD, edgecolor="white")
        ax.bar(x + width/2, w_vals, width, label="Weak seasons",  color=RM_BLUE, edgecolor="white", alpha=0.7)

        # Add % change annotations
        for i, (tv, wv) in enumerate(zip(t_vals, w_vals)):
            if tv and wv:
                pct = (tv - wv) / abs(wv) * 100 if wv else 0
                color = "green" if pct > 0 else "red"
                ax.text(i, max(tv, wv) * 1.02, f"{pct:+.0f}%", ha="center",
                        fontsize=7.5, color=color, fontweight="bold")

        ax.set_title(pos_labels[pos], fontsize=12, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "positional_comparison.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def run_weakness_analysis(df: pd.DataFrame) -> dict:
    print("  Computing gaps…")
    gaps = compute_gaps(df)

    for pos, gdf in gaps.items():
        print(f"\n  Top gaps — {pos}:")
        top = gdf[gdf["gap_pct"].abs() > 5].head(8)
        print(top[["metric", "title_mean", "weak_mean", "gap_pct"]].to_string(index=False))

    print("\n  Generating charts…")
    plot_gap_bars(gaps)
    plot_availability_heatmap(df)
    plot_impact_scatter(df)
    plot_positional_comparison(df)

    # Radar for key players across all seasons
    key_players = ["Vinícius Júnior", "Jude Bellingham", "Luka Modrić", "Toni Kroos"]
    existing = [p for p in key_players if p in df["player"].values]
    if existing:
        plot_player_radar(df, existing[:4], list(SEASON_META.keys()),
                          "Key Player Radar — 4 Seasons", "player_radar.png")

    return gaps
