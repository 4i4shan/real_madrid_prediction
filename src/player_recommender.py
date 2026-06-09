"""
Recommends players from top 4 European leagues based on
the gap metrics identified in the weakness analysis.

Leagues covered (2024-25):
  - ESP-La Liga
  - ENG-Premier League
  - GER-Bundesliga
  - ITA-Serie A
  (Eredivisie not available on FBref)

Scoring logic:
  1. Load all players from all 4 leagues (cached after first run)
  2. Exclude current Real Madrid players
  3. For each gap metric, normalise player value to 0-1 within their position
  4. Weight each metric by gap severity (bigger gap → higher weight)
  5. Composite score = weighted mean of normalised scores
  6. Return top-N candidates per position with full stat breakdown
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import soccerdata as sd

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "recommendations")
os.makedirs(OUT_DIR, exist_ok=True)

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "all_leagues_players_2425.csv")

LEAGUES = {
    "ESP-La Liga":        "La Liga",
    "ENG-Premier League": "Premier League",
    "GER-Bundesliga":     "Bundesliga",
    "ITA-Serie A":        "Serie A",
}

LEAGUE_FLAGS = {
    "La Liga":        "🇪🇸",
    "Premier League": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
    "Bundesliga":     "🇩🇪",
    "Serie A":        "🇮🇹",
}

RM_BLUE = "#00529F"
RM_GOLD = "#FFD700"

POS_MAP = {
    "GK": "GK",
    "DF": "DEF", "DF,MF": "DEF", "DF,FW": "DEF",
    "MF": "MID", "MF,DF": "MID", "MF,FW": "MID",
    "FW": "FWD", "FW,MF": "FWD", "FW,DF": "FWD",
}

# Metrics per position — (column, higher_is_better, weight)
# Weights derived from gap severity found in weakness analysis
POSITION_METRICS = {
    "FWD": [
        ("assists_p90",      True,  2.5, "Assists/90"),
        ("plus_minus_90",    True,  3.0, "+/-90"),
        ("goals_p90",        True,  2.0, "Goals/90"),
        ("conversion_sot",   True,  1.5, "Conversion (G/SoT)"),
        ("shots_p90",        True,  1.0, "Shots/90"),
        ("availability_pct", True,  2.0, "Availability %"),
        ("sot_p90",          True,  1.0, "SoT/90"),
    ],
    "MID": [
        ("goals_p90",        True,  3.0, "Goals/90"),
        ("plus_minus_90",    True,  3.0, "+/-90"),
        ("assists_p90",      True,  2.0, "Assists/90"),
        ("tackles_won",      True,  1.5, "Tackles Won"),
        ("interceptions",    True,  1.5, "Interceptions"),
        ("availability_pct", True,  1.5, "Availability %"),
        ("fouls",            False, 1.0, "Fouls (fewer=better)"),
    ],
    "DEF": [
        ("plus_minus_90",    True,  3.0, "+/-90"),
        ("crosses",          True,  2.0, "Crosses"),
        ("tackles_won",      True,  2.0, "Tackles Won"),
        ("interceptions",    True,  2.0, "Interceptions"),
        ("availability_pct", True,  2.0, "Availability %"),
        ("fouls",            False, 1.0, "Fouls (fewer=better)"),
        ("goals_p90",        True,  0.5, "Goals/90 (set pieces)"),
    ],
    "GK": [
        ("save_pct",         True,  3.0, "Save %"),
        ("ga90",             False, 3.0, "GA/90"),
        ("plus_minus_90",    True,  2.5, "+/-90"),
        ("clean_sheet_pct",  True,  2.0, "Clean Sheet %"),
        ("availability_pct", True,  1.5, "Availability %"),
    ],
}


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index()
    df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
    return df


def _pull_one_league(league_code: str, league_name: str) -> pd.DataFrame:
    """Pull and merge all stat sheets for one league, returning a clean DataFrame."""
    fbref = sd.FBref(league_code, "2425")

    std = _flatten(fbref.read_player_season_stats(stat_type="standard"))
    std = std.rename(columns={
        "Playing Time_MP": "matches", "Playing Time_Starts": "starts",
        "Playing Time_Min": "minutes", "Playing Time_90s": "nineties",
        "Performance_Gls": "goals", "Performance_Ast": "assists",
        "Performance_CrdY": "yellow_cards", "Performance_CrdR": "red_cards",
        "Per 90 Minutes_Gls": "goals_p90", "Per 90 Minutes_Ast": "assists_p90",
        "Per 90 Minutes_G+A": "ga_p90",
    })

    sh = _flatten(fbref.read_player_season_stats(stat_type="shooting"))
    sh = sh[["team", "player", "Standard_Sh", "Standard_SoT", "Standard_SoT%",
             "Standard_Sh/90", "Standard_SoT/90", "Standard_G/Sh", "Standard_G/SoT"]].rename(columns={
        "Standard_Sh": "shots", "Standard_SoT": "shots_on_target",
        "Standard_SoT%": "shot_accuracy", "Standard_Sh/90": "shots_p90",
        "Standard_SoT/90": "sot_p90", "Standard_G/Sh": "conversion_sh",
        "Standard_G/SoT": "conversion_sot",
    })

    pt = _flatten(fbref.read_player_season_stats(stat_type="playing_time"))
    pt = pt[["team", "player", "Playing Time_Min%", "Team Success_+/-90",
             "Team Success_On-Off", "Team Success_PPM"]].rename(columns={
        "Playing Time_Min%": "availability_pct",
        "Team Success_+/-90": "plus_minus_90",
        "Team Success_On-Off": "on_off",
        "Team Success_PPM": "team_ppm",
    })

    misc = _flatten(fbref.read_player_season_stats(stat_type="misc"))
    misc = misc[["team", "player", "Performance_TklW", "Performance_Int",
                 "Performance_Fls", "Performance_Crs"]].rename(columns={
        "Performance_TklW": "tackles_won", "Performance_Int": "interceptions",
        "Performance_Fls": "fouls", "Performance_Crs": "crosses",
    })

    try:
        gk = _flatten(fbref.read_player_season_stats(stat_type="keeper"))
        gk = gk[["team", "player", "Performance_Save%", "Performance_CS%",
                  "Performance_GA90", "Performance_CS"]].rename(columns={
            "Performance_Save%": "save_pct", "Performance_CS%": "clean_sheet_pct",
            "Performance_GA90": "ga90", "Performance_CS": "clean_sheets",
        })
    except Exception:
        gk = pd.DataFrame(columns=["team", "player"])

    df = std
    for frame in [sh, pt, misc, gk]:
        df = df.merge(frame, on=["team", "player"], how="left")

    df["league_name"] = league_name
    return df


def load_full_league(force_refresh: bool = False) -> pd.DataFrame:
    """Pull players from all 4 supported leagues for 2024-25 and return combined DataFrame."""
    if not force_refresh and os.path.exists(CACHE):
        df = pd.read_csv(CACHE)
        print(f"  Multi-league data loaded from cache: {len(df)} players across {df['league_name'].nunique()} leagues")
        return df

    print("  Building multi-league 2024-25 player dataset…")
    frames = []
    for league_code, league_name in LEAGUES.items():
        print(f"    Fetching {league_name}…")
        try:
            frame = _pull_one_league(league_code, league_name)
            frames.append(frame)
            print(f"      {league_name}: {frame['player'].nunique()} players")
        except Exception as e:
            print(f"      {league_name}: FAILED — {e}")

    df = pd.concat(frames, ignore_index=True)
    df["pos_group"] = df["pos"].map(POS_MAP)

    num_cols = [c for c in df.columns if c not in
                ["player", "team", "nation", "pos", "pos_group",
                 "league", "league_name", "season", "age", "born"]]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

    df = df[(df["minutes"].fillna(0) >= 900) & df["pos_group"].notna()].copy()
    df = df.drop_duplicates(subset=["player", "team", "league_name"]).reset_index(drop=True)

    df.to_csv(CACHE, index=False)
    print(f"  Saved: {len(df)} qualifying players from {df['league_name'].nunique()} leagues")
    return df


def score_players(
    all_players: pd.DataFrame,
    profiles: dict,
    top_n: int = 10,
    exclude_team: str = "Real Madrid",
) -> dict:
    """
    Score and rank players per position against the benchmark profiles.
    Returns {pos_group: DataFrame of top_n candidates with scores}.
    """
    candidates = all_players[all_players["team"] != exclude_team].copy()
    results = {}

    for pos, metric_defs in POSITION_METRICS.items():
        pos_pool = candidates[candidates["pos_group"] == pos].copy()
        if pos_pool.empty:
            continue

        total_weight = sum(w for _, _, w, _ in metric_defs)
        pos_pool["composite_score"] = 0.0

        for col, higher_better, weight, _ in metric_defs:
            if col not in pos_pool.columns:
                continue
            series = pos_pool[col].copy()
            mn, mx = series.min(), series.max()
            if pd.isna(mn) or mn == mx:
                continue
            norm = (series - mn) / (mx - mn)
            if not higher_better:
                norm = 1 - norm
            pos_pool["composite_score"] += norm.fillna(0) * (weight / total_weight)

        # Soft penalty: if a player misses a critical benchmark by > 50%, reduce score
        if pos in profiles:
            for metric, meta in profiles[pos].items():
                if metric not in pos_pool.columns or meta["grade"] not in ("C", "D"):
                    continue
                threshold = meta["threshold"] * 0.5  # hard floor at 50% of benchmark
                if meta["higher_is_better"]:
                    below = pos_pool[metric].fillna(threshold) < threshold
                    pos_pool.loc[below, "composite_score"] *= 0.6
                else:
                    ceiling = meta["threshold"] * 2.0
                    above = pos_pool[metric].fillna(0) > ceiling
                    pos_pool.loc[above, "composite_score"] *= 0.6

        display_cols = (
            ["player", "team", "league_name", "age", "minutes", "composite_score"] +
            [c for c, _, _, _ in metric_defs if c in pos_pool.columns]
        )
        display_cols = [c for c in display_cols if c in pos_pool.columns]
        top = (pos_pool[display_cols]
               .sort_values("composite_score", ascending=False)
               .drop_duplicates("player")
               .head(top_n)
               .reset_index(drop=True))
        top.index += 1  # rank from 1
        results[pos] = top

    return results


def plot_recommendations(results: dict, profiles: dict):
    """One chart per position: top-10 players ranked by composite score."""
    for pos, df in results.items():
        if df.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f"Top Recommended {pos}s for Real Madrid\n(scored against 2021-22/2023-24 benchmarks)",
                     fontsize=13, fontweight="bold")

        # Composite score bar
        colors = [RM_GOLD if i == 0 else RM_BLUE for i in range(len(df))]
        axes[0].barh(df["player"][::-1], df["composite_score"][::-1],
                     color=colors[::-1], edgecolor="white")
        axes[0].set_title("Composite Match Score (higher = better fit)", fontsize=11)
        axes[0].set_xlabel("Score (0–1)")
        for i, (_, row) in enumerate(df.iterrows()):
            axes[0].text(row["composite_score"] + 0.005, len(df) - i - 1,
                         f"  {row['team']}", va="center", fontsize=8, color="gray")

        # Key gap metrics comparison
        gap_metrics = [(c, lbl) for c, _, _, lbl in POSITION_METRICS[pos]
                       if c in df.columns and c not in ("availability_pct", "fouls")][:4]
        if gap_metrics and pos in profiles:
            x = np.arange(len(gap_metrics))
            width = 0.6 / max(len(df), 1)
            cmap = plt.cm.get_cmap("tab10")
            benchmarks = [profiles[pos].get(c, {}).get("benchmark", np.nan) for c, _ in gap_metrics]
            axes[1].bar(x, benchmarks, 0.7, label="RM Benchmark",
                        color=RM_GOLD, alpha=0.4, zorder=1, edgecolor="gray")
            for i, (_, row) in enumerate(df.head(5).iterrows()):
                vals = [row.get(c, np.nan) for c, _ in gap_metrics]
                axes[1].plot(x, vals, "o-", label=row["player"].split()[-1],
                             color=cmap(i), linewidth=1.8, markersize=6, zorder=2 + i)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels([lbl for _, lbl in gap_metrics], rotation=20, ha="right", fontsize=9)
            axes[1].set_title("Top-5 Candidates vs RM Benchmark", fontsize=11)
            axes[1].legend(fontsize=8, loc="upper right")

        plt.tight_layout()
        path = os.path.join(OUT_DIR, f"recommendations_{pos.lower()}.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved: {path}")


def run_recommender(profiles: dict, top_n: int = 10) -> dict:
    print("  Loading full La Liga player pool…")
    all_players = load_full_league()

    print("  Scoring & ranking candidates…")
    results = score_players(all_players, profiles, top_n=top_n)

    for pos, df in results.items():
        print(f"\n  ── Top {pos}s ──")
        print(df[["player", "team", "composite_score"]].to_string())

    print("\n  Generating recommendation charts…")
    plot_recommendations(results, profiles)

    return results, all_players
