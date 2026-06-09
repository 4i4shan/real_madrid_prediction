"""
Pulls Real Madrid player stats from FBref via soccerdata for 4 seasons.
Returns a single wide DataFrame per player-season with all key metrics.

Seasons:
  2122 → 2021-22 (La Liga title)
  2223 → 2022-23 (2nd place, UCL SF exit)
  2324 → 2023-24 (La Liga + UCL double)
  2425 → 2024-25 (2nd place, UCL QF exit)
"""

import os
import warnings
import pandas as pd
import numpy as np
import soccerdata as sd

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE = os.path.join(DATA_DIR, "rm_player_stats.csv")

SEASON_META = {
    "2122": {"label": "2021-22", "outcome": "title"},
    "2223": {"label": "2022-23", "outcome": "weak"},
    "2324": {"label": "2023-24", "outcome": "title"},
    "2425": {"label": "2024-25", "outcome": "weak"},
}

POS_MAP = {
    "GK": "GK",
    "DF": "DEF", "DF,MF": "DEF", "DF,FW": "DEF",
    "MF": "MID", "MF,DF": "MID", "MF,FW": "MID",
    "FW": "FWD", "FW,MF": "FWD", "FW,DF": "FWD",
}


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index()
    df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
    return df


def _pull_season(season_code: str) -> pd.DataFrame:
    fbref = sd.FBref("ESP-La Liga", season_code)
    frames = {}

    # standard: minutes, goals, assists, per-90
    std = _flatten(fbref.read_player_season_stats(stat_type="standard"))
    std = std[std["team"] == "Real Madrid"].copy()
    frames["std"] = std

    # shooting: shots, SoT%, G/Sh conversion
    sh = _flatten(fbref.read_player_season_stats(stat_type="shooting"))
    sh = sh[sh["team"] == "Real Madrid"][
        ["player", "Standard_Sh", "Standard_SoT", "Standard_SoT%",
         "Standard_Sh/90", "Standard_SoT/90", "Standard_G/Sh", "Standard_G/SoT"]
    ].copy()
    frames["sh"] = sh

    # playing_time: availability %, +/-90, on-off
    pt = _flatten(fbref.read_player_season_stats(stat_type="playing_time"))
    pt = pt[pt["team"] == "Real Madrid"][
        ["player", "Playing Time_Min%", "Starts_Mn/Start",
         "Team Success_PPM", "Team Success_+/-90", "Team Success_On-Off"]
    ].copy()
    frames["pt"] = pt

    # misc: tackles won, interceptions, fouls, crosses
    misc = _flatten(fbref.read_player_season_stats(stat_type="misc"))
    misc = misc[misc["team"] == "Real Madrid"][
        ["player", "Performance_TklW", "Performance_Int",
         "Performance_Fls", "Performance_Crs", "Performance_CrdY"]
    ].copy()
    frames["misc"] = misc

    # keeper (GKs only)
    try:
        gk = _flatten(fbref.read_player_season_stats(stat_type="keeper"))
        gk = gk[gk["team"] == "Real Madrid"][
            ["player", "Performance_Save%", "Performance_CS%",
             "Performance_GA90", "Performance_CS"]
        ].copy()
        frames["gk"] = gk
    except Exception:
        frames["gk"] = pd.DataFrame(columns=["player"])

    # Merge all on player
    merged = frames["std"]
    for key in ["sh", "pt", "misc", "gk"]:
        merged = merged.merge(frames[key], on="player", how="left")

    merged["season_code"] = season_code
    merged["season_label"] = SEASON_META[season_code]["label"]
    merged["outcome"] = SEASON_META[season_code]["outcome"]
    return merged


def load_all_seasons(force_refresh: bool = False) -> pd.DataFrame:
    if not force_refresh and os.path.exists(CACHE):
        df = pd.read_csv(CACHE)
        print(f"  Loaded from cache: {len(df)} player-season rows")
        return df

    print("  Fetching FBref data for 4 seasons…")
    frames = []
    for code in SEASON_META:
        print(f"    Pulling {SEASON_META[code]['label']}…")
        frames.append(_pull_season(code))

    df = pd.concat(frames, ignore_index=True)

    # Clean up position
    df["pos_group"] = df["pos"].map(POS_MAP).fillna("OTHER")
    df = df[df["pos_group"] != "OTHER"].copy()

    # Rename noisy columns to clean names
    rename = {
        "Playing Time_MP": "matches",
        "Playing Time_Starts": "starts",
        "Playing Time_Min": "minutes",
        "Playing Time_90s": "nineties",
        "Performance_Gls": "goals",
        "Performance_Ast": "assists",
        "Performance_CrdY": "yellow_cards",
        "Performance_CrdR": "red_cards",
        "Per 90 Minutes_Gls": "goals_p90",
        "Per 90 Minutes_Ast": "assists_p90",
        "Per 90 Minutes_G+A": "ga_p90",
        "Standard_Sh": "shots",
        "Standard_SoT": "shots_on_target",
        "Standard_SoT%": "shot_accuracy",
        "Standard_Sh/90": "shots_p90",
        "Standard_SoT/90": "sot_p90",
        "Standard_G/Sh": "conversion_sh",
        "Standard_G/SoT": "conversion_sot",
        "Playing Time_Min%": "availability_pct",
        "Starts_Mn/Start": "min_per_start",
        "Team Success_PPM": "team_ppm",
        "Team Success_+/-90": "plus_minus_90",
        "Team Success_On-Off": "on_off",
        "Performance_TklW": "tackles_won",
        "Performance_Int": "interceptions",
        "Performance_Fls": "fouls",
        "Performance_Crs": "crosses",
        "Performance_CrdY_y": "yellow_misc",
        "Performance_Save%": "save_pct",
        "Performance_CS%": "clean_sheet_pct",
        "Performance_GA90": "ga90",
        "Performance_CS": "clean_sheets",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Numeric coerce
    # Drop any duplicate columns produced by concat/merge (keep first occurrence)
    df = df.loc[:, ~df.columns.duplicated()]

    num_cols = [c for c in df.columns if c not in
                ["player", "team", "nation", "pos", "pos_group",
                 "season_code", "season_label", "outcome", "age", "born", "league", "season"]]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

    # Filter to meaningful minutes (≥ 300 min across season)
    df = df[df["minutes"].fillna(0) >= 300].copy()

    df.to_csv(CACHE, index=False)
    print(f"  Saved: {len(df)} player-season rows")
    return df


if __name__ == "__main__":
    df = load_all_seasons(force_refresh=True)
    print(df[["player", "season_label", "pos_group", "minutes", "goals",
              "assists", "availability_pct", "plus_minus_90"]].head(20).to_string())
