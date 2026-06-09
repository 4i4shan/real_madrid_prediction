"""
Data collection from multiple sources:
  - football-data.co.uk  → match results + odds (2020-25)
  - soccerdata/FBref     → xG, shot stats, advanced metrics
"""

import os
import warnings
import requests
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

FDCO_SEASONS = {
    "2020-21": "https://www.football-data.co.uk/mmz4281/2021/SP1.csv",
    "2021-22": "https://www.football-data.co.uk/mmz4281/2122/SP1.csv",
    "2022-23": "https://www.football-data.co.uk/mmz4281/2223/SP1.csv",
    "2023-24": "https://www.football-data.co.uk/mmz4281/2324/SP1.csv",
    "2024-25": "https://www.football-data.co.uk/mmz4281/2425/SP1.csv",
}


def fetch_fdco() -> pd.DataFrame:
    frames = []
    for season, url in FDCO_SEASONS.items():
        path = os.path.join(RAW_DIR, f"laliga_{season}.csv")
        if not os.path.exists(path):
            print(f"  Downloading FDCO {season}…")
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
        df = pd.read_csv(path, on_bad_lines="skip")
        df["Season"] = season
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"], dayfirst=True, errors="coerce")
    combined.to_csv(os.path.join(RAW_DIR, "..", "laliga_fdco.csv"), index=False)
    print(f"  FDCO: {len(combined)} matches loaded.")
    return combined


def fetch_fbref_xg() -> pd.DataFrame:
    """Pull xG match logs for Real Madrid via soccerdata FBref scraper."""
    try:
        import soccerdata as sd
        cache_path = os.path.join(RAW_DIR, "fbref_xg.csv")
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path)
            print(f"  FBref xG: loaded from cache ({len(df)} rows).")
            return df

        print("  Fetching FBref xG data (this may take ~30s)…")
        frames = []
        for season in ["2324", "2425"]:  # 2023-24 and 2024-25
            try:
                fbref = sd.FBref("ESP-La Liga", season)
                sched = fbref.read_schedule()
                frames.append(sched)
            except Exception as e:
                print(f"    FBref season {season} failed: {e}")

        if not frames:
            raise RuntimeError("No FBref data retrieved.")

        df = pd.concat(frames, ignore_index=True)
        df.to_csv(cache_path, index=False)
        print(f"  FBref xG: {len(df)} rows saved.")
        return df

    except Exception as e:
        print(f"  FBref fetch failed ({e}). Using synthetic xG from FDCO shots.")
        return pd.DataFrame()


def build_rm_matches(fdco: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    teams = pd.concat([fdco["HomeTeam"], fdco["AwayTeam"]]).dropna().unique()
    rm_name = next(t for t in teams if "real" in t.lower() and "madrid" in t.lower())

    home = fdco[fdco["HomeTeam"] == rm_name].copy()
    home["venue"] = "Home"
    home["GF"] = home["FTHG"]; home["GA"] = home["FTAG"]
    home["result"] = home["FTR"].map({"H": "W", "D": "D", "A": "L"})
    home["shots"] = home.get("HS", np.nan); home["shots_opp"] = home.get("AS", np.nan)
    home["sot"] = home.get("HST", np.nan); home["sot_opp"] = home.get("AST", np.nan)

    away = fdco[fdco["AwayTeam"] == rm_name].copy()
    away["venue"] = "Away"
    away["GF"] = away["FTAG"]; away["GA"] = away["FTHG"]
    away["result"] = away["FTR"].map({"A": "W", "D": "D", "H": "L"})
    away["shots"] = away.get("AS", np.nan); away["shots_opp"] = away.get("HS", np.nan)
    away["sot"] = away.get("AST", np.nan); away["sot_opp"] = away.get("HST", np.nan)

    rm = pd.concat([home, away], ignore_index=True).sort_values("Date").reset_index(drop=True)
    rm["points"] = rm["result"].map({"W": 3, "D": 1, "L": 0})
    # Synthetic xG ≈ shots_on_target * 0.33 (rough calibration)
    rm["xG"] = rm["sot"].fillna(rm["shots"] * 0.3) * 0.33
    rm["xGA"] = rm["sot_opp"].fillna(rm["shots_opp"] * 0.3) * 0.33
    rm.to_csv(os.path.join(RAW_DIR, "..", "rm_matches.csv"), index=False)
    return rm, rm_name


if __name__ == "__main__":
    fdco = fetch_fdco()
    xg = fetch_fbref_xg()
    rm, name = build_rm_matches(fdco)
    print(f"\nReal Madrid name: '{name}'")
    print(rm[["Date", "Season", "venue", "GF", "GA", "xG", "xGA", "result", "points"]].tail())
