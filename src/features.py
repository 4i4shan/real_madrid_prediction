"""
Feature engineering:
  - Rolling form (pts, GF, GA, xG, xGA) over last N matches
  - Elo ratings (updated after each match)
  - Home advantage flag
  - Head-to-head record
"""

import pandas as pd
import numpy as np

WINDOW = 5
FEATURE_COLS = [
    "IsHome",
    "rm_elo", "opp_elo", "elo_delta",
    "rm_form_pts", "rm_form_gf", "rm_form_ga",
    "rm_form_xg", "rm_form_xga",
    "opp_form_pts", "opp_form_gf", "opp_form_ga",
    "h2h_rm_wins",
    "rm_clean_sheets",
]


# ── Elo helpers ────────────────────────────────────────────────
def expected_score(ra, rb): return 1 / (1 + 10 ** ((rb - ra) / 400))

def update_elo(ra, rb, score_a, k=32):
    ea = expected_score(ra, rb)
    return ra + k * (score_a - ea), rb + k * ((1 - score_a) - (1 - ea))


def compute_elo(df: pd.DataFrame, home_col="HomeTeam", away_col="AwayTeam",
                ftr_col="FTR", base=1500) -> dict:
    elo = {}
    history = []
    for _, row in df.sort_values("Date").iterrows():
        h, a = row[home_col], row[away_col]
        rh = elo.get(h, base)
        ra = elo.get(a, base)
        ftr = row.get(ftr_col)
        score = 1 if ftr == "H" else (0.5 if ftr == "D" else 0)
        rh_new, ra_new = update_elo(rh, ra, score)
        history.append({"Date": row["Date"], "HomeTeam": h, "AwayTeam": a,
                         "home_elo_pre": rh, "away_elo_pre": ra})
        elo[h], elo[a] = rh_new, ra_new
    return pd.DataFrame(history), elo


# ── Rolling form for a team over past N matches ────────────────
def _rolling_stats(team, past_matches, window):
    matches = past_matches.tail(window)
    pts, gf, ga, xg, xga, cs = [], [], [], [], [], []
    for _, m in matches.iterrows():
        if m["HomeTeam"] == team:
            res = m["FTR"]
            pts.append(3 if res == "H" else (1 if res == "D" else 0))
            gf.append(m.get("FTHG", np.nan)); ga.append(m.get("FTAG", np.nan))
            xg.append(m.get("xG", np.nan)); xga.append(m.get("xGA", np.nan))
            cs.append(1 if m.get("FTAG", 1) == 0 else 0)
        else:
            res = m["FTR"]
            pts.append(3 if res == "A" else (1 if res == "D" else 0))
            gf.append(m.get("FTAG", np.nan)); ga.append(m.get("FTHG", np.nan))
            xg.append(m.get("xGA", np.nan)); xga.append(m.get("xG", np.nan))
            cs.append(1 if m.get("FTHG", 1) == 0 else 0)
    def s(lst): return np.nanmean(lst) if lst else np.nan
    return {"form_pts": s(pts), "form_gf": s(gf), "form_ga": s(ga),
            "form_xg": s(xg), "form_xga": s(xga), "clean_sheets": s(cs)}


def build_features(fdco: pd.DataFrame, rm_name: str) -> pd.DataFrame:
    fdco = fdco.copy().sort_values("Date").reset_index(drop=True)
    # Attach synthetic xG columns (shots-on-target proxy)
    fdco["xG"] = fdco.get("HST", fdco.get("HS", pd.Series(np.nan, index=fdco.index)) * 0.3) * 0.33
    fdco["xGA"] = fdco.get("AST", fdco.get("AS", pd.Series(np.nan, index=fdco.index)) * 0.3) * 0.33

    elo_hist, _ = compute_elo(fdco)
    elo_hist["Date"] = pd.to_datetime(elo_hist["Date"])
    fdco["Date"] = pd.to_datetime(fdco["Date"])

    records = []
    for idx, row in fdco.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        if home != rm_name and away != rm_name:
            continue

        is_home = (home == rm_name)
        opponent = away if is_home else home

        past_rm = fdco[(fdco.index < idx) & (
            (fdco["HomeTeam"] == rm_name) | (fdco["AwayTeam"] == rm_name)
        )]
        past_opp = fdco[(fdco.index < idx) & (
            (fdco["HomeTeam"] == opponent) | (fdco["AwayTeam"] == opponent)
        )]

        rm_s = _rolling_stats(rm_name, past_rm, WINDOW)
        opp_s = _rolling_stats(opponent, past_opp, WINDOW)

        # Elo at match time
        elo_row = elo_hist[(elo_hist["Date"] == row["Date"]) &
                            (elo_hist["HomeTeam"] == home) &
                            (elo_hist["AwayTeam"] == away)]
        if not elo_row.empty:
            rm_elo = elo_row["home_elo_pre"].values[0] if is_home else elo_row["away_elo_pre"].values[0]
            opp_elo = elo_row["away_elo_pre"].values[0] if is_home else elo_row["home_elo_pre"].values[0]
        else:
            rm_elo = opp_elo = 1500

        # H2H (last 5 meetings)
        h2h = fdco[(fdco.index < idx) & (
            ((fdco["HomeTeam"] == rm_name) & (fdco["AwayTeam"] == opponent)) |
            ((fdco["HomeTeam"] == opponent) & (fdco["AwayTeam"] == rm_name))
        )].tail(5)
        h2h_wins = sum(
            1 for _, m in h2h.iterrows()
            if (m["HomeTeam"] == rm_name and m["FTR"] == "H") or
               (m["AwayTeam"] == rm_name and m["FTR"] == "A")
        )

        ftr = row.get("FTR")
        label = (1 if ((is_home and ftr == "H") or (not is_home and ftr == "A"))
                 else (0 if ftr == "D" else -1))

        records.append({
            "Date": row["Date"],
            "Season": row.get("Season"),
            "Opponent": opponent,
            "IsHome": int(is_home),
            "rm_elo": rm_elo,
            "opp_elo": opp_elo,
            "elo_delta": rm_elo - opp_elo,
            "rm_form_pts": rm_s["form_pts"],
            "rm_form_gf": rm_s["form_gf"],
            "rm_form_ga": rm_s["form_ga"],
            "rm_form_xg": rm_s["form_xg"],
            "rm_form_xga": rm_s["form_xga"],
            "opp_form_pts": opp_s["form_pts"],
            "opp_form_gf": opp_s["form_gf"],
            "opp_form_ga": opp_s["form_ga"],
            "rm_clean_sheets": rm_s["clean_sheets"],
            "h2h_rm_wins": h2h_wins,
            "label": label,
            "GF": row.get("FTHG") if is_home else row.get("FTAG"),
            "GA": row.get("FTAG") if is_home else row.get("FTHG"),
        })

    feat_df = pd.DataFrame(records).dropna(subset=["label"])
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    feat_df.to_csv(os.path.join(data_dir, "features.csv"), index=False)
    print(f"Features: {feat_df.shape[0]} rows × {feat_df.shape[1]} cols")
    return feat_df


import os
if __name__ == "__main__":
    from data_collector import fetch_fdco, build_rm_matches
    fdco = fetch_fdco()
    _, rm_name = build_rm_matches(fdco)
    build_features(fdco, rm_name)
