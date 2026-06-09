"""
Full pipeline — runs all stages end to end.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_collector   import fetch_fdco, build_rm_matches
from fbref_collector  import load_all_seasons
from eda              import run_eda
from features         import build_features
from models           import train_outcome_model, PoissonGoalModel
from weakness_analyzer import run_weakness_analysis
from player_profiler  import run_profiler
from monte_carlo      import run_simulation, summarise, plot_results

BANNER = "=" * 65

def main():
    print(BANNER)
    print("  REAL MADRID 2026-27 PREDICTION PIPELINE")
    print(BANNER)

    # 1. Match data
    print("\n[1/7] Fetching La Liga match data…")
    fdco = fetch_fdco()
    rm, rm_name = build_rm_matches(fdco)

    # 2. Player data (FBref — 4 seasons)
    print("\n[2/7] Loading FBref player data (4 seasons)…")
    player_df = load_all_seasons()

    # 3. EDA
    print("\n[3/7] Exploratory Data Analysis…")
    run_eda(rm)

    # 4. Features + outcome model
    print("\n[4/7] Building features & training outcome model…")
    feat_df = build_features(fdco, rm_name)
    xgb_model, le, medians = train_outcome_model(feat_df)

    # 5. Weakness analysis
    print("\n[5/7] Weakness analysis — title vs weak seasons…")
    gaps = run_weakness_analysis(player_df)

    # 6. Recruitment profiles
    print("\n[6/7] Building recruitment profiles…")
    profiles = run_profiler(player_df)

    # 7. Poisson + Monte Carlo
    print("\n[7/7] Poisson model + Monte Carlo (10,000 runs)…")
    poisson_model = PoissonGoalModel().fit(fdco)
    poisson_model.plot_scoreline("Real Madrid", "Barcelona",
                                  save_path="outputs/scoreline_rm_vs_barca.png")
    mc_df = run_simulation(poisson_model)
    summary, pos_dist, mc_df = summarise(mc_df)
    plot_results(mc_df, pos_dist)

    print(f"\n{BANNER}")
    print("  PIPELINE COMPLETE")
    print(BANNER)
    print("\nOutputs:")
    print("  outputs/eda/                  — EDA charts")
    print("  outputs/analysis/             — Gap analysis, scorecards, recruitment brief")
    print("  outputs/confusion_matrix.png")
    print("  outputs/feature_importance.png")
    print("  outputs/monte_carlo_chart.png")
    print("\nLaunch dashboard:")
    print("  streamlit run dashboard.py")

if __name__ == "__main__":
    main()
