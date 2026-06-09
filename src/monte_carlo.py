"""
10,000-run Monte Carlo simulation of the 2026-27 La Liga season.
Uses Poisson goal model to simulate every match in the season,
then computes Real Madrid's finish distribution, title probability, etc.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import poisson

sns.set_theme(style="darkgrid")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

N_SIMS = 10_000
LALIGA_TEAMS = [
    "Real Madrid", "Barcelona", "Atletico Madrid", "Sevilla", "Real Sociedad",
    "Villarreal", "Athletic Club", "Real Betis", "Osasuna", "Getafe",
    "Valencia", "Celta Vigo", "Rayo Vallecano", "Mallorca", "Cadiz",
    "Girona", "Alaves", "Las Palmas", "Leganes", "Espanyol",
]


def _simulate_match(mu_h: float, mu_a: float) -> tuple[int, int]:
    return int(np.random.poisson(mu_h)), int(np.random.poisson(mu_a))


def run_simulation(poisson_model, n_sims: int = N_SIMS) -> pd.DataFrame:
    """
    For each simulation:
      - Every team plays each other twice (home & away) → 380 matches per sim
      - Points: W=3, D=1, L=0
    Returns a DataFrame of shape (n_sims × n_teams) with final points.
    """
    teams = LALIGA_TEAMS
    n = len(teams)
    all_results = []

    # Pre-compute Poisson λ for all fixtures once
    fixtures = []
    for i, home in enumerate(teams):
        for j, away in enumerate(teams):
            if i == j: continue
            mu_h, mu_a = poisson_model.predict_goals(home, away)
            fixtures.append((home, away, mu_h, mu_a))

    print(f"  Running {n_sims:,} Monte Carlo simulations ({len(fixtures)} fixtures each)…")

    rng = np.random.default_rng(42)
    for sim in range(n_sims):
        pts = {t: 0 for t in teams}
        gf  = {t: 0 for t in teams}
        ga  = {t: 0 for t in teams}
        for home, away, mu_h, mu_a in fixtures:
            gh = rng.poisson(mu_h)
            ga_ = rng.poisson(mu_a)
            gf[home] += gh; ga[home] += ga_
            gf[away] += ga_; ga[away] += gh
            if gh > ga_:   pts[home] += 3
            elif gh == ga_: pts[home] += 1; pts[away] += 1
            else:           pts[away] += 3
        # Rank teams
        table = sorted(teams, key=lambda t: (pts[t], gf[t] - ga[t], gf[t]), reverse=True)
        rm_pos = table.index("Real Madrid") + 1
        all_results.append({
            "sim": sim,
            "rm_points": pts["Real Madrid"],
            "rm_position": rm_pos,
            "rm_gf": gf["Real Madrid"],
            "rm_ga": ga["Real Madrid"],
            "champion": table[0],
        })

    df = pd.DataFrame(all_results)
    out = os.path.join(OUT_DIR, "monte_carlo_results.csv")
    df.to_csv(out, index=False)
    return df


def summarise(df: pd.DataFrame) -> dict:
    total = len(df)
    title_pct   = (df["rm_position"] == 1).sum() / total * 100
    top4_pct    = (df["rm_position"] <= 4).sum() / total * 100
    top2_pct    = (df["rm_position"] <= 2).sum() / total * 100
    avg_pts     = df["rm_points"].mean()
    median_pts  = df["rm_points"].median()
    p10, p90    = df["rm_points"].quantile([0.1, 0.9])
    pos_dist    = df["rm_position"].value_counts(normalize=True).sort_index() * 100

    summary = {
        "Title Probability": f"{title_pct:.1f}%",
        "Top 2 Probability": f"{top2_pct:.1f}%",
        "Top 4 Probability": f"{top4_pct:.1f}%",
        "Avg Projected Points": f"{avg_pts:.1f}",
        "Median Points": f"{median_pts:.0f}",
        "Points Range (10–90th pct)": f"{p10:.0f} – {p90:.0f}",
    }

    print("\n  ── Monte Carlo Summary ──")
    for k, v in summary.items():
        print(f"    {k}: {v}")

    return summary, pos_dist, df


def plot_results(df: pd.DataFrame, pos_dist: pd.Series):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("Real Madrid 2026-27 La Liga — Monte Carlo Simulation (10,000 runs)",
                 fontsize=14, fontweight="bold")

    # Points distribution
    axes[0].hist(df["rm_points"], bins=30, color="#00529F", edgecolor="white", alpha=0.85)
    axes[0].axvline(df["rm_points"].mean(), color="gold", linestyle="--", linewidth=2,
                    label=f"Mean: {df['rm_points'].mean():.0f} pts")
    axes[0].axvline(80, color="red", linestyle=":", linewidth=1.5, label="~Title bar (80)")
    axes[0].set_title("Projected Points Distribution"); axes[0].set_xlabel("Points")
    axes[0].legend()

    # Finish position distribution
    pos_vals = pos_dist.reindex(range(1, 21), fill_value=0)
    colors = ["gold" if i == 1 else "#00529F" if i <= 4 else "#aaaaaa" for i in pos_vals.index]
    axes[1].bar(pos_vals.index, pos_vals.values, color=colors, edgecolor="white")
    axes[1].set_title("Finish Position Distribution"); axes[1].set_xlabel("Position")
    axes[1].set_ylabel("% of Simulations")
    axes[1].set_xticks(range(1, 21))

    # Title race: who wins most often?
    champ_counts = df["champion"].value_counts().head(6)
    champ_counts.plot(kind="barh", ax=axes[2], color=["gold"] + ["#00529F"] * 5, edgecolor="white")
    axes[2].set_title("Title Winner Frequency"); axes[2].set_xlabel("Simulations Won")
    axes[2].invert_yaxis()

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "monte_carlo_chart.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    import sys; sys.path.insert(0, os.path.dirname(__file__))
    from models import PoissonGoalModel
    import pandas as pd
    fdco = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "laliga_fdco.csv"))
    model = PoissonGoalModel().fit(fdco)
    mc = run_simulation(model)
    summary, pos_dist, mc = summarise(mc)
    plot_results(mc, pos_dist)
