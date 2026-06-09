"""
Two complementary models:
  1. XGBoost classifier  → Win / Draw / Loss outcome
  2. Poisson regression  → Expected goals scored & conceded → scoreline probabilities
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from scipy.stats import poisson
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid")

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "IsHome", "elo_delta",
    "rm_form_pts", "rm_form_gf", "rm_form_ga",
    "rm_form_xg", "rm_form_xga",
    "opp_form_pts", "opp_form_gf", "opp_form_ga",
    "h2h_rm_wins", "rm_clean_sheets",
]

LABEL_MAP = {1: "Win", 0: "Draw", -1: "Loss"}


# ── XGBoost outcome model ──────────────────────────────────────
def train_outcome_model(feat_df: pd.DataFrame):
    X = feat_df[FEATURE_COLS].fillna(feat_df[FEATURE_COLS].median())
    y = feat_df["label"]
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="mlogloss", random_state=42,
    )
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)

    tscv = TimeSeriesSplit(n_splits=5)
    xgb_cv = cross_val_score(model, X, y_enc, cv=tscv, scoring="accuracy")
    rf_cv  = cross_val_score(rf,    X, y,     cv=tscv, scoring="accuracy")

    print(f"  XGBoost CV  Accuracy: {xgb_cv.mean():.3f} ± {xgb_cv.std():.3f}")
    print(f"  RandForest CV Accuracy: {rf_cv.mean():.3f} ± {rf_cv.std():.3f}")

    model.fit(X, y_enc)
    rf.fit(X, y)

    # Evaluate on last season
    last = feat_df["Season"].dropna().unique()[-1]
    test = feat_df[feat_df["Season"] == last].copy()
    X_t = test[FEATURE_COLS].fillna(X.median())
    y_t = test["label"]
    y_pred = le.inverse_transform(model.predict(X_t))
    print(f"\n  Classification report — {last}:")
    print(classification_report(y_t, y_pred, target_names=["Loss", "Draw", "Win"]))

    _plot_confusion(y_t, y_pred, last)
    _plot_feature_importance(model)

    return model, le, X.median()


def _plot_confusion(y_true, y_pred, season):
    cm = confusion_matrix(y_true, y_pred, labels=[-1, 0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Loss", "Draw", "Win"],
                yticklabels=["Loss", "Draw", "Win"], ax=ax)
    ax.set_title(f"Confusion Matrix — {season}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def _plot_feature_importance(model):
    imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", color="#00529F", ax=ax)
    ax.set_title("XGBoost Feature Importance", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ── Poisson scoreline model ────────────────────────────────────
class PoissonGoalModel:
    """
    Dixon-Coles-inspired Poisson model.
    Fits attack/defence strengths for every team from historical match results.
    """
    def __init__(self): self.attack = {}; self.defence = {}; self.home_adv = 0.0

    def fit(self, df: pd.DataFrame):
        teams = list(set(df["HomeTeam"]) | set(df["AwayTeam"]))
        for t in teams:
            home_goals  = df[df["HomeTeam"] == t]["FTHG"].dropna()
            away_goals  = df[df["AwayTeam"] == t]["FTAG"].dropna()
            conceded_h  = df[df["HomeTeam"] == t]["FTAG"].dropna()
            conceded_a  = df[df["AwayTeam"] == t]["FTHG"].dropna()
            self.attack[t]  = pd.concat([home_goals, away_goals]).mean() or 1.0
            self.defence[t] = pd.concat([conceded_h, conceded_a]).mean() or 1.0

        avg_goals = df["FTHG"].mean()
        home_avg  = df["FTHG"].mean()
        self.home_adv = home_avg / avg_goals if avg_goals else 1.0
        return self

    def predict_goals(self, home_team, away_team):
        league_avg = np.mean(list(self.attack.values()))
        mu_home = (self.attack.get(home_team, league_avg) /
                   self.defence.get(away_team, league_avg) * league_avg * self.home_adv)
        mu_away = (self.attack.get(away_team, league_avg) /
                   self.defence.get(home_team, league_avg) * league_avg)
        return max(mu_home, 0.1), max(mu_away, 0.1)

    def scoreline_probs(self, home_team, away_team, max_goals=6):
        mu_h, mu_a = self.predict_goals(home_team, away_team)
        probs = np.zeros((max_goals + 1, max_goals + 1))
        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                probs[i, j] = poisson.pmf(i, mu_h) * poisson.pmf(j, mu_a)
        win  = np.tril(probs, -1).sum()
        draw = np.trace(probs)
        loss = np.triu(probs, 1).sum()
        return {"mu_home": mu_h, "mu_away": mu_a,
                "p_win": win, "p_draw": draw, "p_loss": loss,
                "matrix": probs}

    def plot_scoreline(self, home_team, away_team, save_path=None):
        res = self.scoreline_probs(home_team, away_team)
        mat = pd.DataFrame(res["matrix"] * 100,
                           index=[f"RM {i}" for i in range(7)],
                           columns=[f"Opp {j}" for j in range(7)])
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(mat, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Probability %"})
        ax.set_title(f"Scoreline Probabilities: {home_team} vs {away_team}\n"
                     f"Win {res['p_win']*100:.1f}% | Draw {res['p_draw']*100:.1f}% | Loss {res['p_loss']*100:.1f}%",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Opponent Goals"); ax.set_ylabel("Real Madrid Goals")
        plt.tight_layout()
        path = save_path or os.path.join(OUT_DIR, "scoreline_heatmap.png")
        plt.savefig(path, dpi=150); plt.close()
        print(f"  Saved: {path}")
        return res
