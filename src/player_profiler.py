"""
Generates an ideal player recruitment profile for each position
based on the statistical benchmarks from Real Madrid's title-winning seasons.

Output: a clear "target profile" with metric thresholds per position.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

sns.set_theme(style="whitegrid")

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "analysis")
os.makedirs(OUT_DIR, exist_ok=True)

RM_BLUE = "#00529F"; RM_GOLD = "#FFD700"

# Metrics and their direction (higher is better: True / lower is better: False)
PROFILE_METRICS = {
    "FWD": [
        ("goals_p90",        True,  "Goals per 90"),
        ("assists_p90",      True,  "Assists per 90"),
        ("shots_p90",        True,  "Shots per 90"),
        ("sot_p90",          True,  "Shots on Target / 90"),
        ("conversion_sot",   True,  "Goal Conversion (G/SoT)"),
        ("availability_pct", True,  "Availability %"),
        ("plus_minus_90",    True,  "+/- per 90"),
        ("yellow_cards",     False, "Yellow Cards"),
    ],
    "MID": [
        ("goals_p90",        True,  "Goals per 90"),
        ("assists_p90",      True,  "Assists per 90"),
        ("tackles_won",      True,  "Tackles Won"),
        ("interceptions",    True,  "Interceptions"),
        ("plus_minus_90",    True,  "+/- per 90"),
        ("availability_pct", True,  "Availability %"),
        ("fouls",            False, "Fouls Committed"),
        ("yellow_cards",     False, "Yellow Cards"),
    ],
    "DEF": [
        ("tackles_won",      True,  "Tackles Won"),
        ("interceptions",    True,  "Interceptions"),
        ("plus_minus_90",    True,  "+/- per 90"),
        ("availability_pct", True,  "Availability %"),
        ("fouls",            False, "Fouls Committed"),
        ("yellow_cards",     False, "Yellow Cards"),
        ("goals_p90",        True,  "Goals per 90 (set pieces)"),
        ("crosses",          True,  "Crosses (FBs)"),
    ],
    "GK": [
        ("save_pct",         True,  "Save %"),
        ("clean_sheet_pct",  True,  "Clean Sheet %"),
        ("ga90",             False, "Goals Against per 90"),
        ("availability_pct", True,  "Availability %"),
        ("plus_minus_90",    True,  "+/- per 90"),
    ],
}


def build_profiles(df: pd.DataFrame) -> dict:
    """
    For each position, compute the benchmark from title seasons
    and flag the gap from weak seasons.
    Returns {pos: {metric: {benchmark, current, gap, threshold, grade}}}
    """
    title = df[df["outcome"] == "title"]
    weak  = df[df["outcome"] == "weak"]

    # Use 2024-25 as the "current squad" baseline
    current = df[df["season_code"] == "2425"]

    profiles = {}
    for pos, metrics in PROFILE_METRICS.items():
        pos_profiles = {}
        for metric, higher_is_better, label in metrics:
            if metric not in df.columns:
                continue
            t_vals = title[title["pos_group"] == pos][metric].dropna()
            w_vals = weak[weak["pos_group"] == pos][metric].dropna()
            c_vals = current[current["pos_group"] == pos][metric].dropna()

            if t_vals.empty:
                continue

            benchmark = t_vals.mean()  # what winning looks like
            current_val = c_vals.mean() if not c_vals.empty else (w_vals.mean() if not w_vals.empty else benchmark)
            gap = benchmark - current_val

            # Threshold: 75th percentile of title-season values (ambitious but realistic)
            threshold = t_vals.quantile(0.60)

            # Grade current squad on this metric
            if higher_is_better:
                grade = "A" if current_val >= benchmark else (
                        "B" if current_val >= benchmark * 0.9 else (
                        "C" if current_val >= benchmark * 0.75 else "D"))
            else:
                grade = "A" if current_val <= benchmark else (
                        "B" if current_val <= benchmark * 1.1 else (
                        "C" if current_val <= benchmark * 1.25 else "D"))

            pos_profiles[metric] = {
                "label": label,
                "benchmark": round(benchmark, 3),
                "current": round(current_val, 3),
                "gap": round(gap, 3),
                "threshold": round(threshold, 3),
                "grade": grade,
                "higher_is_better": higher_is_better,
            }
        profiles[pos] = pos_profiles
    return profiles


def print_profiles(profiles: dict):
    grade_emoji = {"A": "✓", "B": "~", "C": "!", "D": "✗"}
    pos_names = {"FWD": "FORWARD", "MID": "MIDFIELDER", "DEF": "DEFENDER", "GK": "GOALKEEPER"}

    for pos, metrics in profiles.items():
        print(f"\n{'='*62}")
        print(f"  RECRUITMENT PROFILE — {pos_names.get(pos, pos)}")
        print(f"{'='*62}")
        print(f"  {'Metric':<26} {'Benchmark':>10} {'Current':>10} {'Gap':>8} {'Grade':>6}")
        print(f"  {'-'*60}")
        for m, v in metrics.items():
            arrow = "↑" if v["higher_is_better"] else "↓"
            print(f"  {v['label']:<26} {v['benchmark']:>10.3f} {v['current']:>10.3f} "
                  f"{v['gap']:>+8.3f} {grade_emoji[v['grade']]:>4} {v['grade']}")
        weak_metrics = [m for m, v in metrics.items() if v["grade"] in ("C", "D")]
        if weak_metrics:
            print(f"\n  KEY GAPS: {', '.join(metrics[m]['label'] for m in weak_metrics)}")


def plot_profile_scorecard(profiles: dict):
    """Visual scorecard: grade heatmap for each position."""
    grade_num = {"A": 4, "B": 3, "C": 2, "D": 1}
    rows = []
    for pos, metrics in profiles.items():
        for m, v in metrics.items():
            rows.append({"Position": pos, "Metric": v["label"], "Grade": grade_num[v["grade"]], "Letter": v["grade"]})

    if not rows:
        return

    data = pd.DataFrame(rows)
    pivot = data.pivot_table(index="Metric", columns="Position", values="Grade", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(9, max(6, len(pivot) * 0.5)))
    sns.heatmap(pivot, annot=data.pivot_table(index="Metric", columns="Position", values="Letter", aggfunc="first"),
                fmt="", cmap="RdYlGn", vmin=1, vmax=4, ax=ax,
                cbar_kws={"label": "Grade (A=best, D=worst)", "ticks": [1, 2, 3, 4]})
    ax.set_title("Current Squad Scorecard vs Title-Season Benchmarks\n(2024-25 vs 2021-22 / 2023-24 standards)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel("")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "squad_scorecard.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def plot_recruitment_brief(profiles: dict):
    """
    For each position with ≥1 D or C grades, output a visual recruitment brief
    showing which metrics to target and the gap to fill.
    """
    positions_with_gaps = {
        pos: {m: v for m, v in metrics.items() if v["grade"] in ("C", "D")}
        for pos, metrics in profiles.items()
    }
    positions_with_gaps = {p: m for p, m in positions_with_gaps.items() if m}

    if not positions_with_gaps:
        print("  No significant gaps found.")
        return

    n = len(positions_with_gaps)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6), squeeze=False)
    fig.suptitle("Recruitment Brief — Gaps to Fill per Position",
                 fontsize=14, fontweight="bold")

    pos_names = {"FWD": "Forward", "MID": "Midfielder", "DEF": "Defender", "GK": "Goalkeeper"}

    for ax, (pos, metrics) in zip(axes[0], positions_with_gaps.items()):
        labels = [v["label"] for v in metrics.values()]
        benchmarks = [v["benchmark"] for v in metrics.values()]
        currents   = [v["current"] for v in metrics.values()]
        x = np.arange(len(labels))
        width = 0.35

        bars_b = ax.bar(x - width/2, benchmarks, width, color=RM_GOLD, label="Title benchmark", edgecolor="white")
        bars_c = ax.bar(x + width/2, currents,   width, color=RM_BLUE, label="2024-25 current", edgecolor="white", alpha=0.8)

        # Annotate gap %
        for i, (b, c) in enumerate(zip(benchmarks, currents)):
            pct = (b - c) / abs(b) * 100 if b else 0
            ax.text(i, max(b, c) * 1.03, f"{pct:+.0f}%", ha="center",
                    fontsize=8, fontweight="bold",
                    color="red" if pct > 0 else "green")

        ax.set_title(f"{pos_names.get(pos, pos)}", fontsize=12, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "recruitment_brief.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


def generate_text_brief(profiles: dict) -> str:
    """Generate a plain-text recruitment brief."""
    lines = ["=" * 65,
             "  REAL MADRID — RECRUITMENT BRIEF FOR 2026-27 SEASON",
             "  Based on statistical gaps vs 2021-22 & 2023-24 title seasons",
             "=" * 65]

    pos_names = {"FWD": "FORWARD", "MID": "MIDFIELDER", "DEF": "DEFENDER", "GK": "GOALKEEPER"}

    for pos, metrics in profiles.items():
        gaps = {m: v for m, v in metrics.items() if v["grade"] in ("C", "D")}
        if not gaps:
            lines.append(f"\n{pos_names.get(pos, pos)}: No critical gaps — squad meets benchmark.")
            continue

        lines.append(f"\n{'─'*65}")
        lines.append(f"  POSITION NEEDED: {pos_names.get(pos, pos)}")
        lines.append(f"  Grade: " + ", ".join(f"{v['label']} [{v['grade']}]" for v in gaps.values()))
        lines.append(f"\n  Target profile:")
        for m, v in gaps.items():
            direction = "≥" if v["higher_is_better"] else "≤"
            lines.append(f"    • {v['label']:<28} target {direction} {v['threshold']:.3f}  "
                         f"(current: {v['current']:.3f}, gap: {v['gap']:+.3f})")

    lines.append(f"\n{'='*65}")
    return "\n".join(lines)


def run_profiler(df: pd.DataFrame) -> dict:
    print("  Building recruitment profiles…")
    profiles = build_profiles(df)
    print_profiles(profiles)
    plot_profile_scorecard(profiles)
    plot_recruitment_brief(profiles)
    brief = generate_text_brief(profiles)
    path = os.path.join(OUT_DIR, "recruitment_brief.txt")
    with open(path, "w") as f:
        f.write(brief)
    print(f"\n  Saved text brief: {path}")
    return profiles
