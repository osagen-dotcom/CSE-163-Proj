"""
Stability analysis and second-barrier comparison for the King County
older-adult barriers project.

Question 1 validity check: every tract's limited English share and hearing
difficulty share is redrawn N_DRAWS times from a normal distribution whose
center is the estimate and whose standard error is the margin of error
divided by 1.645 (the Census margins are at the 90% level). In every draw
the top quartile of both measures is recomputed, and a tract's stability is
the fraction of draws in which it is in the top quartile on both. The two
tables are assumed to be independent of each other.

Question 4: tracts are scored by their average percentile rank, first on
the two original measures and then with the Medicare-only share added as a
third measure. The top quartile of each score is compared to show which
tracts enter and which leave the highest priority group.

Run with:  python3 analysis.py   (needs CENSUS_API_KEY the first time only)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
import pandas as pd

import acs_data

N_DRAWS = 1000
SEED = 163
Z_90 = 1.645
STABLE_CUTOFF = 0.8
HALF = 0.5
FIG_DIR = "figures"
RESULT_DIR = "results"
TWO_MEASURES = ["limited_share", "hearing_share"]
THREE_MEASURES = TWO_MEASURES + ["medicare_only_share"]


def standard_errors(moe):
    """Returns standard errors for margins of error at the 90% level."""
    return np.asarray(moe, dtype=float) / Z_90


def top_quartile_flags(values):
    """
    Returns a boolean array that is True where the value is at or above the
    75th percentile of the non-missing values. Missing values are never
    flagged.
    """
    values = np.asarray(values, dtype=float)
    cutoff = np.nanquantile(values, 0.75)
    return values >= cutoff


def draw_shares(estimate, se, rng):
    """
    Returns one random draw of every tract's share, kept between 0 and 1.
    Missing estimates or standard errors stay missing.
    """
    estimate = np.asarray(estimate, dtype=float)
    draw = estimate + se * rng.standard_normal(len(estimate))
    return np.clip(draw, 0, 1)


def simulate_stability(limited, limited_moe, hearing, hearing_moe,
                       n_draws=N_DRAWS, seed=SEED):
    """
    Returns, for every tract, the fraction of the n_draws random draws in
    which it is in the top quartile of both measures.
    """
    rng = np.random.default_rng(seed)
    limited_se = standard_errors(limited_moe)
    hearing_se = standard_errors(hearing_moe)
    counts = np.zeros(len(limited))
    for _ in range(n_draws):
        lim_draw = draw_shares(limited, limited_se, rng)
        hear_draw = draw_shares(hearing, hearing_se, rng)
        counts += top_quartile_flags(lim_draw) & top_quartile_flags(hear_draw)
    return counts / n_draws


def composite_flags(frame, columns):
    """
    Returns a boolean array flagging the top quartile of the average
    percentile rank of the given columns. A tract missing any column is
    never flagged.
    """
    percentiles = frame[columns].rank(pct=True)
    score = percentiles.mean(axis=1, skipna=False)
    return top_quartile_flags(score.to_numpy())


def compare_flags(before, after):
    """
    Returns (entering, leaving): tracts flagged only after, and tracts
    flagged only before.
    """
    before = np.asarray(before, dtype=bool)
    after = np.asarray(after, dtype=bool)
    return after & ~before, before & ~after


def run_analysis(data, n_draws=N_DRAWS):
    """
    Returns a copy of the tract data with the point-estimate flag, the
    stability score and the Question 4 flags added as columns.
    """
    result = data.copy()
    result["both_top"] = (top_quartile_flags(result["limited_share"])
                          & top_quartile_flags(result["hearing_share"]))
    result["stability"] = simulate_stability(
        result["limited_share"], result["limited_share_moe"],
        result["hearing_share"], result["hearing_share_moe"], n_draws)
    result["score2_top"] = composite_flags(result, TWO_MEASURES)
    result["score3_top"] = composite_flags(result, THREE_MEASURES)
    result["enters"], result["leaves"] = compare_flags(
        result["score2_top"], result["score3_top"])
    return result


def summarize_stability(result):
    """Prints the Question 1 results and returns the flagged tracts."""
    flagged = result[result["both_top"]].sort_values(
        "stability", ascending=False)
    stable = int((flagged["stability"] >= STABLE_CUTOFF).sum())
    middle = int(((flagged["stability"] >= HALF)
                  & (flagged["stability"] < STABLE_CUTOFF)).sum())
    unstable = int((flagged["stability"] < HALF).sum())
    outside = result[~result["both_top"] & (result["stability"] >= HALF)]
    print(f"Tracts in the top quartile on both measures: {len(flagged)}")
    print(f"  stability >= {STABLE_CUTOFF}: {stable}")
    print(f"  stability {HALF} to {STABLE_CUTOFF}: {middle}")
    print(f"  stability < {HALF}: {unstable}")
    print("  median stability of the flagged tracts:",
          round(float(flagged["stability"].median()), 3))
    print("Tracts not flagged by the point estimates but in the top "
          f"quartile in at least half of the draws: {len(outside)}")
    print("\nFlagged tracts, most stable first:")
    columns = ["GEOID", "pop65", "limited_share", "limited_share_moe",
               "hearing_share", "hearing_share_moe", "stability"]
    print(flagged[columns].round(3).to_string(index=False))
    return flagged


def summarize_second_barrier(result):
    """Prints the Question 4 comparison."""
    both = int(result["both_top"].sum())
    all_three = int((result["both_top"]
                     & top_quartile_flags(result["medicare_only_share"]))
                    .sum())
    print("\nQuestion 4: adding the Medicare-only share as a third measure")
    print("  tracts in the top quartile of the two-measure score:",
          int(result["score2_top"].sum()))
    print("  tracts in the top quartile of the three-measure score:",
          int(result["score3_top"].sum()))
    print("  tracts that enter the top group:", int(result["enters"].sum()))
    print("  tracts that leave the top group:", int(result["leaves"].sum()))
    print(f"  of the {both} tracts in the top quartile on both original "
          f"measures, {all_three} are also in the top quartile of "
          "Medicare-only share")
    for label, column in [("Entering", "enters"), ("Leaving", "leaves")]:
        print(f"\n{label} tracts:")
        print(result.loc[result[column], ["GEOID", "NAME"]]
              .to_string(index=False))


def plot_stability_map(result):
    """Map of stability with the point-estimate flagged tracts outlined."""
    fig, ax = plt.subplots(figsize=(7, 8))
    result.plot(ax=ax, color="lightgrey")
    shown = result[result["stability"] > 0]
    shown.plot(column="stability", ax=ax, legend=True, cmap="viridis",
               vmin=0, vmax=1)
    result[result["both_top"]].boundary.plot(
        ax=ax, color="red", linewidth=0.8)
    ax.set_title("Share of 1,000 draws in which a tract is in the top "
                 "quartile on both measures\n(red outline: flagged by the "
                 "point estimates)", fontsize=9)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "map_stability.png"), dpi=200)
    plt.close(fig)


def plot_stability_hist(result):
    """Histogram of stability for the point-estimate flagged tracts."""
    flagged = result[result["both_top"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(flagged["stability"], bins=20, range=(0, 1))
    ax.axvline(STABLE_CUTOFF, color="red", ls="--")
    ax.set_xlabel("Stability (share of draws in the top quartile on both)")
    ax.set_ylabel("Number of tracts")
    ax.set_title("Stability of the tracts flagged by the point estimates")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "hist_stability.png"), dpi=200)
    plt.close(fig)


def plot_second_barrier_map(result):
    """Map of tracts that stay in, enter or leave the top group."""
    fig, ax = plt.subplots(figsize=(7, 8))
    result.plot(ax=ax, color="lightgrey")
    groups = [
        ("Stay in top group", result["score2_top"] & result["score3_top"],
         "tab:blue"),
        ("Enter with Medicare measure", result["enters"], "tab:orange"),
        ("Leave with Medicare measure", result["leaves"], "tab:red"),
    ]
    handles = []
    for label, mask, color in groups:
        result[mask].plot(ax=ax, color=color)
        handles.append(Patch(color=color, label=label))
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    ax.set_title("Top group before and after adding the Medicare-only "
                 "share", fontsize=9)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "map_second_barrier.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    result = run_analysis(acs_data.load_joined())
    summarize_stability(result)
    summarize_second_barrier(result)
    plot_stability_map(result)
    plot_stability_hist(result)
    plot_second_barrier_map(result)
    table = pd.DataFrame(result.drop(columns="geometry"))
    table.to_csv(os.path.join(RESULT_DIR, "tract_results.csv"), index=False)
    print(f"\nFigures saved to {FIG_DIR}/ and the full table to "
          f"{RESULT_DIR}/tract_results.csv")


if __name__ == "__main__":
    main()
