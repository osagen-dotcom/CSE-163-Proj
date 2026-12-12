"""
Exploratory data analysis for the King County older-adult barriers project.

Prints the dataset size, missingness and summary statistics of the variables
of interest, and saves four figures to figures/: histograms of the two
barrier shares, a scatter plot of limited English against hearing
difficulty, choropleth maps of both, and the size of the margins of error.

Run with:  python eda.py
"""

import os

import matplotlib.pyplot as plt

import acs_data

FIG_DIR = "figures"
VARIABLES = [
    "pop65",
    "limited_share",
    "hearing_share",
    "medicare_only_share",
    "medicare_medicaid_share",
]
GROUP_SHARES = [
    "limited_spanish_share",
    "limited_indo_european_share",
    "limited_asian_pacific_share",
    "limited_other_share",
]


def describe_dataset(gdf):
    """Prints size, columns, missingness and summary statistics."""
    rows, cols = gdf.shape
    print(f"Joined dataset: {rows} rows (census tracts) x {cols} columns")
    print("\nMissing values in the variables of interest:")
    missing = gdf[VARIABLES + GROUP_SHARES].isna().sum()
    print(missing.to_frame("n_missing").assign(
        pct=(missing / rows * 100).round(1)))
    print("\nTracts with zero adults 65+ in B16004:",
          int((gdf["pop65"] == 0).sum()))
    print("Tracts with fewer than 50 adults 65+:",
          int((gdf["pop65"] < 50).sum()))
    print("\nSummary statistics:")
    print(gdf[VARIABLES + GROUP_SHARES].describe().round(3).T)


def plot_histograms(gdf):
    """Histograms of the limited-English and hearing-difficulty shares."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(gdf["limited_share"].dropna(), bins=30)
    axes[0].set_title("Adults 65+ speaking English less than 'very well'")
    axes[0].set_xlabel("Share of adults 65+ in tract")
    axes[0].set_ylabel("Number of tracts")
    axes[1].hist(gdf["hearing_share"].dropna(), bins=30)
    axes[1].set_title("Adults 65+ with hearing difficulty")
    axes[1].set_xlabel("Share of adults 65+ in tract")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "hist_shares.png"), dpi=200)
    plt.close(fig)


def plot_scatter(gdf):
    """Scatter of the two shares with the top-quartile cutoffs."""
    data = gdf.dropna(subset=["limited_share", "hearing_share"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(data["limited_share"], data["hearing_share"], s=10, alpha=0.6)
    ax.axvline(data["limited_share"].quantile(0.75), color="red", ls="--")
    ax.axhline(data["hearing_share"].quantile(0.75), color="red", ls="--")
    ax.set_xlabel("Limited English share (adults 65+)")
    ax.set_ylabel("Hearing difficulty share (adults 65+)")
    ax.set_title("Tracts by limited English and hearing difficulty")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "scatter_barriers.png"), dpi=200)
    plt.close(fig)


def plot_maps(gdf):
    """Side-by-side choropleth maps of the two shares."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    titles = {
        "limited_share": "Limited English, adults 65+",
        "hearing_share": "Hearing difficulty, adults 65+",
    }
    for ax, (col, title) in zip(axes, titles.items()):
        gdf.plot(column=col, ax=ax, legend=True, cmap="viridis",
                 missing_kwds={"color": "lightgrey"})
        ax.set_title(title)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "maps_shares.png"), dpi=200)
    plt.close(fig)


def plot_moe(gdf):
    """Margin of error against estimate for both shares."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, label in [
        (axes[0], "limited_share", "Limited English share"),
        (axes[1], "hearing_share", "Hearing difficulty share"),
    ]:
        ax.scatter(gdf[col], gdf[f"{col}_moe"], s=10, alpha=0.6)
        ax.set_xlabel(label)
        ax.set_ylabel("Margin of error (90%)")
        ax.set_title(f"{label}: estimate vs. margin of error")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "moe_vs_estimate.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    gdf = acs_data.load_joined()
    describe_dataset(gdf)

    both = (acs_data.top_quartile(gdf["limited_share"])
            & acs_data.top_quartile(gdf["hearing_share"]))
    print("\nTracts in the top quartile on both measures (point estimates):",
          int(both.sum()))

    plot_histograms(gdf)
    plot_scatter(gdf)
    plot_maps(gdf)
    plot_moe(gdf)
    print(f"\nFigures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
