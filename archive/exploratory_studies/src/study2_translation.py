"""Relate Combine features to NFL pressure and get-off. Run from project root."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import bh, correlation, load_data

# WHAT: Name the outcomes and reporting threshold; WHY: make the tested family explicit.
OUTCOMES = ["pressure_rate", "median_get_off"]
PRIMARY_OUTCOME = "pressure_rate"
Q_THRESHOLD = 0.10
RANDOM_STATE = 27


def main():
    # WHAT: Keep the audited pressure sample; WHY: role nonplayers cannot have pressure rates.
    data, features = load_data()
    data = data.loc[data["in_pressure_analysis"]].copy()
    Path("notes/results").mkdir(parents=True, exist_ok=True)
    Path("figs").mkdir(exist_ok=True)
    rows = []
    for feature in features:
        for outcome in OUTCOMES:
            for method in ("spearman", "partial_draft_pick"):
                control = data["draft_pick_filled"] if method == "partial_draft_pick" else None
                n, rho, p = correlation(data[feature], data[outcome], control)
                rows.append({"feature": feature, "outcome": outcome, "method": method,
                             "n": n, "rho": rho, "p": p})
    results = pd.DataFrame(rows)
    # WHAT: Correct all raw and partial tests across both outcomes together; WHY: avoid selective families.
    results["q"] = bh(results["p"])
    results = results.sort_values("rho", key=abs, ascending=False, na_position="last")
    results.to_csv("notes/results/study2_correlations.csv", index=False)

    # WHAT: Plot unadjusted correlations and q markers; WHY: show direction and multiplicity together.
    simple = results.loc[results["method"].eq("spearman")]
    matrix = simple.pivot(index="feature", columns="outcome", values="rho").reindex(columns=OUTCOMES)
    q = simple.pivot(index="feature", columns="outcome", values="q").reindex(index=matrix.index, columns=OUTCOMES)
    fig, ax = plt.subplots(figsize=(7, max(8, len(matrix) * .22)))
    image = ax.imshow(matrix.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(OUTCOMES)), OUTCOMES)
    ax.set_yticks(range(len(matrix)), matrix.index, fontsize=6)
    for i, j in np.argwhere(q.to_numpy() < Q_THRESHOLD):
        ax.text(j, i, "*", ha="center", va="center", color="black", fontsize=9)
    ax.set_title("Spearman rho (* FDR q < 0.10)")
    fig.colorbar(image, ax=ax, label="rho")
    fig.tight_layout()
    fig.savefig("figs/study2_heatmap.png", dpi=150)
    plt.close(fig)

    # WHAT: Show top absolute raw pressure correlations, with rush exposure as point size; WHY: inspect outliers.
    ranked = simple.loc[simple["outcome"].eq(PRIMARY_OUTCOME) & simple["rho"].notna()]
    top = ranked.head(4)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    colors = {year: color for year, color in zip(sorted(data["draft_year"].unique()),
                                                  ["#2671a6", "#d46628", "#3b9154"])}
    for ax, (_, row) in zip(axes.flat, top.iterrows()):
        subset = data.dropna(subset=[row["feature"], PRIMARY_OUTCOME])
        for year, group in subset.groupby("draft_year"):
            ax.scatter(group[row["feature"]], group[PRIMARY_OUTCOME],
                       s=20 + 100 * group["rush_weight"] / data["rush_weight"].max(),
                       alpha=.7, color=colors[year], label=str(year))
            for player in group.itertuples():
                ax.annotate(player.name, (getattr(player, row["feature"]), getattr(player, PRIMARY_OUTCOME)),
                            fontsize=5, alpha=.8)
        ax.set_xlabel(row["feature"])
        ax.set_ylabel(PRIMARY_OUTCOME)
        ax.set_title(f"rho={row['rho']:.2f}, q={row['q']:.3f}")
        ax.legend(title="Draft year", fontsize=7)
    fig.tight_layout()
    fig.savefig("figs/study2_top_scatter.png", dpi=150)
    plt.close(fig)

    # WHAT: Recalculate top-five associations in each draft year; WHY: expose cohort instability.
    stability = []
    for feature in ranked.head(5)["feature"]:
        for year, group in data.groupby("draft_year"):
            n, rho, p = correlation(group[feature], group[PRIMARY_OUTCOME])
            stability.append({"feature": feature, "draft_year": year, "n": n, "rho": rho, "p": p})
    stability = pd.DataFrame(stability)
    stability.to_csv("notes/results/study2_stability.csv", index=False)
    print("Top-feature year-by-year stability:\n", stability.to_string(index=False))
    significant = results.loc[results["q"] < Q_THRESHOLD]
    print(f"\nStudy 2: tested raw and draft-adjusted rank associations for {len(features)} features "
          f"against two outcomes; {len(significant)} tests had q < {Q_THRESHOLD}.")
    print("Top associations are exploratory and year-specific estimates can be unstable.")


if __name__ == "__main__":
    main()
