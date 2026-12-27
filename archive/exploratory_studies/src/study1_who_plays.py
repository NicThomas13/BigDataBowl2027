"""Study continuous snaps as the primary outcome and binary role as secondary."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

from common import ROLE_TRACKING, ROLE_TRADITIONAL, bh, correlation, interval, load_data
from model_utils import pipeline

# WHAT: Set resampling and model inputs; WHY: expose the small-sample design.
N_REPEATS = 50
N_FOLDS = 5
RANDOM_STATE = 27
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
FEATURE_SETS = {
    "draft_pick": ["draft_pick_filled"],
    "traditional": ROLE_TRADITIONAL,
    "tracking": ROLE_TRACKING,
    "draft_pick_plus_tracking": ["draft_pick_filled"] + ROLE_TRACKING,
}


def main():
    # WHAT: Count role and draft status by cohort; WHY: show the composition of the sample.
    data, features = load_data()
    data = data.loc[data["in_role_analysis"]].reset_index(drop=True)
    assert data["snaps_per_season"].notna().all(), "Missing continuous role outcome"
    Path("notes/results").mkdir(parents=True, exist_ok=True)
    Path("figs").mkdir(exist_ok=True)
    counts = data.groupby("draft_year").agg(n=("nfl_id", "size"), drafted=("drafted", "sum"),
                                             earned_role=("earned_role", "sum"))
    counts["undrafted"] = counts["n"] - counts["drafted"]
    counts["not_earned_role"] = counts["n"] - counts["earned_role"]
    counts.to_csv("notes/results/study1_counts.csv")
    print("Role population counts:\n", counts.to_string())

    # WHAT: Compare medians with two-sided Mann-Whitney tests; WHY: avoid normality assumptions.
    comparisons = []
    for group in ("drafted", "earned_role"):
        for feature in features:
            a = data.loc[data[group], feature].dropna()
            b = data.loc[~data[group], feature].dropna()
            p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) and len(b) else np.nan
            comparisons.append({"group": group, "feature": feature, "n_true": len(a), "n_false": len(b),
                                "median_true": a.median(), "median_false": b.median(), "p": p})
    comparisons = pd.DataFrame(comparisons)
    comparisons["q"] = bh(comparisons["p"])
    comparisons.to_csv("notes/results/study1_group_compare.csv", index=False)

    # WHAT: Correlate continuous snaps with each Combine feature; WHY: the binary cutoff loses information.
    correlations = []
    for feature in features:
        n, rho, p = correlation(data[feature], data["snaps_per_season"])
        correlations.append({"feature": feature, "n": n, "rho": rho, "p": p})
    correlations = pd.DataFrame(correlations)
    correlations["q"] = bh(correlations["p"])
    correlations.sort_values("rho", key=abs, ascending=False).to_csv(
        "notes/results/study1_snaps_correlations.csv", index=False)

    # WHAT: Predict the secondary binary role with stratified splits; WHY: retain a simple 100-snap benchmark.
    y = data["earned_role"].astype(int).to_numpy()
    role_rows = []
    for name, columns in FEATURE_SETS.items():
        aucs = []
        for repeat in range(N_REPEATS):
            splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE + repeat)
            pred = np.full(len(data), np.nan)
            for train, test in splitter.split(data, y):
                model = pipeline(columns, LogisticRegression(max_iter=2000))
                model.fit(data.iloc[train], y[train])
                pred[test] = model.predict_proba(data.iloc[test])[:, 1]
            aucs.append(roc_auc_score(y, pred))
        low, high = interval(aucs)
        role_rows.append({"feature_set": name, "mean_auc": np.mean(aucs),
                          "auc_p025": low, "auc_p975": high, "n": len(data),
                          "n_repeats": N_REPEATS, "n_folds": N_FOLDS})
    role_models = pd.DataFrame(role_rows)
    role_models.to_csv("notes/results/study1_models.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(role_models))
    ax.bar(x, role_models["mean_auc"], color="#326b91")
    ax.vlines(x, role_models["auc_p025"], role_models["auc_p975"], color="black")
    ax.axhline(.5, color="black", linestyle="--", label="chance AUC")
    ax.set_xticks(x, role_models["feature_set"], rotation=20, ha="right")
    ax.set_ylabel("Out-of-fold ROC AUC")
    ax.set_title("Role prediction: repeat-to-repeat split variability")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figs/study1_auc.png", dpi=150)
    plt.close(fig)

    # WHAT: Model the primary continuous-snaps outcome against a mean dummy; WHY: retain all role information.
    target = data["snaps_per_season"].to_numpy()
    snaps_rows = []
    for name, columns in {"mean_dummy": ["draft_pick_filled"], **FEATURE_SETS}.items():
        metrics = []
        for repeat in range(N_REPEATS):
            pred = np.full(len(data), np.nan)
            outer = KFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE + repeat)
            for train, test in outer.split(data):
                if name == "mean_dummy":
                    model = pipeline(columns, DummyRegressor(strategy="mean"))
                else:
                    inner = KFold(N_FOLDS - 1, shuffle=True, random_state=RANDOM_STATE + repeat)
                    model = GridSearchCV(pipeline(columns, Ridge()), {"model__alpha": RIDGE_ALPHAS},
                                         cv=inner, scoring="neg_mean_squared_error")
                model.fit(data.iloc[train], target[train])
                pred[test] = model.predict(data.iloc[test])
            _, rho, _ = correlation(pred, target)
            metrics.append((r2_score(target, pred), mean_absolute_error(target, pred), rho))
        values = np.asarray(metrics)
        low, high = interval(values[:, 0])
        snaps_rows.append({"feature_set": name, "r2_mean": np.mean(values[:, 0]), "r2_p025": low,
                           "r2_p975": high, "mae_mean": np.mean(values[:, 1]),
                           "spearman_mean": np.nanmean(values[:, 2]), "n": len(data),
                           "n_repeats": N_REPEATS, "n_folds": N_FOLDS})
    pd.DataFrame(snaps_rows).to_csv("notes/results/study1_snaps_models.csv", index=False)
    significant = (comparisons["q"] < .10).sum()
    print(f"\nStudy 1: compared {len(features)} Combine features by draft and role; "
          f"{significant} tests had FDR q < 0.10.")
    print("Primary: continuous snaps cross-validated R²:\n",
          pd.DataFrame(snaps_rows)[["feature_set", "r2_mean"]].to_string(index=False))
    print("Secondary: binary role cross-validated AUCs:\n",
          role_models[["feature_set", "mean_auc"]].to_string(index=False))
    pick = role_models.set_index("feature_set").loc["draft_pick", "mean_auc"]
    added = role_models.set_index("feature_set").loc["draft_pick_plus_tracking", "mean_auc"]
    print(f"Tracking {'improved' if added > pick else 'did not improve'} mean AUC over draft pick "
          f"({added:.3f} versus {pick:.3f}); this comparison is exploratory.")
    print("Repeat intervals reflect split variability, not confidence intervals; associations are not causal.")


if __name__ == "__main__":
    main()
