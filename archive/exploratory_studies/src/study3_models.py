"""Predict pressure with weighted, nested, out-of-fold models. Run from project root."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.tree import DecisionTreeRegressor

from common import TRACKING, TRADITIONAL, correlation, interval, load_data
from model_utils import pipeline

# WHAT: Declare the small models and resampling plan; WHY: prevent outcome-driven feature selection.
PRIMARY_OUTCOME = "pressure_rate"
N_REPEATS = 50
N_FOLDS = 5
RANDOM_STATE = 27
RIDGE_ALPHAS = [1.0, 100.0, 10000.0]
INNER_FOLDS = 3
PERMUTATION_REPEATS = 5
FEATURE_SETS = {
    "baseline_pick": ["draft_pick_filled"],
    "baseline_athletic": ["ngs_athleticism_score"],
    "traditional": TRADITIONAL,
    "tracking": TRACKING,
    "tracking_plus_traditional": TRACKING + TRADITIONAL,
}
MODEL_NAMES = ["linear", "ridge", "lasso", "random_forest", "bagging", "gradient_boosting"]


def estimator(name, seed, alpha=None):
    # WHAT: Construct deliberately regularized estimators; WHY: only 42 players are available.
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    if name == "linear":
        return LinearRegression()
    if name == "ridge":
        return Ridge(alpha=alpha)
    if name == "lasso":
        return Lasso(alpha=0.001, max_iter=10000, random_state=seed)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=4,
                                     random_state=seed, n_jobs=1)
    if name == "bagging":
        tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=4, random_state=seed)
        return BaggingRegressor(estimator=tree, n_estimators=100, random_state=seed, n_jobs=1)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(max_depth=2, learning_rate=.05, n_estimators=200,
                                         random_state=seed)
    raise ValueError(f"Unknown model: {name}")


def fit_model(name, columns, X, y, weights, seed):
    # WHAT: Select Ridge alpha with weighted inner out-of-fold error; WHY: the outer test stays untouched.
    alpha = None
    if name == "ridge":
        inner = list(KFold(INNER_FOLDS, shuffle=True, random_state=seed).split(X))
        losses = []
        for candidate in RIDGE_ALPHAS:
            predictions = np.full(len(X), np.nan)
            for train, test in inner:
                model = pipeline(columns, estimator(name, seed, candidate))
                model.fit(X.iloc[train], y[train], model__sample_weight=weights[train])
                predictions[test] = model.predict(X.iloc[test])
            losses.append(mean_squared_error(y, predictions, sample_weight=weights))
        alpha = RIDGE_ALPHAS[int(np.argmin(losses))]
    model = pipeline(columns, estimator(name, seed, alpha))
    model.fit(X, y, model__sample_weight=weights)
    return model


def metrics(y, pred, weights):
    # WHAT: Score all held-out players together; WHY: fold-level R² is unstable and undefined for LOO.
    _, rho, _ = correlation(pred, y)
    return (r2_score(y, pred, sample_weight=weights),
            mean_absolute_error(y, pred, sample_weight=weights), rho)


def evaluate(name, columns, data, y, weights, cv_kind):
    # WHAT: Predict each player once per split repeat, or once in LOO; WHY: no fitted-player scoring.
    all_metrics = []
    repeats = N_REPEATS if cv_kind == "repeated_kfold" else 1
    for repeat in range(repeats):
        seed = RANDOM_STATE + repeat
        splits = (KFold(N_FOLDS, shuffle=True, random_state=seed).split(data)
                  if cv_kind == "repeated_kfold" else LeaveOneOut().split(data))
        predictions = np.full(len(data), np.nan)
        for train, test in splits:
            model = fit_model(name, columns, data.iloc[train], y[train], weights[train], seed)
            predictions[test] = model.predict(data.iloc[test])
        all_metrics.append(metrics(y, predictions, weights))
    scores = np.asarray(all_metrics)
    lo, hi = interval(scores[:, 0]) if repeats > 1 else (np.nan, np.nan)
    return {"cv": cv_kind, "r2_mean": np.mean(scores[:, 0]), "r2_p025": lo, "r2_p975": hi,
            "mae_mean": np.mean(scores[:, 1]), "spearman_mean": np.nanmean(scores[:, 2]),
            "n": len(data), "n_repeats": repeats, "n_folds": N_FOLDS if repeats > 1 else len(data)}


def permutation_importance(name, columns, data, y, weights):
    # WHAT: Shuffle one test-fold input at a time after fitting; WHY: importance stays out-of-fold.
    rows = []
    for repeat in range(N_REPEATS):
        seed = RANDOM_STATE + repeat
        rng = np.random.default_rng(seed)
        baseline = np.full(len(data), np.nan)
        shuffled = {col: np.full((PERMUTATION_REPEATS, len(data)), np.nan) for col in columns}
        for train, test in KFold(N_FOLDS, shuffle=True, random_state=seed).split(data):
            model = fit_model(name, columns, data.iloc[train], y[train], weights[train], seed)
            heldout = data.iloc[test].copy()
            baseline[test] = model.predict(heldout)
            for col in columns:
                raw = col[:-2] if col.endswith("_z") else col
                for permutation in range(PERMUTATION_REPEATS):
                    changed = heldout.copy()
                    changed[raw] = rng.permutation(changed[raw].to_numpy())
                    shuffled[col][permutation, test] = model.predict(changed)
        base_mse = mean_squared_error(y, baseline, sample_weight=weights)
        for col in columns:
            for pred in shuffled[col]:
                rows.append({"feature": col, "repeat": repeat,
                             "increase_weighted_mse": mean_squared_error(y, pred, sample_weight=weights) - base_mse})
    raw_results = pd.DataFrame(rows)
    summary = raw_results.groupby("feature")["increase_weighted_mse"].agg(
        mean_increase_weighted_mse="mean", p025=lambda x: x.quantile(.025),
        p975=lambda x: x.quantile(.975)).reset_index()
    return summary.sort_values("mean_increase_weighted_mse", ascending=False)


def main():
    # WHAT: Keep complete outcomes and positive audited exposure weights; WHY: weighted fits need both.
    data, _ = load_data()
    data = data.loc[data["in_pressure_analysis"]].reset_index(drop=True)
    assert data[PRIMARY_OUTCOME].notna().all()
    assert data["rush_weight"].notna().all() and (data["rush_weight"] > 0).all()
    y = data[PRIMARY_OUTCOME].to_numpy()
    weights = data["rush_weight"].to_numpy()
    Path("notes/results").mkdir(parents=True, exist_ok=True)
    Path("figs").mkdir(exist_ok=True)
    rows = []

    # WHAT: Compare every prespecified model/feature set and a mean dummy; WHY: establish honest baselines.
    combinations = [("mean_dummy", "dummy", ["draft_pick_filled"])]
    combinations += [(feature_set, name, columns) for feature_set, columns in FEATURE_SETS.items()
                     for name in MODEL_NAMES]
    for feature_set, name, columns in combinations:
        for cv_kind in ("repeated_kfold", "leave_one_out"):
            result = evaluate(name, columns, data, y, weights, cv_kind)
            rows.append({"feature_set": feature_set, "model": name, **result})
        print(f"Finished {feature_set} / {name}", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv("notes/results/study3_models.csv", index=False)

    # WHAT: Display repeated-CV R² and split percentiles; WHY: show weak or negative out-of-sample results.
    plotted = results.loc[results["cv"].eq("repeated_kfold")].sort_values("r2_mean")
    fig, ax = plt.subplots(figsize=(11, max(7, len(plotted) * .28)))
    positions = np.arange(len(plotted))
    ax.hlines(positions, plotted["r2_p025"], plotted["r2_p975"])
    ax.plot(plotted["r2_mean"], positions, "o", markersize=3)
    ax.set_yticks(positions, plotted["feature_set"] + " / " + plotted["model"], fontsize=7)
    ax.axvline(0, color="black", linestyle="--")
    ax.set_xlabel("Weighted out-of-fold R²")
    ax.set_title("Pressure prediction: split-to-split 2.5–97.5% interval")
    fig.tight_layout()
    fig.savefig("figs/study3_model_compare.png", dpi=150)
    plt.close(fig)

    # WHAT: Select the best tracking-only model and permute held-out features; WHY: describe its reliance.
    tracking_results = results.loc[results["feature_set"].eq("tracking")
                                   & results["cv"].eq("repeated_kfold")]
    best = tracking_results.sort_values("r2_mean", ascending=False).iloc[0]
    importance = permutation_importance(best["model"], FEATURE_SETS["tracking"], data, y, weights)
    importance.insert(0, "model", best["model"])
    importance.to_csv("notes/results/study3_permutation_importance.csv", index=False)
    baseline = results.loc[results["feature_set"].eq("mean_dummy")
                           & results["cv"].eq("repeated_kfold"), "r2_mean"].iloc[0]
    print(f"\nStudy 3: compared weighted held-out pressure predictions across six models and five "
          f"feature sets. Best tracking-only model: {best['model']}, R²={best['r2_mean']:.3f}; "
          f"mean dummy R²={baseline:.3f}.")
    print("Tracking " + ("exceeded" if best["r2_mean"] > baseline else "did not exceed")
          + " the mean dummy on average; R² below zero also misses the overall-mean reference.")
    print("R² and MAE are rush-weighted; Spearman is unweighted. Split intervals are not confidence intervals.")
    print("Best-model selection and its permutation importance are exploratory, not independently validated.")


if __name__ == "__main__":
    main()
