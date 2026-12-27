"""Shared, leakage-aware helpers for the Combine studies."""

import numpy as np
import pandas as pd
from scipy import stats

# WHAT: Declare model inputs centrally; WHY: outcomes must never enter a predictor set.
TRADITIONAL = ["ten_yd_split", "forty", "broad_jump", "combine_weight", "arm_length"]
TRACKING = ["pass_rush_t_5yd_z", "pass_rush_turn_min_speed_z", "pass_rush_turn_depth_z",
            "run_and_club_dur_z", "run_the_hoop_dur_z", "four_bag_dur_z"]
ROLE_TRACKING = ["pass_rush_t_5yd_z", "pass_rush_turn_min_speed_z",
                 "run_and_club_dur_z", "run_the_hoop_dur_z"]
ROLE_TRADITIONAL = ["ten_yd_split", "broad_jump", "combine_weight", "arm_length"]


def load_data():
    # WHAT: Join one row per audited player; WHY: prevent duplicated or missing observations.
    outcomes = pd.read_csv("data_out/outcomes.csv")
    features = pd.read_csv("data_out/features.csv")
    assert outcomes["nfl_id"].is_unique and features["nfl_id"].is_unique
    data = outcomes.merge(features.drop(columns="draft_year"), on="nfl_id", validate="one_to_one")
    assert len(data) == len(outcomes) == len(features)
    feature_names = [c for c in features if c not in ("nfl_id", "draft_year", "drill_group")]
    return data, feature_names


def bh(p_values):
    # WHAT: Adjust finite p-values together; WHY: report the actual tested family.
    p = np.asarray(p_values, dtype=float)
    result = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if len(valid):
        order = valid[np.argsort(p[valid])]
        adjusted = p[order] * len(order) / np.arange(1, len(order) + 1)
        result[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def correlation(x, y, control=None):
    # WHAT: Use complete pairs and rank residuals for partial Spearman; WHY: avoid linear-scale assumptions.
    frame = pd.DataFrame({"x": x, "y": y})
    if control is not None:
        frame["control"] = control
    frame = frame.dropna()
    n = len(frame)
    if n < (4 if control is not None else 3) or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return n, np.nan, np.nan
    if control is None:
        result = stats.spearmanr(frame["x"], frame["y"])
        return n, float(result.statistic), float(result.pvalue)
    ranks = frame.rank().to_numpy()
    design = np.column_stack([np.ones(n), ranks[:, 2]])
    if np.linalg.matrix_rank(design) < 2:
        return n, np.nan, np.nan
    residuals = ranks[:, :2] - design @ np.linalg.lstsq(design, ranks[:, :2], rcond=None)[0]
    if np.any(np.std(residuals, axis=0) < 1e-12):
        return n, np.nan, np.nan
    rho = np.clip(np.corrcoef(residuals.T)[0, 1], -1, 1)
    dof = n - 3
    p = 0.0 if abs(rho) >= 1 else 2 * stats.t.sf(abs(rho) * np.sqrt(dof / (1 - rho * rho)), dof)
    return n, float(rho), float(p)


def interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return tuple(np.quantile(values, [0.025, 0.975])) if len(values) else (np.nan, np.nan)
