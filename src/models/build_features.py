"""Extract Combine-only features. Run from the project root."""

from pathlib import Path

import numpy as np
import pandas as pd

# WHAT: Set trimming and drill definitions; WHY: expose the choices analysts may revisit.
START_SPEED = 1.0
START_PAD_SECONDS = 0.2
ANCHOR_DISTANCE = 2.0
FRAME_SECONDS = 0.1
FRAME_TOLERANCE = 0.01
DRILLS = {
    "PASS_RUSH_DRILL": "pass_rush",
    "RUN_AND_CLUB_DRILL": "run_and_club",
    "RUN_THE_HOOP_DRILL": "run_the_hoop",
    "FOUR_BAG_AGILITY_DRILL": "four_bag",
    "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "front_start_wave",
    "BODY_CONTROL_DRILL": "body_control",
}
TRADITIONAL = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical",
               "broad_jump", "combine_weight", "arm_length", "ngs_athleticism_score"]
PASS_FEATURES = ["t_2yd", "t_5yd", "v_1s", "vmax_4s", "turn_depth",
                 "turn_time", "turn_speed", "turn_min_speed"]


def rep_features(event):
    # WHAT: Sort and trim one rep to actual motion; WHY: standing frames distort timing.
    event = event.sort_values("time").copy()
    assert event["nfl_id"].nunique() == 1 and event["drill_name"].nunique() == 1
    times = (event["time"] - event["time"].iloc[0]).dt.total_seconds().to_numpy()
    assert np.all(np.abs(np.diff(times) - FRAME_SECONDS) <= FRAME_TOLERANCE), (
        f"Unexpected frame spacing: {event['event_id'].iloc[0]}")
    moving = np.flatnonzero(event["s"].to_numpy() > START_SPEED)
    if not len(moving):
        raise ValueError(f"No moving frames in event {event['event_id'].iloc[0]}")
    start = max(0, moving[0] - round(START_PAD_SECONDS / FRAME_SECONDS))
    event = event.iloc[start:moving[-1] + 1]
    t = times[start:moving[-1] + 1] - times[start]
    speed = event["s"].to_numpy()
    if event["drill_name"].iloc[0] != "PASS_RUSH_DRILL":
        return {"dur": t[-1], "vmean": np.mean(speed), "vmax": np.max(speed),
                "amax": event["a"].max()}

    # WHAT: Align the 2-yard anchor and mirror the finish; WHY: compare both bend directions.
    x = event["x"].to_numpy() - event["x"].iloc[0]
    y = event["y"].to_numpy() - event["y"].iloc[0]
    anchors = np.flatnonzero(np.hypot(x, y) >= ANCHOR_DISTANCE)
    if not len(anchors):
        raise ValueError(f"No 2-yard anchor in event {event['event_id'].iloc[0]}")
    anchor = anchors[0]
    beta = np.arctan2(x[anchor], y[anchor])
    xr = x * np.cos(beta) - y * np.sin(beta)
    yr = x * np.sin(beta) + y * np.cos(beta)
    heading = (event["dir"].to_numpy() - np.degrees(beta)) % 360
    if xr[-1] < 0:
        heading = (-heading) % 360
    angle = np.abs((heading + 180) % 360 - 180)

    # WHAT: Interpolate distance/time and speed at fixed landmarks; WHY: frames are 0.1 s apart.
    distance = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    result = {}
    for d in (2, 5):
        result[f"t_{d}yd"] = np.interp(d, distance, t) if distance[-1] >= d else np.nan
    result["v_1s"] = np.interp(1, t, speed) if t[-1] >= 1 else np.nan
    result["vmax_4s"] = np.max(speed[t <= 4])
    # Ignore pre-anchor headings: low-speed and pre-anchor directions are not the bend.
    turning = np.flatnonzero((np.arange(len(t)) >= anchor) & (angle >= 45))
    if len(turning):
        i = turning[0]
        result.update(turn_depth=yr[i], turn_time=t[i], turn_speed=speed[i])
    else:
        result.update(turn_depth=np.nan, turn_time=np.nan, turn_speed=np.nan)
    bend = (np.arange(len(t)) >= anchor) & (angle >= 15) & (angle <= 75)
    result["turn_min_speed"] = np.min(speed[bend]) if bend.any() else np.nan
    return result


def main():
    # WHAT: Read only audited players and player tracking; WHY: football rows are not reps.
    audit = pd.read_csv("notes/population_audit.csv")
    role = audit.loc[audit["in_role_analysis"], ["nfl_id", "draft_year"]].copy()
    assert role["nfl_id"].is_unique
    cols = ["event_id", "nfl_id", "entity_type", "time", "drill_type",
            "drill_name", "attempt", "x", "y", "s", "a", "dir"]
    tracking = pd.read_csv("data/combine_tracking.csv", usecols=cols, parse_dates=["time"])
    tracking = tracking.loc[tracking["nfl_id"].isin(role["nfl_id"])
                            & tracking["entity_type"].eq("PLAYER")].copy()
    lb_ids = tracking.loc[tracking["drill_type"].eq("SKILL_DRILLS_LB"), "nfl_id"].unique()
    role["drill_group"] = np.where(role["nfl_id"].isin(lb_ids), "LB", "DL")
    tracking = tracking.loc[tracking["drill_name"].isin(DRILLS)]

    # WHAT: Compute a row per event, then average reps per player; WHY: players are independent units.
    rows = []
    for event_id, event in tracking.groupby("event_id", sort=False):
        assert event["attempt"].nunique() == 1, f"Mixed attempts: {event_id}"
        values = rep_features(event)
        prefix = DRILLS[event["drill_name"].iloc[0]]
        rows.append({"nfl_id": event["nfl_id"].iloc[0], "drill": prefix, **values})
    reps = pd.DataFrame(rows)
    features = role.copy()
    tracking_features = []
    for prefix in DRILLS.values():
        names = PASS_FEATURES if prefix == "pass_rush" else ["dur", "vmean", "vmax", "amax"]
        subset = reps.loc[reps["drill"].eq(prefix)]
        if subset.empty:
            summary = pd.DataFrame(columns=["nfl_id"] + names + ["n_attempts"])
        else:
            summary = subset.groupby("nfl_id")[names].mean().reset_index()
            counts = subset.groupby("nfl_id").size().rename("n_attempts").reset_index()
            summary = summary.merge(counts, on="nfl_id", validate="one_to_one")
        summary = summary.rename(columns={name: f"{prefix}_{name}" for name in names}
                                 | {"n_attempts": f"n_attempts_{prefix}"})
        features = features.merge(summary, on="nfl_id", how="left", validate="one_to_one")
        features[f"n_attempts_{prefix}"] = features[f"n_attempts_{prefix}"].fillna(0).astype(int)
        tracking_features.extend(f"{prefix}_{name}" for name in names)
    assert (features["n_attempts_pass_rush"] > 0).all(), "Missing pass-rush drill"
    combine = pd.read_csv("data/combine_results.csv", usecols=["nfl_id"] + TRADITIONAL)
    features = features.merge(combine, on="nfl_id", how="left", validate="one_to_one")

    # WHAT: Standardize tracking within year and drill group; WHY: setups may differ.
    # Singleton/constant groups have undefined standard deviation, not an invented zero score.
    groups = features.groupby(["draft_year", "drill_group"])
    for col in tracking_features:
        mean = groups[col].transform("mean")
        std = groups[col].transform("std").replace(0, np.nan)
        features[f"{col}_z"] = (features[col] - mean) / std
    assert len(features) == len(role) and features["nfl_id"].is_unique
    Path("data_out").mkdir(exist_ok=True)
    Path("notes/results").mkdir(parents=True, exist_ok=True)
    features.to_csv("data_out/features.csv", index=False)
    feature_cols = [c for c in features if c not in ("nfl_id", "draft_year", "drill_group")]
    pd.DataFrame({"feature": feature_cols, "non_null": features[feature_cols].count().values,
                  "total": len(features)}).to_csv("notes/results/feature_coverage.csv", index=False)
    print(f"Saved features for {len(features)} players; LB group: {len(lb_ids)}.")


if __name__ == "__main__":
    main()
