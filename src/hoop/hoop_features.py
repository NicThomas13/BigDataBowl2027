"""
Run-the-hoop drill features (Combine tracking, role-population players only).
Run from the project root:  python src/hoop/hoop_features.py
Reads data/combine_tracking.csv and data_out/outcomes.csv (only for the player list); no NFL outcome is used.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)  # so every relative path below works wherever Python was started
START_SPEED = 1.0  # yd/s: a rep runs from the first to the last frame faster than this (same as run-and-club)
DRILL = "RUN_THE_HOOP_DRILL"
FIG_DIR = Path("figs/hoop")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_reps():
    """WHAT: read every hoop rep of the 60 role players, sorted by time. WHY: the file has no frame id, so time order is the frame order."""
    players = pd.read_csv("data_out/outcomes.csv", usecols=["nfl_id", "name", "draft_year"])
    cols = ["event_id", "nfl_id", "entity_type", "time", "drill_name", "x", "y", "s", "draft_year"]
    t = pd.read_csv("data/combine_tracking.csv", usecols=cols, parse_dates=["time"])
    t = t[(t["drill_name"] == DRILL) & (t["entity_type"] == "PLAYER") & t["nfl_id"].isin(players["nfl_id"])]
    return players, t.sort_values(["event_id", "time"])


def trim(ev):
    """WHAT: keep the frames from the first to the last one faster than START_SPEED. WHY: cuts the standing time before and after the rep."""
    moving = np.flatnonzero(ev["s"].to_numpy() > START_SPEED)
    return ev.iloc[moving[0]: moving[-1] + 1]


def example_paths(reps):
    """WHAT: print shape numbers for 3 typical reps (one per class, path length closest to the class median) and plot them. WHY: to see what the drill looks like before measuring it."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, year in zip(axes, [2023, 2024, 2025]):
        lens = {i: np.hypot(*np.diff(trim(g)[["x", "y"]].to_numpy(), axis=0).T).sum() for i, g in reps[reps["draft_year"] == year].groupby("event_id")}
        ev = trim(reps[reps["event_id"] == min(lens, key=lambda i: abs(lens[i] - np.median(list(lens.values()))))])
        x, y, s = ev["x"].to_numpy() - ev["x"].iloc[0], ev["y"].to_numpy() - ev["y"].iloc[0], ev["s"].to_numpy()
        heading = np.degrees(np.unwrap(np.arctan2(np.diff(x), np.diff(y))))
        path = np.hypot(np.diff(x), np.diff(y)).sum()
        print(f"  {year} rep: frames={len(x)}, path length={path:.1f} yd, start=(0, 0), end=({x[-1]:.1f}, {y[-1]:.1f}), "
              f"net change in direction={heading[-1] - heading[0]:+.0f} deg, summed turning={np.abs(np.diff(heading)).sum():.0f} deg")
        dots = ax.scatter(x, y, c=s, cmap="viridis", s=18)
        ax.plot(x, y, color="gray", lw=0.6, zorder=0)
        ax.scatter([0], [0], color="red", s=70, marker="o", label="start")
        ax.scatter([x[-1]], [y[-1]], color="black", s=70, marker="s", label="end")
        ax.set_aspect("equal")
        ax.set_title(f"{year} class example")
        ax.set_xlabel("yards (sideways)")
        ax.set_ylabel("yards (forward)")
        ax.legend(frameon=False)
    fig.colorbar(dots, ax=axes, label="speed (yd/s)", shrink=0.8)
    fig.suptitle("Run-the-hoop drill: 3 typical reps (start moved to 0,0)", fontsize=14, fontweight="bold")
    fig.savefig(FIG_DIR / "00_example_paths.png", dpi=150)
    plt.close(fig)


TURN_RATE = 45  # deg/s: a frame is "turning" above this (a bend about 3.8 yd in radius or tighter at a 3 yd/s jog)
FEATURES = ["t_total", "v_mean_curve", "v_min_curve", "speed_kept", "turn_radius"]


def turn_rate(x, y):
    """WHAT: how fast the direction changes (deg/s) at each frame, from the points either side. WHY: this smooths the 10 Hz noise; a straight run is near 0, a tight bend is high."""
    heading = np.unwrap(np.arctan2(x[2:] - x[:-2], y[2:] - y[:-2]))  # direction of travel at frames 1..n-2
    return np.degrees(np.abs(heading[2:] - heading[:-2])) / 0.4  # change over 2 frames (0.4 s), at frames 2..n-3


def rep_features(ev):
    """WHAT: turn one rep into the five hoop features plus the numbers the 'broken path' rule needs. WHY: one row per rep, averaged per player later."""
    e = trim(ev)
    x, y, s = e["x"].to_numpy(), e["y"].to_numpy(), e["s"].to_numpy()
    w, v = turn_rate(x, y), s[2:-2]  # v lines up with w
    curve = w > TURN_RATE
    steps, gaps = np.hypot(np.diff(x), np.diff(y)), e["time"].diff().dt.total_seconds().to_numpy()[1:]
    row = {"event_id": e["event_id"].iloc[0], "nfl_id": e["nfl_id"].iloc[0], "draft_year": e["draft_year"].iloc[0],
           "path": steps.sum(), "n_curve": int(curve.sum()),
           "bad_frames": bool(np.any(np.abs(gaps - 0.1) > 0.01) or steps.max() > 1.0)}  # uneven timing or a jump over 10 yd/s
    if row["n_curve"] > 0:
        row.update(t_total=gaps.sum(), v_mean_curve=v[curve].mean(), v_min_curve=v[curve].min(),
                   speed_kept=v[curve].min() / s.max(), turn_radius=np.median(v[curve] / np.radians(w[curve])))  # radius = speed / turn rate
    return row


def flag_reps(reps):
    """WHAT: mark broken reps. WHY: a rep that did not run the same course would distort a player's average.
    Rule: uneven frames or a jump over 10 yd/s, OR fewer than 10 turning frames, OR path length more than 4 MAD from the median."""
    mad = (reps["path"] - reps["path"].median()).abs().median()
    reps["broken"] = reps["bad_frames"] | (reps["n_curve"] < 10) | ((reps["path"] - reps["path"].median()).abs() > 4 * mad)
    return reps


def player_table(reps, players):
    """WHAT: average each player's good reps and add within-draft-class z-scores. WHY: one row per player; z-scores because setups can differ by class."""
    good = reps[~reps["broken"]]
    t = good.groupby("nfl_id").agg(**{f: (f, "mean") for f in FEATURES}, n_attempts=("event_id", "nunique")).reset_index()
    t = players.merge(t, on="nfl_id")
    for f in FEATURES:
        t[f + "_z"] = t.groupby("draft_year")[f].transform(lambda v: (v - v.mean()) / v.std(ddof=1))
    t.to_csv("data_out/hoop_features.csv", index=False)  # features only, no NFL outcomes
    return t


def compare(t):
    """WHAT: Spearman rho and R-squared of each hoop feature against other Combine measures. WHY: shows what the hoop drill adds beyond them."""
    other = pd.read_csv("data_out/features.csv", usecols=["nfl_id", "forty", "ten_yd_split", "short_shuttle"]).merge(
        pd.read_csv("data_out/run_and_club_features.csv", usecols=["nfl_id", "t_club", "t_to_turn"]), on="nfl_id", how="outer")
    d, rows = t.merge(other, on="nfl_id", how="left"), []
    for f in FEATURES:
        for o in ["forty", "ten_yd_split", "short_shuttle", "t_club", "t_to_turn"]:
            s = d[[f, o]].dropna()
            rows.append({"hoop_feature": f, "vs": o, "n": len(s), "rho": stats.spearmanr(s[f], s[o])[0], "R2": stats.pearsonr(s[f], s[o])[0] ** 2})
    return pd.DataFrame(rows)


def main():
    players, reps = load_reps()
    print(f"hoop reps: {reps['event_id'].nunique()} from {reps['nfl_id'].nunique()} of {len(players)} role players")
    example_paths(reps)
    rows = flag_reps(pd.DataFrame([rep_features(ev) for _, ev in reps.groupby("event_id")]))
    print(f"\nreps flagged broken: {int(rows['broken'].sum())} of {len(rows)} (path lengths {rows.loc[rows['broken'], 'path'].round(1).tolist()} yd)")
    t = player_table(rows, players)
    print(f"players with a usable hoop rep: {len(t)} of {len(players)}; saved data_out/hoop_features.csv")
    print(t[FEATURES].describe().loc[["min", "50%", "max"]].round(2).to_string())
    print("\nhoop feature vs other Combine measures (raw values; positive rho = higher on both):")
    print(compare(t).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
