"""
Steps 0-1: describe each NFL pass rush of the 42 pressure players from game tracking.
Run from the project root:  python src/game_moves/rush_moves.py
Writes data_out/rush_moves.csv (one row per rush), data_out/rush_paths.csv (the rotated paths) and
data_out/game_moves_conventions.csv (the Step 0 findings). Nothing here uses Combine data.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parents[2])  # so every relative path works wherever Python was started
KEY = ["game_id", "play_id", "nfl_id"]

# CONSTANTS (each with the reason for the value)
MAX_SECONDS = 4.0        # a rush with no pressure is followed until pass_forward, qb_sack or this long
MIN_FRAMES = 6           # a window under 0.6 s is too short to describe a move
MIN_TURN_SPEED = 2.0     # yd/s: `dir` is noisy when he is nearly standing, so slower frames are ignored for turning
REDIRECT_YARDS = 1.0     # a sideways swing of this size one way, then back by this size, is a reversal (counter)
SLOWDOWN_AFTER = 0.5     # s: lowest speed is measured after this, to skip the first-step build-up
SPIN_DEGREES = 270       # body (`o`) turn that counts as a spin ...
SPIN_SECONDS = 1.0       # ... if it happens within this time ...
SPIN_MIN_SPEED = 1.0     # ... while he is still moving (yd/s)


def load_rushes():
    """WHAT: the regular-season pass rushes of the 42 pressure players, with pressure flags. WHY: this one list defines the population for every later step."""
    outcomes = pd.read_csv("data_out/outcomes.csv")
    players = outcomes[outcomes["in_pressure_analysis"]][["nfl_id", "name", "draft_year"]]
    columns = KEY + ["lined_up_position", "blitzing", "play_nullified_by_penalty", "time_to_pressure", "unblocked_pressure",
                     "quick_pressure", "player_get_off", "play_direction", "offense_formation", "pass_result"]
    plays = pd.read_csv("data/player_play.csv", usecols=columns)
    plays = plays.merge(pd.read_csv("data/games.csv", usecols=["game_id", "season_type"]), on="game_id")
    keep = (plays["nfl_id"].isin(players["nfl_id"]) & (plays["season_type"] == "REG")
            & (plays["play_nullified_by_penalty"] != "Y") & plays["blitzing"].eq(True))
    rushes = plays[keep].copy()
    rushes["pressure"] = rushes["time_to_pressure"].notna()  # same rule as the population audit
    rushes["pass_play"] = rushes["pass_result"].notna()
    assert len(rushes) == outcomes.loc[outcomes["in_pressure_analysis"], "rushes"].sum(), "rush count differs from outcomes.csv"
    return players, rushes


def load_tracking(player_ids):
    """WHAT: read the three season files in chunks and keep only these players. WHY: the files are about 2 GB, we need a small part."""
    wanted = KEY + ["time", "x", "y", "s", "o", "dir", "event"]
    parts = []
    for year in (2023, 2024, 2025):
        for chunk in pd.read_csv(f"data/game_tracking_{year}.csv", usecols=wanted, parse_dates=["time"], chunksize=2_000_000):
            parts.append(chunk[chunk["nfl_id"].isin(player_ids)])
    return pd.concat(parts, ignore_index=True).sort_values(KEY + ["time"])


def angle_gap(a, b):
    """WHAT: smallest signed difference between two compass angles. WHY: 359 and 1 degrees are 2 apart, not 358."""
    return (a - b + 180) % 360 - 180


def check_conventions(rushes, tracking):
    """WHAT: Step 0, test the direction conventions on the data and save what was found. WHY: every later number depends on them."""
    snaps = tracking[tracking["event"] == "ball_snap"][KEY + ["time"]].rename(columns={"time": "t_snap"})
    merged = tracking.merge(rushes[KEY + ["play_direction"]], on=KEY).merge(snaps, on=KEY)
    merged["rel"] = (merged["time"] - merged["t_snap"]).dt.total_seconds()
    early = merged[(merged["rel"] >= 0) & (merged["rel"] <= 2.0)]
    moves = early.groupby(KEY).agg(dx=("x", lambda v: v.iloc[-1] - v.iloc[0]), direction=("play_direction", "first"))
    found = []
    for side, other in (("left", "positive"), ("right", "negative")):
        share = ((moves["dx"] > 0) if side == "left" else (moves["dx"] < 0))[moves["direction"] == side].mean()
        found.append(("upfield", f"play_direction={side}: {share:.1%} of rushes move {other} x in the first 2 s, so upfield is {'+x' if side == 'left' else '-x'}"))
    early = early.assign(dx=early.groupby(KEY)["x"].diff(), dy=early.groupby(KEY)["y"].diff())
    fast = early[(early["s"] > 3) & early["dx"].notna()]
    move_heading = np.degrees(np.arctan2(fast["dx"], fast["dy"])) % 360  # 0 = +y, clockwise
    gap = angle_gap(fast["dir"], move_heading).abs()
    body = angle_gap(fast["o"], fast["dir"])
    found.append(("dir", f"dir equals the movement heading (0 = +y, clockwise): median gap {gap.median():.1f} deg, {(gap < 20).mean():.1%} within 20 deg ({len(fast)} fast frames)"))
    found.append(("o", f"o is on the same compass scale (median o minus dir = {body.median():+.1f} deg); it is body facing, within 45 deg of dir on {(body.abs() < 45).mean():.0%} of fast frames"))
    positions = rushes["lined_up_position"].value_counts().to_dict()
    found.append(("lined_up_position", f"values {positions}; none says left or right, and the tracking has no ball or blocker positions, so inside/outside is NOT used"))
    pd.DataFrame(found, columns=["item", "finding"]).to_csv("data_out/game_moves_conventions.csv", index=False)
    for item, text in found:
        print(f"  [{item}] {text}")


def has_redirect(side):
    """WHAT: True if the sideways position swung one way by REDIRECT_YARDS and then back by that much. WHY: that is a counter move."""
    travel, extreme = 0, side[0]  # travel is +1 (moving one way), -1 (the other way) or 0 (not yet decided)
    for value in side[1:]:
        if travel == 0:
            if abs(value - extreme) >= REDIRECT_YARDS:
                travel, extreme = (1 if value > extreme else -1), value
        elif travel * (value - extreme) > 0:
            extreme = value  # still going the same way, so move the turning point along
        elif travel * (extreme - value) >= REDIRECT_YARDS:
            return True  # came back far enough: he reversed
    return False


def has_spin(o, speed, rel):
    """WHAT: True if body facing `o` turned SPIN_DEGREES within SPIN_SECONDS while moving. WHY: that is a spin move."""
    turned = np.degrees(np.unwrap(np.radians(o)))
    for start in range(len(o)):
        for end in range(start + 1, len(o)):
            if rel[end] - rel[start] > SPIN_SECONDS + 1e-6:
                break
            if abs(turned[end] - turned[start]) >= SPIN_DEGREES and speed[start:end + 1].min() >= SPIN_MIN_SPEED:
                return True
    return False


def measure_rush(w, sign):
    """WHAT: rotate one rush window so upfield is +y (start at 0,0) and measure the move numbers. WHY: paths from both play directions become comparable."""
    up = sign * (w["x"].to_numpy() - w["x"].iloc[0])
    side = -sign * (w["y"].to_numpy() - w["y"].iloc[0])  # a rotation, so this is only a consistent frame, not left/right of the formation
    head = (w["dir"].to_numpy() - 90 * sign) % 360  # compass heading in the rotated frame (0 = upfield)
    speed, rel = w["s"].to_numpy(), w["rel"].to_numpy()
    row = {"n_frames": len(w), "window_seconds": rel[-1], "max_speed": speed.max()}
    path = pd.DataFrame({"rel": rel, "up": up, "side": side, "speed": speed})
    if len(w) < MIN_FRAMES:
        return row, path
    steps = [i for i in range(len(w) - 1) if min(speed[i], speed[i + 1]) >= MIN_TURN_SPEED]
    row["total_turn"] = sum(abs(angle_gap(head[i + 1], head[i])) for i in steps)
    best_rate, best = 0.0, None
    for i in range(1, len(w) - 1):
        if min(speed[i - 1:i + 2]) >= MIN_TURN_SPEED:
            rate = abs(angle_gap(head[i + 1], head[i - 1])) / 0.2
            if rate > best_rate:
                best_rate, best = rate, i
    if best is not None:
        row.update(depth_at_turn=up[best], bend_speed=speed[best], speed_kept=speed[best] / speed.max())
    later = speed[rel >= SLOWDOWN_AFTER]
    row["slowdown"] = later.min() if len(later) else np.nan
    row["redirect"] = has_redirect(side)
    row["spin"] = has_spin(w["o"].to_numpy(), speed, rel)
    return row, path


def main():
    players, rushes = load_rushes()
    print(f"rushes: {len(rushes)}; pressures: {rushes['pressure'].sum()}; unblocked: {rushes['unblocked_pressure'].eq(True).sum()}; quick: {rushes['quick_pressure'].eq(True).sum()}")
    tracking = load_tracking(set(players["nfl_id"]))
    print("STEP 0 findings:")
    check_conventions(rushes, tracking)
    info = rushes.set_index(KEY)
    rows, paths = [], []
    for key, plays in tracking[tracking.set_index(KEY).index.isin(info.index)].groupby(KEY):
        snap = plays[plays["event"] == "ball_snap"]
        if snap.empty:
            continue  # no snap frame, so no window (5 rushes)
        w = plays[plays["time"] >= snap["time"].iloc[0]].copy()
        w["rel"] = (w["time"] - snap["time"].iloc[0]).dt.total_seconds()
        rush = info.loc[key]
        if rush["pressure"]:
            end = rush["time_to_pressure"]
        else:
            ends = w.loc[w["event"].isin(["pass_forward", "qb_sack"]), "rel"]
            end = min(ends.min(), MAX_SECONDS) if len(ends) else MAX_SECONDS
        row, path = measure_rush(w[w["rel"] <= end + 0.05], 1 if rush["play_direction"] == "left" else -1)
        rows.append({"game_id": key[0], "play_id": key[1], "nfl_id": key[2], **row})
        paths.append(path.assign(game_id=key[0], play_id=key[1], nfl_id=key[2]))
    out = rushes.merge(pd.DataFrame(rows), on=KEY, how="inner").merge(players, on="nfl_id").rename(columns={"player_get_off": "get_off"})
    out.to_csv("data_out/rush_moves.csv", index=False)
    pd.concat(paths).round(3).to_csv("data_out/rush_paths.csv", index=False)
    print(f"saved {len(out)} rushes ({int(out['pressure'].sum())} pressures); rushes without a snap frame dropped: {len(rushes) - len(out)}")


if __name__ == "__main__":
    main()
