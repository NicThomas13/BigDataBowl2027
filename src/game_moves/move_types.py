"""
Steps 2-3: give each blocked pressure a simple move type, draw examples to check the rules, and summarize each player.
Run after rush_moves.py:  python src/game_moves/move_types.py
Writes data_out/pressure_move_types.csv, data_out/player_moves.csv and figs/game_moves/01_move_type_examples.png.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parents[2])  # so every relative path works wherever Python was started
KEY = ["game_id", "play_id", "nfl_id"]
TYPES = ["spin", "counter", "bend", "power", "other"]  # the order the rules are applied in

# CONSTANTS (each with the reason for the value; the cut-offs come from the spread of blocked pressures)
TURN_LARGE = 80       # degrees of total turning: about the top quarter of blocked pressures, so a clearly curved path
SPEED_KEPT_HIGH = 0.75  # bend speed is at least this share of top speed (about the median): he kept his speed through the turn
TURN_SMALL = 40       # degrees of total turning: about the lowest quarter, so a nearly straight path
SLOWDOWN_BIG = 1.5    # yd/s: lowest speed after 0.5 s at or below this (about the slowest quarter), a sign he was stopped by a blocker
EXAMPLES = 5          # example pressures drawn per move type
SEED = 27             # fixed seed so the examples are the same every run


def classify(row):
    """WHAT: pick one move type with plain rules, in this order. WHY: a simple label we can explain (it is a rule, not a film label)."""
    if row["spin"]:
        return "spin"
    if row["redirect"]:
        return "counter"
    if row["total_turn"] >= TURN_LARGE and row["speed_kept"] >= SPEED_KEPT_HIGH:
        return "bend"
    if row["total_turn"] <= TURN_SMALL and row["slowdown"] <= SLOWDOWN_BIG:
        return "power"
    return "other"  # also where a measure is missing (no frame fast enough to measure a turn)


def label_blocked_pressures(rushes):
    """WHAT: keep pressures that were not flagged unblocked and add move_type. WHY: an unblocked rusher did not have to beat anyone."""
    blocked = rushes[rushes["pressure"] & ~rushes["unblocked_pressure"].eq(True)].copy()
    blocked["move_type"] = [classify(row) for _, row in blocked.iterrows()]
    return blocked


def draw_examples(blocked, paths):
    """WHAT: draw 5 random pressures of each type, paths colored by speed, with the rule numbers in each title. WHY: so a person can check the rules look right."""
    rng = np.random.default_rng(SEED)
    paths = paths.set_index(KEY).sort_index()
    fig, axes = plt.subplots(len(TYPES), EXAMPLES, figsize=(14, 17), sharex=True, sharey=True)
    for row_number, move in enumerate(TYPES):
        group = blocked[blocked["move_type"] == move]
        picks = group.iloc[rng.permutation(len(group))[:EXAMPLES]]
        for col in range(EXAMPLES):
            ax = axes[row_number, col]
            ax.set_xlim(-6, 6)
            ax.set_ylim(-1, 12)
            ax.set_aspect("equal")
            if col == 0:
                ax.set_ylabel(f"{move.upper()}\n(n={len(group)})\nupfield yards", fontsize=11, fontweight="bold")
            if col >= len(picks):
                ax.axis("off")
                continue
            rush = picks.iloc[col]
            path = paths.loc[(rush["game_id"], rush["play_id"], rush["nfl_id"])]
            dots = ax.scatter(path["side"], path["up"], c=path["speed"], cmap="viridis", vmin=0, vmax=8, s=12)
            ax.set_title(f"{rush['name'].split()[-1]}  turn {rush['total_turn']:.0f}°\nkept {rush['speed_kept']:.2f}  slow {rush['slowdown']:.1f}", fontsize=8)
    fig.colorbar(dots, ax=axes, label="speed (yd/s)", shrink=0.5)
    fig.suptitle("Do the move-type rules look right? 5 random blocked pressures of each type (start at 0,0; up = upfield)", fontsize=13, fontweight="bold")
    fig.savefig("figs/game_moves/01_move_type_examples.png", dpi=130)
    plt.close(fig)


def player_summary(rushes, blocked):
    """WHAT: one row per player: counts, share of blocked pressures by type, medians of the bend numbers and get-off. WHY: the player-level table used later."""
    rows = []
    for (player_id, name, year), rushes_of_player in rushes.groupby(["nfl_id", "name", "draft_year"]):
        pressures = rushes_of_player[rushes_of_player["pressure"]]
        mine = blocked[blocked["nfl_id"] == player_id]
        row = {"nfl_id": player_id, "name": name, "draft_year": year, "rushes": len(rushes_of_player), "pressures": len(pressures),
               "unblocked_pressures": int(pressures["unblocked_pressure"].eq(True).sum()), "blocked_pressures": len(mine)}
        for move in TYPES:
            row[f"share_{move}"] = (mine["move_type"] == move).mean() if len(mine) else np.nan
        row["median_bend_speed_all"] = rushes_of_player["bend_speed"].median()
        row["median_speed_kept_all"] = rushes_of_player["speed_kept"].median()
        row["median_bend_speed_pressures"] = pressures["bend_speed"].median()
        row["median_speed_kept_pressures"] = pressures["speed_kept"].median()
        row["median_get_off"] = rushes_of_player["get_off"].median()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    rushes = pd.read_csv("data_out/rush_moves.csv")
    blocked = label_blocked_pressures(rushes)
    blocked[KEY + ["name", "move_type"]].to_csv("data_out/pressure_move_types.csv", index=False)
    print(f"pressures: {int(rushes['pressure'].sum())}; unblocked (left out): {int(rushes['unblocked_pressure'].eq(True).sum())}; blocked, typed: {len(blocked)}")
    print(blocked.groupby("move_type")[["total_turn", "speed_kept", "slowdown"]].median().reindex(TYPES).round(2))
    print((blocked["move_type"].value_counts(normalize=True).reindex(TYPES) * 100).round(1).to_string())
    draw_examples(blocked, pd.read_csv("data_out/rush_paths.csv"))
    players = player_summary(rushes, blocked)
    assert len(players) == 42 and players["rushes"].sum() == len(rushes)
    players.to_csv("data_out/player_moves.csv", index=False)
    print(f"saved player_moves.csv ({len(players)} players)")


if __name__ == "__main__":
    main()
