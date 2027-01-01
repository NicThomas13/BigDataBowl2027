"""
Steps 4-5: describe the move mix by formation and timing, draw two charts, and write notes/game_moves_results.md.
Run after move_types.py:  python src/game_moves/move_charts.py
Description only: formation is shown, not controlled for, and nothing here is related to Combine drills.
"""
import matplotlib

matplotlib.use("Agg")  # write image files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import move_types as mt  # also moves into the project root folder
import rush_moves as rm

KEY = rm.KEY
TYPES = mt.TYPES
COLORS = {"spin": "#c8102e", "counter": "#1b6ca8", "bend": "#2ca02c", "power": "#ff7f0e", "other": "#9a9a9a", "unblocked": "#b9a0d8"}
MIN_FORMATION_RUSHES = 100  # formations with fewer rushes are grouped as "other"
SLOW_PRESSURE_SECONDS = 2.5  # pressures before this are "quick", after it "late" (the split asked for)
SHOWN_PLAYERS = ["Isaiah McGuire", "Brenton Cox", "Byron Young", "Austin Booker"]


def mix(group):
    """WHAT: share of each move type in a set of blocked pressures. WHY: the same numbers are used in every table."""
    return {f"{move}_share": (group["move_type"] == move).mean() for move in TYPES}


def formation_table(rushes, blocked):
    """WHAT: pressure rate and move mix by offense formation (small formations grouped as 'other'). WHY: formation changes how a rusher can win, so we show it."""
    counts = rushes["offense_formation"].value_counts()
    keep = counts[counts >= MIN_FORMATION_RUSHES].index
    rushes = rushes.assign(group=rushes["offense_formation"].where(rushes["offense_formation"].isin(keep), "other"))
    blocked = blocked.assign(group=blocked["offense_formation"].where(blocked["offense_formation"].isin(keep), "other"))
    rows = []
    for name, rushes_in in rushes.groupby("group"):
        mine = blocked[blocked["group"] == name]
        rows.append({"formation": name, "rushes": len(rushes_in), "pressures": int(rushes_in["pressure"].sum()),
                     "pressure_rate": rushes_in["pressure"].mean(), "blocked_pressures": len(mine), **mix(mine)})
    return pd.DataFrame(rows).sort_values("rushes", ascending=False)


def time_table(blocked):
    """WHAT: move mix for pressures under vs over 2.5 s. WHY: a quick pressure and a late pressure are won differently."""
    rows = []
    for name, mine in blocked.groupby(blocked["time_to_pressure"] < SLOW_PRESSURE_SECONDS):
        rows.append({"time_to_pressure": "under 2.5 s" if name else "2.5 s and over", "blocked_pressures": len(mine), **mix(mine)})
    return pd.DataFrame(rows)


def league_chart(blocked):
    """WHAT: bar chart of the share of blocked pressures by move type. WHY: shows how much of the data the named moves explain."""
    shares = blocked["move_type"].value_counts(normalize=True).reindex(TYPES)
    named = 1 - shares["other"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(TYPES[::-1], shares[TYPES[::-1]] * 100, color=[COLORS[m] for m in TYPES[::-1]])
    for i, move in enumerate(TYPES[::-1]):
        ax.text(shares[move] * 100 + 1, i, f"{shares[move]:.1%}  (n={int((blocked['move_type'] == move).sum())})", va="center")
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of blocked pressures (%)")
    ax.set_title(f"Only {named:.0%} of blocked pressures fit a named move; {shares['other']:.0%} are 'other'\n(all 42 players, n={len(blocked)})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig("figs/game_moves/02_league_move_mix.png", dpi=150)
    plt.close(fig)


def player_chart(rushes, blocked, paths):
    """WHAT: one small panel per player with all his pressure paths colored by move type. WHY: lets us see each rusher's pressures at a glance."""
    paths = paths.set_index(KEY).sort_index()
    types = pd.concat([blocked[KEY + ["move_type"]], rushes[rushes["pressure"] & rushes["unblocked_pressure"].eq(True)][KEY].assign(move_type="unblocked")])
    fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharex=True, sharey=True)
    named = []
    for ax, name in zip(axes, SHOWN_PLAYERS):
        mine = rushes[(rushes["name"] == name) & rushes["pressure"]].merge(types, on=KEY)
        assert mine["nfl_id"].nunique() == 1, f"{name} must match exactly one player"
        for _, rush in mine.iterrows():
            path = paths.loc[(rush["game_id"], rush["play_id"], rush["nfl_id"])]
            ax.plot(path["side"], path["up"], color=COLORS[rush["move_type"]], lw=1.2, alpha=0.6)
        share = mine["move_type"].isin(["spin", "counter", "bend", "power"]).sum() / max((mine["move_type"] != "unblocked").sum(), 1)
        named.append(f"{name.split()[-1]} {share:.0%}")
        ax.set_title(f"{name}\n{len(mine)} pressures ({int((mine['move_type'] == 'unblocked').sum())} unblocked)", fontsize=10)
        ax.set_xlabel("sideways yards")
        ax.set_aspect("equal")
    axes[0].set_ylabel("upfield yards")
    axes[0].set_xlim(-8, 8)
    axes[0].set_ylim(-1, 14)
    fig.legend(handles=[plt.Line2D([], [], color=c, lw=3, label=m) for m, c in COLORS.items()], loc="lower center", ncol=6, frameon=False)
    fig.suptitle("Share of each rusher's blocked pressures with a named move: " + ", ".join(named), fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig("figs/game_moves/03_player_pressure_paths.png", dpi=150)
    plt.close(fig)


def md_table(df, decimals=3):
    """WHAT: turn a table into markdown text. WHY: the results file is plain markdown and needs no extra package."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        cells = [f"{v:.{decimals}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_results(rushes, blocked, players, formations, times):
    """WHAT: write notes/game_moves_results.md with the findings, rules, tables and limits. WHY: one readable record of every number."""
    conv = pd.read_csv("data_out/game_moves_conventions.csv")
    pressures = rushes[rushes["pressure"]]
    rules = blocked.groupby("move_type").agg(n=("move_type", "size"), turn=("total_turn", "median"), kept=("speed_kept", "median"), slow=("slowdown", "median")).reindex(TYPES).reset_index()
    rules.insert(2, "share", rules["n"] / len(blocked))
    columns = ["name", "rushes", "pressures", "unblocked_pressures", "blocked_pressures"] + [f"share_{m}" for m in TYPES] + \
              ["median_bend_speed_all", "median_speed_kept_all", "median_bend_speed_pressures", "median_speed_kept_pressures", "median_get_off"]
    text = [
        "# Game moves: how each edge rusher got his pressures\n",
        "*Made by `src/game_moves/rush_moves.py`, `move_types.py` and `move_charts.py`. Description only: nothing here is related to Combine drills.*\n",
        "## Who and what\n",
        f"- 42 pressure-population players; regular season; penalty-nullified plays removed; pass rush = `blitzing == True`: **{len(rushes)} rushes** ({int((~rushes['pass_play']).sum())} on non-pass plays, kept).",
        f"- Pressure = `time_to_pressure` not missing: **{len(pressures)} pressures**, of which **{int(pressures['unblocked_pressure'].eq(True).sum())} unblocked** (left out of the move types) and **{int(pressures['quick_pressure'].eq(True).sum())} quick**. Typed blocked pressures: **{len(blocked)}**.",
        f"- Window: ball snap to the pressure moment (snap + `time_to_pressure`); for non-pressures, snap to the first of pass_forward, qb_sack or {rm.MAX_SECONDS} s. 5 rushes had no snap frame and were dropped. Paths are rotated so upfield is +y and the start is (0, 0).\n",
        "## Step 0: conventions checked on the data\n"] + [f"- **{row['item']}:** {row['finding']}" for _, row in conv.iterrows()] + [
        "\n## Move-type rules (applied in this order to blocked pressures)\n",
        f"1. spin: body facing (`o`) turns {rm.SPIN_DEGREES} degrees or more within {rm.SPIN_SECONDS} s while moving at {rm.SPIN_MIN_SPEED} yd/s or more.",
        f"2. counter: sideways position swings {rm.REDIRECT_YARDS} yd one way and then back {rm.REDIRECT_YARDS} yd.",
        f"3. bend: total turn of {mt.TURN_LARGE} degrees or more and speed kept of {mt.SPEED_KEPT_HIGH} or more.",
        f"4. power: total turn of {mt.TURN_SMALL} degrees or less and lowest speed after {rm.SLOWDOWN_AFTER} s of {mt.SLOWDOWN_BIG} yd/s or less.",
        "5. other: everything else (also where a measure is missing).\n",
        md_table(rules, 2) + "\n",
        "### Rule check (from `figs/game_moves/01_move_type_examples.png` and a spot check; read before using the types)\n",
        "- **spin is not trustworthy.** Only 6 cases. In 5 of them `o` jumps 100-180 degrees in a single 0.1 s frame, which a body cannot do, so these look like orientation glitches. The example paths show no visible spin.",
        "- **counter is generous.** At a 1.0 yd swing it labels about 9.7% of blocked pressures; a 1.5 yd swing gives about 5% and 2.0 yd about 4% (600-rush sample). Several examples are gentle S-curves, not a clear counter.",
        "- **power may partly mean something else.** 29% of power cases have their lowest speed within 0.5-1.0 s (a slow start), and slowing at the end of the window can be the rusher arriving at the quarterback, not a blocker. Contact cannot be seen.",
        "- **bend looks right:** curved paths that keep speed. **other (77%)** is a wide mix of ordinary rushes.\n",
        "## Per-player summary (data_out/player_moves.csv)\n",
        "Shares are of each player's blocked pressures. Medians are over all rushes (`_all`) or over all pressures (`_pressures`). Move-type shares for players with few blocked pressures are noisy.\n",
        md_table(players[columns], 2) + "\n",
        "## Step 4: context (description only)\n",
        f"Formations with {MIN_FORMATION_RUSHES}+ rushes are shown; the rest are grouped as 'other'. Pressure rate = pressures / rushes. **Formation is a confounder that is described here, not controlled for.**\n",
        md_table(formations) + "\n",
        "Move mix by time to pressure (blocked pressures):\n",
        md_table(times) + "\n",
        "## Figures\n",
        "- `figs/game_moves/01_move_type_examples.png`: 5 random pressures of each type.",
        "- `figs/game_moves/02_league_move_mix.png`: share of blocked pressures by move type.",
        "- `figs/game_moves/03_player_pressure_paths.png`: pressure paths of McGuire, Cox, Young and Booker.\n",
        "## Limits\n",
        "- There are no blocker or quarterback positions in the data, so we do not know who blocked a rusher, where the quarterback was, or whether a path was forced by the pocket.",
        "- Tracking sees movement, not hands: a rusher's hand work, a push or a club is invisible, so 'power' is only an inference from slowing down.",
        "- Move types are simple rules, not film labels. They have not been compared with film, and the thresholds are judgment calls.",
        "- Inside/outside is not used because `lined_up_position` has no left/right and there is no formation reference.",
        "- Move types need time to show: pressures under 2.5 s are 97% 'other' because a short window cannot show a reversal or a bend, so the time split reflects window length, not only how the rusher won.",
        "- The `unblocked_pressure` flag is the league's; windows differ in length by design; `o` has glitches; 54 rushes are on non-pass plays; formation and score situation are not controlled for.",
    ]
    open("notes/game_moves_results.md", "w", encoding="utf-8").write("\n".join(text) + "\n")


def main():
    rushes = pd.read_csv("data_out/rush_moves.csv")
    labels = pd.read_csv("data_out/pressure_move_types.csv")[KEY + ["move_type"]]
    blocked = rushes.merge(labels, on=KEY)
    paths = pd.read_csv("data_out/rush_paths.csv")
    formations, times = formation_table(rushes, blocked), time_table(blocked)
    print(formations.round(3).to_string(index=False))
    print(times.round(3).to_string(index=False))
    league_chart(blocked)
    player_chart(rushes, blocked, paths)
    write_results(rushes, blocked, pd.read_csv("data_out/player_moves.csv"), formations, times)
    print("wrote figs/game_moves/02, 03 and notes/game_moves_results.md")


if __name__ == "__main__":
    main()
