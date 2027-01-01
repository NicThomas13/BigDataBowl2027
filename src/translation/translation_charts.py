"""
Step 3 charts and the results file for the game translation.
Run after drill_to_game.py:  python src/translation/translation_charts.py
Writes figs/translation/00..02 *.png and notes/translation_results.md.
"""
import matplotlib

matplotlib.use("Agg")  # write image files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import drill_to_game as dg

rc = dg.rc  # the run-and-club helpers (label placement, drill paths, markdown tables)
HIGHLIGHT = {"Isaiah McGuire": "#d95f02", "Brenton Cox": "#1b6ca8"}
KEY = ["game_id", "play_id", "nfl_id"]


def qualifying_blocked_pressures():
    """WHAT: the blocked pressures that lasted 2.0 s or more. WHY: these are the rushes with a fair window, the only ones used in this study."""
    rushes = pd.read_csv("data_out/rush_moves.csv")
    keep = rushes["pressure"] & ~rushes["unblocked_pressure"].eq(True) & (rushes["window_seconds"] >= dg.MIN_SECONDS)
    return rushes[keep]


def shape_map(blocked):
    """WHAT: every qualifying blocked pressure as total_turn vs speed_kept, with McGuire and Cox in color. WHY: shows the range of rush shapes and where two rushers sit."""
    fig, ax = plt.subplots(figsize=(9.5, 7))
    ax.scatter(blocked["total_turn"], blocked["speed_kept"], s=8, color="#bbbbbb", alpha=0.4, label=f"all 42 players ({len(blocked)} pressures)")
    notes = []
    for name, color in HIGHLIGHT.items():
        mine = blocked[blocked["name"] == name]
        ax.scatter(mine["total_turn"], mine["speed_kept"], s=30, color=color, label=f"{name} ({len(mine)} pressures)")
        notes.append(f"{name.split()[-1]}: median turn {mine['total_turn'].median():.0f} deg, speed kept {mine['speed_kept'].median():.2f}")
    ax.set_xlabel("total turn (degrees of direction change)")
    ax.set_ylabel("speed kept (bend speed / top speed)")
    ax.legend(frameon=False)
    ax.set_title(f"Pressure paths vary widely (all players: median turn {blocked['total_turn'].median():.0f} deg, speed kept {blocked['speed_kept'].median():.2f})\n" + "; ".join(notes), fontsize=11)
    fig.tight_layout()
    fig.savefig("figs/translation/00_rush_shape_map.png", dpi=150)
    plt.close(fig)


def pair_scatter(players, row):
    """WHAT: scatter of the strongest drill-to-game pair, mid-round and undrafted players labeled. WHY: lets us see the pattern and who drives it."""
    d = players.dropna(subset=[row["x"], row["y"]])
    size = np.full(len(d), 70.0)
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.scatter(d[row["x"]], d[row["y"]], s=size, color="#1b6ca8", edgecolor="white", alpha=0.85)
    ax.set_xlabel("club-phase time vs class average (z-score; right = slower)" if row["x"] == "t_club_z" else row["x"])
    ax.set_ylabel("NFL median total turn on blocked pressures (degrees)" if row["y"] == "game_turn_pressures" else row["y"])
    ax.set_title(f"{row['test'][2:].capitalize().replace('nfl', 'NFL')}: rho {row['rho']:+.2f}, p {row['p']:.3f}, n {int(row['n'])}\n"
                 f"q {row['q_plain']:.2f} across 8 tests, {row['q_all16']:.2f} across 16; controlling for the forty rho {row['rho_forty']:+.2f} (n {int(row['n_forty'])})", fontsize=11)
    fig.tight_layout()
    lab = d[d["round_group"].isin(["Mid", "Undrafted"])]
    rc.place_labels(ax, lab[row["x"]], lab[row["y"]], [n.split()[-1] for n in lab["name"]], size[: len(lab)], d[row["x"]], d[row["y"]], size)
    fig.savefig("figs/translation/01_drill_vs_game.png", dpi=150)
    plt.close(fig)


def path_panels(players, blocked, game_paths):
    """WHAT: McGuire and the slow-club player: drill path (left) next to NFL pressure paths (right), same scale and orientation. WHY: a direct look at drill movement vs game movement."""
    enough = players[(players["n_qual_pressures"] >= 10) & players["t_club_z"].notna()]
    chosen = [players[players["name"] == "Isaiah McGuire"].iloc[0], enough.sort_values("t_club_z").iloc[-1]]
    reps, drill_paths = rc.build_rep_table()
    game_paths = game_paths.set_index(KEY).sort_index()
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.5), sharex=True, sharey=True, constrained_layout=True)
    drill_swings, game_swings = [], []
    for row_axes, who in zip(axes, chosen):
        rep = reps[(reps["nfl_id"] == who["nfl_id"]) & reps["course_ok"]].iloc[0]
        path = drill_paths[rep["event_id"]]
        up, side = path["along"][: path["apex"] + 1], path["lateral"][: path["apex"] + 1]
        speed = np.r_[0.0, np.hypot(np.diff(up), np.diff(side)) / 0.1]
        row_axes[0].axhspan(rc.BURST_END, rc.CLUB_END, color="#fdae6b", alpha=0.3)
        dots = row_axes[0].scatter(side, up, c=speed, cmap="viridis", s=14, vmin=0, vmax=8)
        row_axes[0].set_title(f"{who['name']}: run-and-club drill\n(club phase z {who['t_club_z']:+.1f}; shaded = 5-10 yd)", fontsize=10)
        drill_swings.append(np.abs(side).max())
        mine = blocked[blocked["nfl_id"] == who["nfl_id"]]
        for _, rush in mine.iterrows():
            game = game_paths.loc[(rush["game_id"], rush["play_id"], rush["nfl_id"])]
            row_axes[1].plot(game["side"], game["up"], color="#1b6ca8", lw=1, alpha=0.35)
            game_swings.append(game["side"].abs().max())
        row_axes[1].set_title(f"{who['name']}: {len(mine)} NFL blocked pressures\n(median total turn {mine['total_turn'].median():.0f} deg)", fontsize=10)
        for ax in row_axes:
            ax.set_xlim(-9, 9)
            ax.set_ylim(-1, 17)
            ax.set_aspect("equal")
            ax.set_xlabel("sideways yards")
        row_axes[0].set_ylabel("forward yards")
    fig.colorbar(dots, ax=axes, label="drill speed (yd/s)", shrink=0.4)
    fig.suptitle(f"Same scale: the drill path stays within {max(drill_swings):.1f} yd sideways; NFL pressure paths swing a median of {np.median(game_swings):.1f} yd", fontsize=12, fontweight="bold")
    fig.savefig("figs/translation/02_drill_and_game_paths.png", dpi=130)
    plt.close(fig)
    return chosen[1]["name"]


def write_results(players, tests, models, added, slow_name):
    """WHAT: write notes/translation_results.md. WHY: one record of every number, what holds up, what does not, and the limits."""
    held = tests[tests["q_all16"] < 0.10]["test"].tolist()
    suggestive = tests[(tests["q_plain"] < 0.10) & ~(tests["q_all16"] < 0.10)]
    weak = tests[tests["q_plain"] >= 0.10]["test"].tolist()
    cols = ["test", "n", "rho", "p", "R2", "n_forty", "rho_forty", "p_forty", "R2_forty", "q_plain", "q_all16"]
    lines = ["# Game translation: do Combine drill movements show up in NFL pass rushes?\n",
             "*Made by `src/translation/drill_to_game.py` and `translation_charts.py`. Only continuous measures from `data_out/rush_moves.csv`; no move-type labels.*\n",
             "## Setup\n",
             f"- Game windows of {dg.MIN_SECONDS} s or more only (a shorter rush has no time to turn); unblocked pressures left out. Per player this leaves a median of {players['n_qualifying'].median():.0f} rushes (minimum {players['n_qualifying'].min():.0f}).",
             f"- Pressure-only measures use qualifying blocked pressures: median {players['n_qual_pressures'].median():.1f} per player, minimum {players['n_qual_pressures'].min():.0f}. Players with fewer than {dg.MIN_PRESSURES} are left out of those tests ({int((players['n_qual_pressures'] < dg.MIN_PRESSURES).sum())} players; my choice, because a median of 1-4 paths is noise).",
             "- Game measures are per-player medians. get_off is the median over all of his rushes, as before. Combine measures are within-class z-scores (forty is raw). Positive rho for a z-score means a slower drill goes with a higher game number.",
             f"- **{len(tests) * 2} tests in total**: 8 planned pairs, each plain and controlling for the forty (rank-residual method). q-values are Benjamini-Hochberg across the 8 plain tests (`q_plain`) and across all 16 (`q_all16`). Pressure players: {len(players)}; with run-and-club {int(players['t_club_z'].notna().sum())}, hoop {int(players['hoop_speed_kept_z'].notna().sum())}, forty {int(players['forty'].notna().sum())}.\n",
             "## Step 1: the planned pairs\n", rc.md_table(tests[cols], 3, {"n": 0, "n_forty": 0}) + "\n",
             "## Step 2: do the two strongest drill-to-game pairs add beyond draft position?\n",
             "A = log pick + undrafted + class dummies; B = A + drill feature; C = drill feature only. Weighted by the qualifying rushes (or pressures) behind each median. Leave-one-out R2 below the mean-only row is worse than guessing the average.\n",
             rc.md_table(models.drop(columns=["note"]), 3, {"n": 0, "predictors": 0}) + "\n", rc.md_table(added, 3, {"n": 0}) + "\n"]
    lines.append("`coef` and `se` are in the outcome's own units per 1 SD of the drill z-score: degrees of total turn for pair 2, seconds of get-off for pair 3.\n")
    for _, a in added.iterrows():
        b = models[(models["test"] == a["test"]) & models["model"].str.startswith("B")].iloc[0]
        ref = models[(models["test"] == a["test"]) & models["model"].str.startswith("Ref")].iloc[0]
        verdict = "is still WORSE than predicting the average" if b["loo_r2"] < ref["loo_r2"] else "beats predicting the average"
        lines.append(f"- {a['test']}: added leave-one-out R2 {a['added_loo']:+.3f}, but the draft + drill model's own leave-one-out R2 ({b['loo_r2']:+.3f}) {verdict} ({ref['loo_r2']:+.3f}). Dropping one player: gain {a['drop_min']:+.3f} to {a['drop_max']:+.3f}.")
    lines += ["\n## What holds up and what does not\n",
              "**Holds up (q < 0.10 across all 16 tests):** " + ("; ".join(held) if held else "nothing."),
              "\n**Suggestive only (q < 0.10 across the 8 plain tests, not across all 16):**"]
    for _, t in suggestive.iterrows():
        lines.append(f"- {t['test']}: rho {t['rho']:+.2f} (p {t['p']:.3f}, n {int(t['n'])}); controlling for the forty rho {t['rho_forty']:+.2f} (p {t['p_forty']:.2f}, n {int(t['n_forty'])}).")
    lines += ["\n**Does not hold up (q >= 0.10 even across the 8 plain tests):** " + "; ".join(weak) + ".",
              "\nIn plain words: no hoop measure relates to any game measure; the club phase does not relate to how much speed a rusher keeps; a slower club phase goes with MORE total turning on pressures (not less), and that weakens once the forty is controlled; the run to the turn and get-off link repeats the earlier finding; and quicker get-off goes with more pressure while speed kept and turning do not.\n",
              "## Figures\n", "- `figs/translation/00_rush_shape_map.png`: every qualifying blocked pressure; McGuire and Cox in color.",
              "- `figs/translation/01_drill_vs_game.png`: the strongest drill-to-game pair, mid-round and undrafted labeled.",
              f"- `figs/translation/02_drill_and_game_paths.png`: McGuire and {slow_name} (the slowest club phase among players with 10+ qualifying pressures): drill path next to NFL pressure paths.\n",
              "## Limits\n",
              "- No blocker or quarterback positions: we do not know who blocked a rusher or what the pocket forced.",
              "- Tracking sees movement, not hands: a push, club or swipe is invisible.",
              f"- Only rushes lasting {dg.MIN_SECONDS} s or more are used, so quick pressures are left out of the pressure-only measures.",
              "- Small samples (23-39 players per test); medians from few pressures are noisy; p-values are not confirmatory, and only 8 pairs were planned.",
              "- Draft position, formation and class are not all controlled; this is correlation, not cause. The hoop and run-and-club drills are single reps for most players."]
    open("notes/translation_results.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    players = pd.read_csv("data_out/translation_players.csv")
    tests = pd.read_csv("data_out/translation_tests.csv")
    models = pd.read_csv("data_out/translation_models.csv")
    added = pd.read_csv("data_out/translation_added.csv")
    blocked = qualifying_blocked_pressures()
    shape_map(blocked)
    strongest = tests.iloc[:5].loc[tests.iloc[:5]["rho"].abs().sort_values(ascending=False).index].iloc[0]
    pair_scatter(players, strongest)
    slow_name = path_panels(players, blocked, pd.read_csv("data_out/rush_paths.csv"))
    write_results(players, tests, models, added, slow_name)
    print(f"strongest drill-to-game pair: {strongest['test']}; slow club-phase player shown: {slow_name}; wrote 3 charts and notes/translation_results.md")


if __name__ == "__main__":
    main()
