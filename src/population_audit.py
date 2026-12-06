"""
Population audit: which players count as "EDGE rushers" for the Combine-traits vs
NFL pass-rush study?

Profiles every candidate player (all DE/OLB in players.csv, plus anyone else with
enough regular-season rushes from an EDGE alignment) and assigns each one exactly
ONE primary category using explicit, changeable thresholds.

Run from the project root:  python src/population_audit.py
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: we only save a PNG, never open a window
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# 0. THRESHOLDS AND CONSTANTS  (every judgment call lives here so it can be
#    changed and defended in one place)
# ---------------------------------------------------------------------------
# 30 rushes ~ two games of pass rushing: enough to confirm an edge role. Small samples are
# handled later by weighting by rushes, not by exclusion.
MIN_RUSHES = 30                       # fewer REG pass rushes than this -> LIMITED_SAMPLE
MIN_EDGE_SHARE = 0.50                 # share of rushes from EDGE alignment needed to be an edge rusher
MAX_DROP_RATE = 0.30                  # drops / (rushes + drops) above this -> off-ball hybrid
OUTSIDE_LABEL_MIN_EDGE_RUSHES = 25    # non-DE/OLB players need this many EDGE-aligned rushes to enter the pool

# Hybrid band: EDGE share in [low, high) marks an edge/interior mix. It is only a FLAG (is_hybrid),
# never a category, so hybrids keep whatever category they would otherwise get.
HYBRID_EDGE_SHARE = (0.50, 0.65)
# The band must start at or above MIN_EDGE_SHARE, otherwise a "hybrid" could be classified INTERIOR_RUSHER.
assert HYBRID_EDGE_SHARE[0] >= MIN_EDGE_SHARE, "hybrid band must not overlap the INTERIOR_RUSHER zone"

# Role analysis asks "did he earn an edge role?"; interior rushers are left out of it unless this is True.
INCLUDE_INTERIOR_IN_ROLE = False

LABEL_POSITIONS = ["DE", "OLB"]       # players.csv positions that define the base population
EXPECTED_LABEL_COUNT = 66             # sanity check: DE + OLB headcount
EXPECTED_LABEL_BY_YEAR = {2023: 26, 2024: 19, 2025: 21}

PASS_RUSH_DRILL = "PASS_RUSH_DRILL"   # drill_name that proves a Combine pass-rush rep exists
DL_DRILL_TYPE = "SKILL_DRILLS_DL"     # drill_type used for the "distinct DL drills" count
TIMED_DRILLS = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump"]

# Alignment buckets for rush snaps (anything else, incl. NaN, becomes OTHER)
ALIGN_BUCKETS = ["EDGE", "INTERIOR_LINE", "OLB", "MLB"]
ALIGN_ORDER = ALIGN_BUCKETS + ["OTHER"]  # fixed order also breaks ties deterministically

# Plot: label a player if within this distance of either threshold line
LABEL_MARGIN_EDGE_SHARE = 0.08
LABEL_MARGIN_DROP_RATE = 0.06

# Category names. CATEGORY_ORDER is used only to sort the output (population first).
CORE, OUTSIDE = "CORE_EDGE", "OUTSIDE_LABEL_CANDIDATE"
LIMITED, HYBRID = "LIMITED_SAMPLE", "OFF_BALL_HYBRID"
INTERIOR, NO_RUSH, NO_TRACK = "INTERIOR_RUSHER", "NO_NFL_PASS_RUSH", "NO_COMBINE_TRACKING"
CATEGORY_ORDER = [CORE, OUTSIDE, LIMITED, HYBRID, INTERIOR, NO_RUSH, NO_TRACK]
CATEGORY_COLORS = {
    CORE: "#1b9e77", OUTSIDE: "#e7298a", LIMITED: "#e6ab02", HYBRID: "#7570b3",
    INTERIOR: "#d95f02", NO_RUSH: "#999999", NO_TRACK: "#666666",
}

# Run from the project root regardless of where Python was launched, so that the
# relative "data/..." paths below always resolve.
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
for folder in ("notes", "figs"):
    Path(folder).mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
players = pd.read_csv("data/players.csv")
combine = pd.read_csv("data/combine_results.csv")
career = pd.read_csv("data/player_career_successes.csv")
games = pd.read_csv("data/games.csv")
# Only the player_play / tracking columns we use (these are large files)
pp = pd.read_csv(
    "data/player_play.csv",
    usecols=["game_id", "play_id", "nfl_id", "lined_up_position", "blitzing", "pass_result",
             "play_nullified_by_penalty", "time_to_pressure", "sack", "player_get_off"],
)
track = pd.read_csv("data/combine_tracking.csv",
                    usecols=["nfl_id", "drill_type", "drill_name", "attempt", "event_id"])

# One-row-per-player tables must really be one row per player, or the left
# merges later would silently duplicate players.
for name, df in [("players", players), ("combine_results", combine), ("career", career)]:
    assert df["nfl_id"].is_unique, f"{name} has duplicate nfl_id rows"
assert games["game_id"].is_unique, "games.csv has duplicate game_id rows"

# ---------------------------------------------------------------------------
# 2. BASE POPULATION CHECK
# ---------------------------------------------------------------------------
# WHY: the study population was defined as the DE/OLB labels. If the file ever
# changes, we want to fail loudly instead of quietly analysing a different set.
label_mask = players["nfl_position"].isin(LABEL_POSITIONS)
assert label_mask.sum() == EXPECTED_LABEL_COUNT, (
    f"Expected {EXPECTED_LABEL_COUNT} DE/OLB, found {label_mask.sum()}")
by_year = players[label_mask].groupby("draft_year").size().to_dict()
assert by_year == EXPECTED_LABEL_BY_YEAR, f"DE/OLB by draft year is {by_year}"

# ---------------------------------------------------------------------------
# 3. CLEAN PLAYER_PLAY: duplicates, regular season only, non-nullified plays
# ---------------------------------------------------------------------------
# WHY: one row per (game, play, player) is assumed everywhere; a duplicate
# would double-count rushes.
assert not pp.duplicated(["game_id", "play_id", "nfl_id"]).any(), "duplicate (game_id, play_id, nfl_id)"

# Attach season / season_type. validate="many_to_one" guarantees we don't multiply rows.
pp = pp.merge(games[["game_id", "season", "season_type"]], on="game_id", how="left", validate="many_to_one")
assert pp["season_type"].notna().all(), "player_play has game_ids missing from games.csv"

# WHY: preseason and postseason snaps are not comparable (rotations, starters
# resting, different opponents), so only REG-season snaps are counted.
n_all = len(pp)
pp = pp[pp["season_type"] == "REG"]
# WHY: a play wiped out by a penalty did not officially happen, so its
# rush/sack/pressure should not count. Keep anything not flagged "Y".
pp = pp[pp["play_nullified_by_penalty"] != "Y"].copy()
print(f"player_play rows: {n_all:,} total -> {len(pp):,} after REG-only + non-nullified filter")

assert (pp["season_type"] == "REG").all(), "non-REG rows leaked through"
assert not pp.duplicated(["game_id", "play_id", "nfl_id"]).any(), "duplicates after filtering"

# blitzing is stored as True / False / NaN. For linemen: True = rushed the passer,
# False = dropped into coverage, NaN = play not charted as rush/coverage.
assert set(pp["blitzing"].dropna().unique()) <= {True, False}, "unexpected blitzing values"
pp["is_rush"] = pp["blitzing"].eq(True)
pp["is_drop"] = pp["blitzing"].eq(False)
# Uncharted snaps (blitzing NaN) are never treated as rush or drop. They are split by play type because
# they mean different things: with no pass_result it is a run play (not studied), with a pass_result it
# is a pass play the tracking data did not chart as rush/coverage (a data gap worth seeing).
pp["is_run_snap"] = pp["blitzing"].isna() & pp["pass_result"].isna()
pp["is_uncharted_pass_snap"] = pp["blitzing"].isna() & pp["pass_result"].notna()

# Collapse lined_up_position into the five alignment buckets (NaN -> OTHER).
pp["align"] = pp["lined_up_position"].where(pp["lined_up_position"].isin(ALIGN_BUCKETS), "OTHER")

rush = pp[pp["is_rush"]]  # the pass-rush snaps, used by usage and alignment stats below

# Data-quality note: a few "rushes" occur on plays with no pass_result (run plays). They still count
# toward usage and the sample minimum (blitzing==True is the stated definition of a rush), but WHY they
# are removed from pressure stats: with no pass there is no QB to pressure, so they would dilute the rates.
rush_pass_plays = rush[rush["pass_result"].notna()]
n_rush_nonpass = len(rush) - len(rush_pass_plays)

# ---------------------------------------------------------------------------
# 4. PER-PLAYER USAGE, ALIGNMENT AND PRODUCTION (all players in player_play)
# ---------------------------------------------------------------------------
# Counts of rush / drop / run / uncharted-pass snaps per player.
usage = pp.groupby("nfl_id").agg(
    pass_rushes=("is_rush", "sum"),
    coverage_drops=("is_drop", "sum"),
    run_snaps=("is_run_snap", "sum"),
    uncharted_pass_snaps=("is_uncharted_pass_snap", "sum"),
)
usage["charted_snaps"] = usage["pass_rushes"] + usage["coverage_drops"]
# Seasons with >= 1 charted snap (a snap that was a rush or a drop).
usage["seasons_with_snap"] = (
    pp[pp["is_rush"] | pp["is_drop"]].groupby("nfl_id")["season"].nunique().reindex(usage.index).fillna(0).astype(int)
)

# Rush alignment counts (columns = buckets) and shares of the player's own rushes.
align_counts = (
    pd.crosstab(rush["nfl_id"], rush["align"]).reindex(columns=ALIGN_ORDER, fill_value=0)
)
align_share = align_counts.div(align_counts.sum(axis=1), axis=0)
align_share.columns = [f"share_{c.lower()}" for c in ALIGN_ORDER]

# Production on rush snaps that happened on real pass plays only: pressures (time_to_pressure present),
# sacks (half sacks = 0.5), get-off. pass_rushes_on_pass_plays is the matching denominator for pressure_rate.
production = rush_pass_plays.groupby("nfl_id").agg(
    pass_rushes_on_pass_plays=("is_rush", "sum"),
    pressures=("time_to_pressure", "count"),   # count() ignores NaN -> number of pressured rushes
    sacks=("sack", "sum"),                      # NaN ignored; split sacks are 0.5
    median_get_off=("player_get_off", "median"),
)

stats = usage.join(align_counts.add_prefix("rushes_")).join(align_share).join(production)

# ---------------------------------------------------------------------------
# 5. CANDIDATE POOL = all DE/OLB + anyone with enough EDGE-aligned rushes
# ---------------------------------------------------------------------------
# WHY: this lets us see whether people outside the DE/OLB label play edge, without
# auto-including them.
edge_rushes = stats["rushes_EDGE"].reindex(players["nfl_id"]).fillna(0)
in_pool = label_mask.to_numpy() | (edge_rushes.to_numpy() >= OUTSIDE_LABEL_MIN_EDGE_RUSHES)
pool = players.loc[in_pool, ["nfl_id", "display_name", "nfl_position", "draft_year",
                             "draft_round", "draft_overall_pick"]].copy()
pool = pool.rename(columns={"display_name": "name", "draft_overall_pick": "overall_pick"})
pool["is_label_player"] = pool["nfl_position"].isin(LABEL_POSITIONS)
pool["undrafted"] = pool["overall_pick"].isna()

df = pool.merge(stats.reset_index(), on="nfl_id", how="left")
# Players with no REG snaps at all have NaN from the left join: counts are really 0.
count_cols = (["pass_rushes", "pass_rushes_on_pass_plays", "coverage_drops", "run_snaps", "uncharted_pass_snaps",
               "charted_snaps", "seasons_with_snap", "pressures", "sacks"] + [f"rushes_{c}" for c in ALIGN_ORDER])
df[count_cols] = df[count_cols].fillna(0)

# Derived rates. Left as NaN (not 0) when the denominator is 0: "no data" != "0%".
df["drop_rate"] = (df["coverage_drops"] / df["charted_snaps"]).where(df["charted_snaps"] > 0)
df["rushes_per_season"] = (df["pass_rushes"] / df["seasons_with_snap"]).where(df["seasons_with_snap"] > 0)
df["pressure_rate"] = (df["pressures"] / df["pass_rushes_on_pass_plays"]).where(df["pass_rushes_on_pass_plays"] > 0)
# Weight for later models: players with more real pass-play rushes carry more information.
df["rush_weight"] = df["pass_rushes_on_pass_plays"]
# Hybrid band flag: a real edge/interior mix (share in [lo, hi)). NaN share (no rushes) compares False.
df["is_hybrid"] = ((df["pass_rushes"] > 0)
                   & (df["share_edge"] >= HYBRID_EDGE_SHARE[0]) & (df["share_edge"] < HYBRID_EDGE_SHARE[1]))
# Most common rush alignment (ties broken by ALIGN_ORDER, i.e. EDGE first), plus a tie marker.
rush_cols = [f"rushes_{c}" for c in ALIGN_ORDER]
df["top_alignment"] = df[rush_cols].idxmax(axis=1).str.replace("rushes_", "", regex=False).where(df["pass_rushes"] > 0)
df["alignment_tie"] = (df[rush_cols].eq(df[rush_cols].max(axis=1), axis=0).sum(axis=1) > 1) & (df["pass_rushes"] > 0)

# ---------------------------------------------------------------------------
# 6. CAREER, COMBINE AND COMBINE-TRACKING INFO
# ---------------------------------------------------------------------------
# Career totals / honours (left join: players with no career row get NaN, kept visible).
df = df.merge(
    career[["nfl_id", "career_defensive_snaps", "career_games_active", "career_games_started",
            "pro_bowl_original_ballot", "ap_all_pro_1st_team", "ap_all_pro_2nd_team"]]
    .rename(columns={"pro_bowl_original_ballot": "pro_bowl", "ap_all_pro_1st_team": "all_pro_1st",
                     "ap_all_pro_2nd_team": "all_pro_2nd"}),
    on="nfl_id", how="left",
)

# Combine measurements and which timed drills are blank (NaN) for each player.
comb = combine[["nfl_id", "combine_position", "combine_weight", "arm_length"] + TIMED_DRILLS]
df = df.merge(comb, on="nfl_id", how="left")
df["has_combine_row"] = df["nfl_id"].isin(combine["nfl_id"])
# A player with no combine row has every drill missing (NaN after the left join), which is correct.
df["missing_timed_drills"] = df[TIMED_DRILLS].isna().apply(lambda r: ";".join(r.index[r]), axis=1)
df["n_missing_timed_drills"] = df[TIMED_DRILLS].isna().sum(axis=1)
df = df.drop(columns=TIMED_DRILLS)

# Combine tracking: pass-rush drill reps and distinct DL drills.
# WHY drill_name (not drill_type) for the pass-rush test: PASS_RUSH_DRILL is filed
# under SKILL_DRILLS_DL for linemen and SKILL_DRILLS_LB for linebackers/OLBs, and the
# OL set has a different drill (PASS_RUSH_DROP) that we must NOT match.
pr_rows = track[track["drill_name"] == PASS_RUSH_DRILL]
# One attempt = one distinct (event_id, attempt) so each recorded rep is counted once, not once per 10 Hz frame.
pr_attempts = pr_rows.drop_duplicates(["nfl_id", "event_id", "attempt"]).groupby("nfl_id").size()
dl_drills = track[track["drill_type"] == DL_DRILL_TYPE].groupby("nfl_id")["drill_name"].nunique()
df["has_pass_rush_drill"] = df["nfl_id"].isin(pr_rows["nfl_id"])
df["n_dl_drills"] = df["nfl_id"].map(dl_drills).fillna(0).astype(int)
df["n_pass_rush_attempts"] = df["nfl_id"].map(pr_attempts).fillna(0).astype(int)


# ---------------------------------------------------------------------------
# 7. FLAGS + CATEGORY
# ---------------------------------------------------------------------------
def audit_player(r):
    """Return (category, flags, reason) for one player row.

    flags lists EVERY rule tripped; category is the FIRST matching rule in the
    required order (1 no tracking, 2 no rushes, 3 interior, 4 off-ball, 5 limited,
    6 core / 7 outside-label candidate).
    """
    has_rushes = r["pass_rushes"] > 0
    flags = []
    # Flags are evaluated independently so a player shows every problem, not just the first.
    if not r["has_pass_rush_drill"]:
        flags.append("no_combine_tracking")
    if not has_rushes:
        flags.append("no_nfl_pass_rush")
    low_edge = has_rushes and r["share_edge"] < MIN_EDGE_SHARE
    interior_top = has_rushes and r["top_alignment"] == "INTERIOR_LINE"
    offball_top = has_rushes and r["top_alignment"] in ("OLB", "MLB")
    high_drop = has_rushes and pd.notna(r["drop_rate"]) and r["drop_rate"] > MAX_DROP_RATE
    low_sample = has_rushes and r["pass_rushes"] < MIN_RUSHES
    if low_edge:
        flags.append("low_edge_share")
    if interior_top:
        flags.append("interior_most_common")
    if high_drop:
        flags.append("high_drop_rate")
    if offball_top:
        flags.append("offball_most_common")
    if low_sample:
        flags.append("low_sample")
    if r["is_hybrid"]:
        flags.append("hybrid_edge")   # informational only: does not change the category
    if has_rushes and r["alignment_tie"]:
        flags.append("alignment_tie")
    if not r["is_label_player"]:
        flags.append("outside_de_olb_label")

    # Category: strict first-match order.
    if not r["has_pass_rush_drill"]:
        cat, why = NO_TRACK, "No PASS_RUSH_DRILL in Combine tracking data."
    elif not has_rushes:
        cat, why = NO_RUSH, "Zero regular-season pass rushes."
    elif low_edge and interior_top:
        cat, why = INTERIOR, (f"Only {r['share_edge']:.0%} of rushes from EDGE; "
                              f"mostly interior ({r['share_interior_line']:.0%}).")
    elif high_drop or offball_top:
        bits = []
        if high_drop:
            bits.append(f"drops in coverage on {r['drop_rate']:.0%} of snaps (> {MAX_DROP_RATE:.0%})")
        if offball_top:
            bits.append(f"most rushes from {r['top_alignment']} alignment")
        cat, why = HYBRID, "Off-ball hybrid: " + " and ".join(bits) + "."
    elif low_sample:
        cat, why = LIMITED, (f"Edge role but only {int(r['pass_rushes'])} rushes (< {MIN_RUSHES}).")
    elif r["is_label_player"]:
        cat, why = CORE, (f"{int(r['pass_rushes'])} rushes, {r['share_edge']:.0%} from EDGE, "
                          f"{r['drop_rate']:.0%} drop rate, has pass-rush drill.")
    else:
        cat, why = OUTSIDE, (f"Listed {r['nfl_position']} but passes all CORE_EDGE rules "
                             f"({int(r['pass_rushes'])} rushes, {r['share_edge']:.0%} EDGE); review manually.")
    return pd.Series({"category": cat, "flags": ";".join(flags), "reason": why})


df = pd.concat([df, df.apply(audit_player, axis=1)], axis=1)

# ---------------------------------------------------------------------------
# 7b. TWO ANALYSIS POPULATIONS
# ---------------------------------------------------------------------------
# WHY two: they answer different questions, so they need different denominators.
# in_role_analysis = "did he earn an edge role?" -> every DE/OLB except interior rushers (misses such as
# 0-rush players stay in as failures to earn a role, which avoids survivorship bias).
df["in_role_analysis"] = df["is_label_player"] & (INCLUDE_INTERIOR_IN_ROLE | (df["category"] != INTERIOR))
# in_pressure_analysis = "how well did he rush once he played?" -> CORE_EDGE only.
df["in_pressure_analysis"] = df["category"] == CORE

# ---------------------------------------------------------------------------
# 8. SANITY CHECKS ON THE RESULT
# ---------------------------------------------------------------------------
assert df["nfl_id"].is_unique, "a player appears more than once"
assert df["category"].isin(CATEGORY_ORDER).all(), "a player has no valid category"
assert df["category"].notna().all() and len(df) == len(pool), "every player must get exactly one category"
assert df["is_label_player"].sum() == EXPECTED_LABEL_COUNT, "DE/OLB count changed during processing"
assert (pp["season_type"] == "REG").all()
# Every non-label pool member must have met the EDGE-rush entry bar.
assert (df.loc[~df["is_label_player"], "rushes_EDGE"] >= OUTSIDE_LABEL_MIN_EDGE_RUSHES).all()
# Hybrids are an EDGE-share band flag only: they must sit at/above the INTERIOR_RUSHER cutoff
# and therefore can never be classified INTERIOR_RUSHER.
assert (df.loc[df["is_hybrid"], "share_edge"] >= MIN_EDGE_SHARE).all(), "hybrid below MIN_EDGE_SHARE"
assert (df.loc[df["is_hybrid"], "category"] != INTERIOR).all(), "a hybrid was classified INTERIOR_RUSHER"
# Pressure stats come from a subset of rushes, so they can never exceed total rushes.
assert (df["pass_rushes_on_pass_plays"] <= df["pass_rushes"]).all()

# ---------------------------------------------------------------------------
# 9. WRITE THE PER-PLAYER TABLE
# ---------------------------------------------------------------------------
df["category"] = pd.Categorical(df["category"], categories=CATEGORY_ORDER, ordered=True)
df = df.sort_values(["category", "draft_year", "name"]).reset_index(drop=True)
df["category"] = df["category"].astype(str)

col_order = [
    "nfl_id", "name", "nfl_position", "draft_year", "draft_round", "overall_pick", "undrafted",
    "category", "flags", "reason", "in_role_analysis", "in_pressure_analysis",
    "seasons_with_snap", "charted_snaps", "run_snaps", "uncharted_pass_snaps",
    "pass_rushes", "pass_rushes_on_pass_plays", "rush_weight", "coverage_drops", "drop_rate",
    "rushes_per_season",
    "share_edge", "share_interior_line", "share_olb", "share_mlb", "share_other", "top_alignment", "is_hybrid",
    "pressures", "pressure_rate", "sacks", "median_get_off",
    "career_defensive_snaps", "career_games_active", "career_games_started",
    "pro_bowl", "all_pro_1st", "all_pro_2nd",
    "has_combine_row", "combine_position", "combine_weight", "arm_length",
    "missing_timed_drills", "n_missing_timed_drills",
    "has_pass_rush_drill", "n_dl_drills", "n_pass_rush_attempts",
]
df[col_order].to_csv("notes/population_audit.csv", index=False)

# ---------------------------------------------------------------------------
# 10. WRITE THE MARKDOWN SUMMARY
# ---------------------------------------------------------------------------
counts = (pd.crosstab(pd.Categorical(df["category"], categories=CATEGORY_ORDER), df["draft_year"])
          .rename_axis(index="category"))
counts["Total"] = counts.sum(axis=1)
counts.loc["Total"] = counts.sum()


def md_table(frame):
    """Render a DataFrame as a GitHub markdown table (avoids needing the tabulate package)."""
    cols = [str(c) for c in frame.columns]  # year columns are ints
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def player_table(sub, with_category=False):
    """Compact per-player table used for the CORE_EDGE, hybrid and outside-label lists."""
    t = pd.DataFrame({
        "Name": sub["name"], "Pos": sub["nfl_position"], "Draft yr": sub["draft_year"],
        "Rushes": sub["pass_rushes"].astype(int),
        "EDGE share": sub["share_edge"].map("{:.0%}".format),
        "Drop rate": sub["drop_rate"].map("{:.1%}".format),
        "Pressure rate": sub["pressure_rate"].map("{:.1%}".format),
        "Flags": sub["flags"].replace("", "-"),
    })
    if with_category:
        t.insert(3, "Category", sub["category"])
    return md_table(t)


core = df[df["category"] == CORE]
outside = df[df["category"] == OUTSIDE]
hybrids = df[df["is_hybrid"]]

# Size of each analysis population by draft year (+ total), so the two denominators are explicit.
pop_sizes = pd.DataFrame({
    "population": ["in_role_analysis (earned an edge role?)", "in_pressure_analysis (CORE_EDGE: how well did he rush?)"],
    **{str(y): [int(df.loc[df["in_role_analysis"] & (df["draft_year"] == y)].shape[0]),
                int(df.loc[df["in_pressure_analysis"] & (df["draft_year"] == y)].shape[0])]
       for y in sorted(df["draft_year"].unique())},
    "Total": [int(df["in_role_analysis"].sum()), int(df["in_pressure_analysis"].sum())],
})

summary_md = f"""# Population audit summary

Generated by `src/population_audit.py`. Regular-season, non-nullified plays only.
Full per-player table: `notes/population_audit.csv`.

## Counts by category x draft year

{md_table(counts.reset_index().rename(columns={"index": "category"}))}

## Analysis populations by draft year

{md_table(pop_sizes)}

`INCLUDE_INTERIOR_IN_ROLE = {INCLUDE_INTERIOR_IN_ROLE}`. The role population is DE/OLB label players
(INTERIOR_RUSHER excluded unless that constant is True); 0-rush players stay in as misses.
`rush_weight` (= `pass_rushes_on_pass_plays`) is provided for weighting by sample size.

## Thresholds used

| Constant | Value | Meaning |
|---|---|---|
| MIN_RUSHES | {MIN_RUSHES} | fewer REG pass rushes -> LIMITED_SAMPLE (~two games of rushing: enough to confirm a role; small samples are weighted by rushes later, not excluded) |
| MIN_EDGE_SHARE | {MIN_EDGE_SHARE} | min share of rushes from EDGE alignment (below it, with INTERIOR_LINE most common -> INTERIOR_RUSHER) |
| MAX_DROP_RATE | {MAX_DROP_RATE} | drops / (rushes + drops) above this -> OFF_BALL_HYBRID |
| OUTSIDE_LABEL_MIN_EDGE_RUSHES | {OUTSIDE_LABEL_MIN_EDGE_RUSHES} | EDGE-aligned REG rushes needed for a non-DE/OLB player to enter the pool |
| HYBRID_EDGE_SHARE | {HYBRID_EDGE_SHARE} | EDGE share in [low, high) sets the `is_hybrid` flag only; the category is unchanged |
| INCLUDE_INTERIOR_IN_ROLE | {INCLUDE_INTERIOR_IN_ROLE} | whether INTERIOR_RUSHER players are in `in_role_analysis` |

Rush = `blitzing == True`; drop = `blitzing == False`. This study measures pass rush only, not run defense.
Snaps where `blitzing` is NaN are mostly run plays and are excluded from all rates (`run_snaps` = NaN
`blitzing` with no `pass_result`; `uncharted_pass_snaps` = NaN `blitzing` on a pass play).
Pressure = `time_to_pressure` not null. Pressure rate, sacks and get-off use only rushes on pass plays
(`pass_result` not NaN); `pass_rushes` (usage and sample minimum) includes all rushes.

## Hybrid players ({len(hybrids)}): EDGE share in [{HYBRID_EDGE_SHARE[0]}, {HYBRID_EDGE_SHARE[1]})

{player_table(hybrids, with_category=True) if len(hybrids) else "_None._"}

## CORE_EDGE players ({len(core)})

{player_table(core)}

## OUTSIDE_LABEL_CANDIDATE players for manual review ({len(outside)})

{player_table(outside) if len(outside) else "_None._"}
"""
Path("notes/population_summary.md").write_text(summary_md, encoding="utf-8")

# ---------------------------------------------------------------------------
# 11. SCATTER PLOT: EDGE share vs drop rate
# ---------------------------------------------------------------------------
# Only players with at least one charted rush/drop have both coordinates.
plot_df = df.dropna(subset=["share_edge", "drop_rate"])
n_not_plotted = len(df) - len(plot_df)

fig, ax = plt.subplots(figsize=(11, 8))
for cat in CATEGORY_ORDER:
    sub = plot_df[plot_df["category"] == cat]
    if sub.empty:
        continue
    # Area proportional to rush count (marker size is area in points^2); +20 keeps tiny samples visible.
    ax.scatter(sub["share_edge"], sub["drop_rate"], s=20 + sub["pass_rushes"] * 0.5,
               color=CATEGORY_COLORS[cat], alpha=0.65, edgecolor="black", linewidth=0.5,
               label=f"{cat} (n={len(sub)})")

# Threshold lines: the decision boundaries on this plane.
# Hybrid band (light gray) drawn first so points and lines sit on top of it. WHY: shows who is in the
# edge/interior mix zone without implying a separate category.
ax.axvspan(HYBRID_EDGE_SHARE[0], HYBRID_EDGE_SHARE[1], color="lightgray", alpha=0.5, zorder=0)
ax.text((HYBRID_EDGE_SHARE[0] + HYBRID_EDGE_SHARE[1]) / 2, 0.01,
        f"hybrid band\n{HYBRID_EDGE_SHARE[0]:.2f}-{HYBRID_EDGE_SHARE[1]:.2f}",
        transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="dimgray")
ax.axvline(MIN_EDGE_SHARE, color="black", linestyle="--", linewidth=1)
ax.axhline(MAX_DROP_RATE, color="black", linestyle="--", linewidth=1)
ax.text(MIN_EDGE_SHARE + 0.005, ax.get_ylim()[1] * 0.98, f"MIN_EDGE_SHARE = {MIN_EDGE_SHARE}",
        rotation=90, va="top", ha="left", fontsize=8)
ax.text(0.005, MAX_DROP_RATE + 0.005, f"MAX_DROP_RATE = {MAX_DROP_RATE}", fontsize=8, va="bottom")

# Label only players close to either threshold line (where the rule choice matters).
near = plot_df[((plot_df["share_edge"] - MIN_EDGE_SHARE).abs() <= LABEL_MARGIN_EDGE_SHARE)
               | ((plot_df["drop_rate"] - MAX_DROP_RATE).abs() <= LABEL_MARGIN_DROP_RATE)]
# Alternate label offsets so neighbouring names are less likely to overprint each other.
offsets = [(8, 8), (8, -12), (-8, 8), (-8, -12)]
for i, (_, r) in enumerate(near.sort_values(["share_edge", "drop_rate"]).iterrows()):
    dx, dy = offsets[i % len(offsets)]
    ax.annotate(r["name"], (r["share_edge"], r["drop_rate"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=7, ha="left" if dx > 0 else "right",
                arrowprops=dict(arrowstyle="-", color="gray", linewidth=0.5))

ax.set_xlabel("Share of pass rushes from EDGE alignment")
ax.set_ylabel("Drop rate = drops / (rushes + drops)")
ax.set_title("Population map: who is an edge rusher?\n(point size = number of REG pass rushes)")
ax.set_xlim(-0.03, 1.03)
ax.set_ylim(bottom=-0.02)
ax.legend(title="Category", loc="upper left", fontsize=8, bbox_to_anchor=(1.01, 1.0))
fig.text(0.01, 0.01, f"{n_not_plotted} players with no charted rush/drop snaps are not plotted.", fontsize=7)
fig.tight_layout()
fig.savefig("figs/population_map.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 12. TERMINAL SUMMARY
# ---------------------------------------------------------------------------
print(f"\nCandidate pool: {len(df)} players "
      f"({int(df['is_label_player'].sum())} DE/OLB + {int((~df['is_label_player']).sum())} outside-label)")
print(f"Rush snaps on plays with no pass_result: {n_rush_nonpass} of {len(rush)} "
      "(kept in usage/sample minimum, dropped from pressure_rate, sacks, median_get_off)")
print("\nCounts by category x draft year:")
print(counts.to_string())
print(f"\nAnalysis populations: in_role_analysis = {int(df['in_role_analysis'].sum())}, "
      f"in_pressure_analysis = {int(df['in_pressure_analysis'].sum())} "
      f"(INCLUDE_INTERIOR_IN_ROLE = {INCLUDE_INTERIOR_IN_ROLE})")
print(f"\nHybrid players ({len(hybrids)}), EDGE share in [{HYBRID_EDGE_SHARE[0]}, {HYBRID_EDGE_SHARE[1]}):")
print(hybrids[["name", "nfl_position", "draft_year", "category", "pass_rushes", "share_edge"]]
      .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print("\nFlag frequencies:")
print(df["flags"].str.split(";").explode().replace("", pd.NA).value_counts().to_string())
low_edge_core = core[core["flags"].str.contains("low_edge_share")]
if len(low_edge_core):
    print(f"\nWARNING: {len(low_edge_core)} CORE_EDGE player(s) have EDGE share < {MIN_EDGE_SHARE} "
          "(rule 3 only fires when INTERIOR_LINE is the top alignment): " + ", ".join(low_edge_core["name"]))
print(f"\nCORE_EDGE ({len(core)}):")
print(core[["name", "nfl_position", "draft_year", "pass_rushes", "share_edge", "drop_rate"]]
      .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
if len(outside):
    print(f"\nOUTSIDE_LABEL_CANDIDATE ({len(outside)}) - review manually:")
    print(outside[["name", "nfl_position", "draft_year", "pass_rushes", "share_edge", "drop_rate"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print("\nWrote notes/population_audit.csv, notes/population_summary.md, figs/population_map.png")
