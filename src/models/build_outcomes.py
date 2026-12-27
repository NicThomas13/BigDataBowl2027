"""Build the role-population outcomes. Run from the project root."""

from pathlib import Path

import numpy as np
import pandas as pd

# WHAT: Set the role threshold and exposure window; WHY: make the definition reproducible.
EARNED_ROLE_SNAPS_PER_SEASON = 100
SEASONS_AVAILABLE = {2023: 3, 2024: 2, 2025: 1}
UNDRAFTED_PICK = 260


def main():
    # WHAT: Load the audited population; WHY: never redefine the inclusion decisions here.
    audit = pd.read_csv("notes/population_audit.csv")
    role = audit.loc[audit["in_role_analysis"],
                     ["nfl_id", "name", "category", "draft_year", "in_role_analysis",
                      "in_pressure_analysis", "rush_weight"]].copy()
    assert role["nfl_id"].is_unique, "Duplicate role-population nfl_id"
    players = pd.read_csv("data/players.csv",
                          usecols=["nfl_id", "nfl_position", "draft_overall_pick"])
    career = pd.read_csv("data/player_career_successes.csv",
                         usecols=["nfl_id", "career_defensive_snaps"])
    role = role.merge(players, on="nfl_id", validate="one_to_one")
    role = role.merge(career, on="nfl_id", how="left", validate="one_to_one")
    assert role["nfl_position"].isin(["DE", "OLB"]).all()
    assert role["career_defensive_snaps"].notna().all(), "Missing career snaps must be investigated"
    seasons = role["draft_year"].map(SEASONS_AVAILABLE)
    assert seasons.notna().all() and (seasons > 0).all(), "Unknown draft year or invalid exposure"

    # WHAT: Restrict plays to valid regular-season snaps; WHY: match the population audit.
    cols = ["game_id", "play_id", "nfl_id", "blitzing", "pass_result",
            "play_nullified_by_penalty", "time_to_pressure", "player_get_off", "sack"]
    plays = pd.read_csv("data/player_play.csv", usecols=cols)
    assert not plays.duplicated(["game_id", "play_id", "nfl_id"]).any()
    games = pd.read_csv("data/games.csv", usecols=["game_id", "season_type"])
    plays = plays.merge(games, on="game_id", how="left", validate="many_to_one")
    assert plays["season_type"].notna().all(), "Unknown game_id"
    plays = plays.loc[plays["nfl_id"].isin(role["nfl_id"])
                      & plays["season_type"].eq("REG")
                      & plays["play_nullified_by_penalty"].ne("Y")].copy()
    rush = plays.loc[plays["blitzing"].eq(True)].copy()
    usage = rush.groupby("nfl_id").size().rename("rushes")
    passed = rush.loc[rush["pass_result"].notna()]
    production = passed.groupby("nfl_id").agg(
        rushes_on_pass_plays=("pass_result", "size"),
        pressures=("time_to_pressure", "count"),
        median_get_off=("player_get_off", "median"), sacks=("sack", "sum"))
    role = role.join(usage, on="nfl_id").join(production, on="nfl_id")
    counts = ["rushes", "rushes_on_pass_plays", "pressures", "sacks"]
    role[counts] = role[counts].fillna(0)
    role["pressure_rate"] = (role["pressures"] / role["rushes_on_pass_plays"]
                             .replace(0, np.nan))
    role["snaps_per_season"] = role["career_defensive_snaps"] / seasons
    role["earned_role"] = role["snaps_per_season"].ge(EARNED_ROLE_SNAPS_PER_SEASON)
    role["drafted"] = role["draft_overall_pick"].notna()
    role = role.rename(columns={"draft_overall_pick": "draft_pick"})
    role["draft_pick_filled"] = role["draft_pick"].fillna(UNDRAFTED_PICK)
    assert np.allclose(role["rush_weight"], role["rushes_on_pass_plays"]), "Audit weights disagree"
    assert len(role) == audit["in_role_analysis"].sum() and role["nfl_id"].is_unique
    Path("data_out").mkdir(exist_ok=True)
    role.to_csv("data_out/outcomes.csv", index=False)
    print(f"Saved outcomes for {len(role)} role players; {role['in_pressure_analysis'].sum()} pressure players.")


if __name__ == "__main__":
    main()
