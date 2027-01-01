"""
Do players who moved a certain way in Combine drills move that way on NFL pass rushes? (Steps 1-2)
Run after the run-and-club, hoop and game_moves scripts:  python src/translation/drill_to_game.py
Uses only the continuous measures in data_out/rush_moves.csv, never the move-type labels.
Writes data_out/translation_players.csv, translation_tests.csv, translation_models.csv and translation_added.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "run_and_club"))
import analysis as rc  # tested helpers from the run-and-club script (importing it also moves us to the project root)

MIN_SECONDS = 2.0   # a rush shorter than this has no time to turn, so it would look like "no movement"
MIN_PRESSURES = 5   # a median over fewer qualifying blocked pressures is too noisy, so such players are left out of those tests
ALL_CLASSES = [("All classes 2023-2025", rc.ALL_YEARS)]
GAME = ["game_speed_kept", "game_total_turn", "game_speed_kept_pressures", "game_turn_pressures", "get_off"]
rc.OUTCOME_COLUMNS.update(GAME)  # game movement is an outcome here, so the model code refuses to use it as a predictor
TESTS = [  # the planned pairs, nothing else (test, Combine or game measure x, game measure y)
    ("1 club phase vs NFL speed_kept", "t_club_z", "game_speed_kept"),
    ("2 club phase vs NFL total_turn on pressures", "t_club_z", "game_turn_pressures"),
    ("3 run to the turn vs NFL get_off", "t_to_turn_z", "get_off"),
    ("4 hoop speed_kept vs NFL speed_kept", "hoop_speed_kept_z", "game_speed_kept"),
    ("5 hoop turn_radius vs NFL total_turn on pressures", "hoop_turn_radius_z", "game_turn_pressures"),
    ("6a NFL speed_kept vs pressure_rate", "game_speed_kept", "pressure_rate"),
    ("6b NFL total_turn vs pressure_rate", "game_total_turn", "pressure_rate"),
    ("6c NFL get_off vs pressure_rate", "get_off", "pressure_rate"),
]


def build_players():
    """WHAT: one row per pressure player with game movement medians (qualifying rushes only) and Combine measures. WHY: every test reads this one table."""
    rushes = pd.read_csv("data_out/rush_moves.csv")
    unblocked = rushes["pressure"] & rushes["unblocked_pressure"].eq(True)
    good = rushes[(rushes["window_seconds"] >= MIN_SECONDS) & ~unblocked]  # fair windows, no unblocked pressures
    blocked = good[good["pressure"]]
    base, _ = rc.load_population()
    keep = ["nfl_id", "name", "draft_year", "draft_round", "round_group", "log_pick", "undrafted", "forty", "pressure_rate"]
    players = base[base["in_pressure_analysis"]][keep].copy()
    everything = good.groupby("nfl_id").agg(n_qualifying=("window_seconds", "size"), game_speed_kept=("speed_kept", "median"),
                                            game_total_turn=("total_turn", "median"))
    pressures = blocked.groupby("nfl_id").agg(n_qual_pressures=("window_seconds", "size"), game_speed_kept_pressures=("speed_kept", "median"),
                                              game_turn_pressures=("total_turn", "median"))
    players = players.merge(everything, on="nfl_id", how="left").merge(pressures, on="nfl_id", how="left")
    players["n_qual_pressures"] = players["n_qual_pressures"].fillna(0)
    too_few = players["n_qual_pressures"] < MIN_PRESSURES
    players.loc[too_few, ["game_speed_kept_pressures", "game_turn_pressures"]] = np.nan
    players = players.merge(rushes.groupby("nfl_id")["get_off"].median(), on="nfl_id", how="left")  # get-off over all rushes, as before
    drill = pd.read_csv("data_out/run_and_club_features.csv", usecols=["nfl_id", "t_club_z", "t_to_turn_z"])
    hoop = pd.read_csv("data_out/hoop_features.csv", usecols=["nfl_id", "speed_kept_z", "turn_radius_z"])
    hoop = hoop.rename(columns={"speed_kept_z": "hoop_speed_kept_z", "turn_radius_z": "hoop_turn_radius_z"})
    return players.merge(drill, on="nfl_id", how="left").merge(hoop, on="nfl_id", how="left")


def benjamini_hochberg(p_values):
    """WHAT: Benjamini-Hochberg adjusted p-values (q-values), skipping missing ones. WHY: with many tests some look good by chance; q controls that."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    scaled = p[order] * len(order) / np.arange(1, len(order) + 1)
    q[order] = np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])
    return q


def run_tests(players):
    """WHAT: Spearman rho, p and R-squared for each planned pair, plain and controlling for the forty, with q-values. WHY: does the drill match the game, beyond straight-line speed?"""
    rows = []
    for label, x, y in TESTS:
        plain = rc.association(players, x, y)
        controlled = rc.partial_spearman(players, x, y, ["forty"])
        rows.append({"test": label, "x": x, "y": y, "n": plain["n"], "rho": plain["rho"], "p": plain["p"], "R2": plain["r2"],
                     "n_forty": controlled["n"], "rho_forty": controlled["partial_rho"], "p_forty": controlled["p"],
                     "R2_forty": controlled["partial_rho"] ** 2})
    tests = pd.DataFrame(rows)
    tests["q_plain"] = benjamini_hochberg(tests["p"])  # across the 8 plain tests
    both = benjamini_hochberg(pd.concat([tests["p"], tests["p_forty"]]))  # across all 16 tests (8 plain + 8 controlling for the forty)
    tests["q_all16"], tests["q_forty_all16"] = both[:len(tests)], both[len(tests):]
    return tests


def run_models(players, tests):
    """WHAT: for the 2 strongest drill-to-game pairs, compare draft-only with draft + drill feature (weighted, leave-one-out, drop-one). WHY: does the drill add beyond draft position?"""
    drill_pairs = tests.iloc[:5]
    top = drill_pairs.loc[drill_pairs["rho"].abs().sort_values(ascending=False).index].head(2)
    models, added = [], []
    for _, t in top.iterrows():
        d = players.dropna(subset=[t["x"], t["y"], "log_pick"]).copy()
        d["rush_weight"] = d["n_qual_pressures"] if "pressures" in t["y"] else d["n_qualifying"]  # weight = qualifying rushes behind each median
        res, add, coefs = rc.step3_models(d, t["y"], t["x"], "drill", ALL_CLASSES)
        drops = rc.drop_one_fits(d, t["y"], t["x"], "drill", ALL_CLASSES)
        c = coefs[ALL_CLASSES[0][0]]
        models.append(res.assign(test=t["test"]))
        added.append({"test": t["test"], **add.iloc[0].drop("dataset").to_dict(), "coef": c["coef"], "se": c["se"], "p": c["p"],
                      "ci_low": c["ci_low"], "ci_high": c["ci_high"], "drop_min": drops["main_added_loo"].min(),
                      "drop_max": drops["main_added_loo"].max(), "drop_share_positive": (drops["main_added_loo"] > 0).mean(),
                      "lowest_when_dropped": drops.iloc[0]["dropped"]})
    return pd.concat(models), pd.DataFrame(added)


def main():
    players = build_players()
    players.to_csv("data_out/translation_players.csv", index=False)
    print(f"pressure players: {len(players)}; qualifying rushes per player: median {players['n_qualifying'].median():.0f}, min {players['n_qualifying'].min():.0f}")
    print(f"qualifying blocked pressures per player: median {players['n_qual_pressures'].median():.1f}, min {players['n_qual_pressures'].min():.0f}; "
          f"players under {MIN_PRESSURES} (left out of pressure-only tests): {int((players['n_qual_pressures'] < MIN_PRESSURES).sum())}")
    tests = run_tests(players)
    tests.to_csv("data_out/translation_tests.csv", index=False)
    print(tests.round(3).to_string(index=False))
    models, added = run_models(players, tests)
    models.to_csv("data_out/translation_models.csv", index=False)
    added.to_csv("data_out/translation_added.csv", index=False)
    print(models.round(3).to_string(index=False))
    print(added.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
