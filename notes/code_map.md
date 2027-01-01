# Code map

What each script does, in plain English. Run them in this order, from the project root. `data_out/` is rebuilt by the scripts and is not stored in git.

## 1. `src/population_audit.py`
- **In:** the raw files in `data/` (players, Combine results, career snaps, games, play-by-play player rows, Combine tracking).
- **Out:** `notes/population_audit.csv` (one row per candidate player with his category), `notes/population_summary.md`, `figs/population_map.png`.
- **What it does:** sorts every DE/OLB into one group (core edge, limited sample, interior, never rushed) using the thresholds at the top of the file, such as 30 pass rushes.
- **Paper numbers:** the size of each study group (60 role players, 42 pressure players), the exclusion lists, and each player's draft round and pass-rush count.

## 2. `src/models/build_outcomes.py`
- **In:** `notes/population_audit.csv`, plus `data/` players, career snaps, games and play-by-play rows.
- **Out:** `data_out/outcomes.csv`, one row per role player.
- **What it does:** counts each player's regular-season pass rushes, pressures and sacks, takes his median NFL get-off, and records draft pick and career snaps.
- **Paper numbers:** pressure rate, the average pressure rate used as the success line, pass-rush counts used as weights, NFL get-off, and the draft pick.

## 3. `src/models/build_features.py`
- **In:** `notes/population_audit.csv`, `data/combine_tracking.csv`, `data/combine_results.csv`.
- **Out:** `data_out/features.csv` and `notes/results/feature_coverage.csv`.
- **What it does:** attaches the traditional Combine numbers to each player and adds simple measures from several drills. Only the traditional numbers and the LB/DL drill-group tag are used by the later scripts.
- **Paper numbers:** the 40-yard dash, 10-yard split, three-cone and short shuttle values, and how many players have each (coverage).

## 4. `src/run_and_club/analysis.py`
- **In:** `data_out/outcomes.csv`, `data_out/features.csv`, `notes/population_audit.csv`, `data/players.csv`, `data/combine_tracking.csv`.
- **Out:** `data_out/run_and_club_features.csv`, five charts in `figs/run_and_club/`, and `notes/run_and_club_results.md`.
- **What it does:** measures the burst, club move and run to the turn in each run-and-club rep, then tests them against the other drills, draft position, NFL pressure and NFL get-off.
- **Paper numbers:** every run-and-club number: the club-phase and turn times, the correlations, the pressure and get-off models, the robustness checks, and the mid-round tables.

## 5. `src/hoop/hoop_features.py`
- **In:** `data_out/outcomes.csv` (player list only), `data/combine_tracking.csv`, `data_out/features.csv`, `data_out/run_and_club_features.csv`.
- **Out:** `data_out/hoop_features.csv` (features only, no NFL outcomes) and `figs/hoop/00_example_paths.png`. The comparison table is printed on screen.
- **What it does:** measures how fast and how tightly each player runs the figure-eight hoop drill, drops reps whose path is broken, and compares the result with the other Combine measures.
- **Paper numbers:** the hoop features and how they relate to the 40, 10-yard split, short shuttle and the run-and-club phases. Nothing here touches NFL outcomes yet.

## 6. `src/game_moves/rush_moves.py`
- **In:** `data_out/outcomes.csv` (the 42 pressure players), `data/player_play.csv`, `data/games.csv`, and the three `data/game_tracking_*.csv` files.
- **Out:** `data_out/rush_moves.csv` (one row per pass rush), `data_out/rush_paths.csv` (each rush's path, rotated so upfield is +y), `data_out/game_moves_conventions.csv`.
- **What it does:** checks the direction conventions on the data, then measures get-off, bend speed, turning, sideways reversal, slowdown and spin for each rush.
- **Paper numbers:** the rush, pressure and unblocked-pressure counts and every game-movement measure.

## 7. `src/game_moves/move_types.py`
- **In:** `data_out/rush_moves.csv` and `data_out/rush_paths.csv`.
- **Out:** `data_out/pressure_move_types.csv`, `data_out/player_moves.csv`, `figs/game_moves/01_move_type_examples.png`.
- **What it does:** gives each blocked pressure one simple move type by plain rules, draws examples so the rules can be checked, and summarizes each player.
- **Paper numbers:** the move-type shares and each player's median bend speed, speed kept and get-off.

## 8. `src/game_moves/move_charts.py`
- **In:** the files written by the two scripts above.
- **Out:** `figs/game_moves/02_league_move_mix.png`, `03_player_pressure_paths.png` and `notes/game_moves_results.md`.
- **What it does:** describes the move mix by offense formation and by time to pressure, draws the charts, and writes the results file with its limits.
- **Paper numbers:** the formation and timing tables and the league-wide move mix. Nothing here uses Combine data yet.

## 9. `src/translation/drill_to_game.py`
- **In:** `data_out/rush_moves.csv`, `run_and_club_features.csv`, `hoop_features.csv`, `features.csv` and `outcomes.csv`.
- **Out:** `data_out/translation_players.csv`, `translation_tests.csv`, `translation_models.csv` and `translation_added.csv`.
- **What it does:** takes each pressure player's median game movement on fair rushes (2.0 s or more, no unblocked pressures) and tests eight planned pairs against his Combine drill measures, with and without the 40, then models the two strongest pairs.
- **Paper numbers:** every drill-to-game correlation, q-value and model result.

## 10. `src/translation/translation_charts.py`
- **In:** the files written by `drill_to_game.py`, plus `rush_moves.csv`, `rush_paths.csv` and the Combine tracking file.
- **Out:** three charts in `figs/translation/` and `notes/translation_results.md`.
- **What it does:** draws the rush-shape map, the strongest pair, and a drill-vs-game path comparison, and writes the results file with what holds up and what does not.
- **Paper numbers:** none new; it reports the numbers from `drill_to_game.py`.

## 11. `src/translation/contact_speed.py`
- **In:** `data_out/rush_moves.csv` and `data_out/translation_players.csv`.
- **Out:** `figs/translation/03_club_vs_contact.png` and an "Added test" section at the end of `notes/translation_results.md`. Run it after `translation_charts.py`, which rewrites that file.
- **What it does:** measures how much of his top speed each rusher keeps at his slowest point after 0.5 s, then tests it against the club phase and against pressure rate.
- **Paper numbers:** the two contact_kept correlations. This test was added after the first results, so it is exploratory.
