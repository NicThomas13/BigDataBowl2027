# Game translation: do Combine drill movements show up in NFL pass rushes?

*Made by `src/translation/drill_to_game.py` and `translation_charts.py`. Only continuous measures from `data_out/rush_moves.csv`; no move-type labels.*

## Setup

- Game windows of 2.0 s or more only (a shorter rush has no time to turn); unblocked pressures left out. Per player this leaves a median of 166 rushes (minimum 32).
- Pressure-only measures use qualifying blocked pressures: median 16.5 per player, minimum 0. Players with fewer than 5 are left out of those tests (6 players; my choice, because a median of 1-4 paths is noise).
- Game measures are per-player medians. get_off is the median over all of his rushes, as before. Combine measures are within-class z-scores (forty is raw). Positive rho for a z-score means a slower drill goes with a higher game number.
- **16 tests in total**: 8 planned pairs, each plain and controlling for the forty (rank-residual method). q-values are Benjamini-Hochberg across the 8 plain tests (`q_plain`) and across all 16 (`q_all16`). Pressure players: 42; with run-and-club 39, hoop 38, forty 32.

## Step 1: the planned pairs

| test | n | rho | p | R2 | n_forty | rho_forty | p_forty | R2_forty | q_plain | q_all16 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 club phase vs NFL speed_kept | 39 | -0.142 | 0.387 | 0.043 | 29 | -0.140 | 0.479 | 0.019 | 0.558 | 0.670 |
| 2 club phase vs NFL total_turn on pressures | 33 | 0.403 | 0.020 | 0.123 | 23 | 0.234 | 0.294 | 0.055 | 0.072 | 0.143 |
| 3 run to the turn vs NFL get_off | 39 | 0.354 | 0.027 | 0.163 | 29 | 0.330 | 0.086 | 0.109 | 0.072 | 0.143 |
| 4 hoop speed_kept vs NFL speed_kept | 38 | -0.058 | 0.731 | 0.001 | 28 | 0.053 | 0.795 | 0.003 | 0.835 | 0.866 |
| 5 hoop turn_radius vs NFL total_turn on pressures | 32 | 0.037 | 0.841 | 0.008 | 22 | -0.140 | 0.544 | 0.020 | 0.841 | 0.866 |
| 6a NFL speed_kept vs pressure_rate | 42 | 0.137 | 0.387 | 0.058 | 32 | 0.297 | 0.105 | 0.088 | 0.558 | 0.670 |
| 6b NFL total_turn vs pressure_rate | 42 | 0.128 | 0.419 | 0.011 | 32 | 0.032 | 0.866 | 0.001 | 0.558 | 0.670 |
| 6c NFL get_off vs pressure_rate | 42 | -0.367 | 0.017 | 0.191 | 32 | -0.324 | 0.075 | 0.105 | 0.072 | 0.143 |

## Step 2: do the two strongest drill-to-game pairs add beyond draft position?

A = log pick + undrafted + class dummies; B = A + drill feature; C = drill feature only. Weighted by the qualifying rushes (or pressures) behind each median. Leave-one-out R2 below the mean-only row is worse than guessing the average.

| dataset | model | n | predictors | in_sample_r2 | adj_r2 | loo_r2 | test |
|---|---|---|---|---|---|---|---|
| All classes 2023-2025 | A: draft only | 33 | 4 | 0.021 | -0.118 | -0.479 | 2 club phase vs NFL total_turn on pressures |
| All classes 2023-2025 | B: draft + drill | 33 | 5 | 0.163 | 0.008 | -0.256 | 2 club phase vs NFL total_turn on pressures |
| All classes 2023-2025 | C: drill only | 33 | 1 | 0.115 | 0.086 | 0.030 | 2 club phase vs NFL total_turn on pressures |
| All classes 2023-2025 | Reference: mean only | 33 | 0 | 0.000 | 0.000 | -0.056 | 2 club phase vs NFL total_turn on pressures |
| All classes 2023-2025 | A: draft only | 39 | 4 | 0.235 | 0.145 | -0.038 | 3 run to the turn vs NFL get_off |
| All classes 2023-2025 | B: draft + drill | 39 | 5 | 0.360 | 0.264 | 0.042 | 3 run to the turn vs NFL get_off |
| All classes 2023-2025 | C: drill only | 39 | 1 | 0.219 | 0.198 | 0.105 | 3 run to the turn vs NFL get_off |
| All classes 2023-2025 | Reference: mean only | 39 | 0 | 0.000 | 0.000 | -0.078 | 3 run to the turn vs NFL get_off |

| test | n | added_in_sample | added_adjusted | added_loo | coef | se | p | ci_low | ci_high | drop_min | drop_max | drop_share_positive | lowest_when_dropped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 club phase vs NFL total_turn on pressures | 33 | 0.142 | 0.126 | 0.223 | 2.644 | 1.238 | 0.042 | 0.105 | 5.184 | 0.046 | 0.318 | 1.000 | Jared Verse |
| 3 run to the turn vs NFL get_off | 39 | 0.126 | 0.119 | 0.080 | 0.021 | 0.008 | 0.016 | 0.004 | 0.037 | 0.015 | 0.153 | 1.000 | Isaiah McGuire |

`coef` and `se` are in the outcome's own units per 1 SD of the drill z-score: degrees of total turn for pair 2, seconds of get-off for pair 3.

- 2 club phase vs NFL total_turn on pressures: added leave-one-out R2 +0.223, but the draft + drill model's own leave-one-out R2 (-0.256) is still WORSE than predicting the average (-0.056). Dropping one player: gain +0.046 to +0.318.
- 3 run to the turn vs NFL get_off: added leave-one-out R2 +0.080, but the draft + drill model's own leave-one-out R2 (+0.042) beats predicting the average (-0.078). Dropping one player: gain +0.015 to +0.153.

## What holds up and what does not

**Holds up (q < 0.10 across all 16 tests):** nothing.

**Suggestive only (q < 0.10 across the 8 plain tests, not across all 16):**
- 2 club phase vs NFL total_turn on pressures: rho +0.40 (p 0.020, n 33); controlling for the forty rho +0.23 (p 0.29, n 23).
- 3 run to the turn vs NFL get_off: rho +0.35 (p 0.027, n 39); controlling for the forty rho +0.33 (p 0.09, n 29).
- 6c NFL get_off vs pressure_rate: rho -0.37 (p 0.017, n 42); controlling for the forty rho -0.32 (p 0.08, n 32).

**Does not hold up (q >= 0.10 even across the 8 plain tests):** 1 club phase vs NFL speed_kept; 4 hoop speed_kept vs NFL speed_kept; 5 hoop turn_radius vs NFL total_turn on pressures; 6a NFL speed_kept vs pressure_rate; 6b NFL total_turn vs pressure_rate.

In plain words: no hoop measure relates to any game measure; the club phase does not relate to how much speed a rusher keeps; a slower club phase goes with MORE total turning on pressures (not less), and that weakens once the forty is controlled; the run to the turn and get-off link repeats the earlier finding; and quicker get-off goes with more pressure while speed kept and turning do not.

## Figures

- `figs/translation/00_rush_shape_map.png`: every qualifying blocked pressure; McGuire and Cox in color.
- `figs/translation/01_drill_vs_game.png`: the strongest drill-to-game pair, mid-round and undrafted labeled.
- `figs/translation/02_drill_and_game_paths.png`: McGuire and Will McDonald (the slowest club phase among players with 10+ qualifying pressures): drill path next to NFL pressure paths.

## Limits

- No blocker or quarterback positions: we do not know who blocked a rusher or what the pocket forced.
- Tracking sees movement, not hands: a push, club or swipe is invisible.
- Only rushes lasting 2.0 s or more are used, so quick pressures are left out of the pressure-only measures.
- Small samples (23-39 players per test); medians from few pressures are noisy; p-values are not confirmatory, and only 8 pairs were planned.
- Draft position, formation and class are not all controlled; this is correlation, not cause. The hoop and run-and-club drills are single reps for most players.

## Added test: contact_kept (added after the first results)

**This test was added after the first translation results were seen, so it is exploratory and not part of the planned pairs.** Its p-values are not part of the earlier Benjamini-Hochberg q-values and are uncorrected; counting it, 20 tests have now been run (16 planned + 4 here).

contact_kept = lowest speed after 0.5 s divided by top speed in the window, taken per rush on windows of 2.0 s or more (unblocked pressures out), then the median per player. A low value means he slowed a lot, which can be a blocker (or just arriving at the quarterback). It cannot see hands or blockers.

| test | n | rho | p | R2 | n_forty | rho_forty | p_forty | R2_forty |
|---|---|---|---|---|---|---|---|---|
| 1 club phase vs contact_kept | 39 | -0.425 | 0.007 | 0.225 | 29 | -0.520 | 0.005 | 0.271 |
| 2 contact_kept vs pressure_rate | 42 | 0.325 | 0.036 | 0.131 | 32 | 0.380 | 0.035 | 0.144 |

- 1 club phase vs contact_kept: rho -0.42 (p 0.007, n 39, R2 0.225) is a suggestive link (p < 0.05, uncorrected); controlling for the forty rho -0.52 (p 0.005, n 29).
- 2 contact_kept vs pressure_rate: rho +0.32 (p 0.036, n 42, R2 0.131) is a suggestive link (p < 0.05, uncorrected); controlling for the forty rho +0.38 (p 0.035, n 32).

### Robustness (also run after the first results)

Weighted by qualifying rushes. A = log pick + undrafted flag + class dummies; B = A + the feature. Leave-one-out R2 below the mean-only row is worse than guessing the average. The 2025-only fits have no undrafted player (that flag is left out) and only about 11 players: a check, not a result.

| link | dataset | model | n | predictors | in_sample_r2 | adj_r2 | loo_r2 | note |
|---|---|---|---|---|---|---|---|---|
| 1 club phase vs contact_kept | All classes 2023-2025 (main) | A: draft only | 39 | 4 | 0.146 | 0.045 | -0.150 |  |
| 1 club phase vs contact_kept | All classes 2023-2025 (main) | B: draft + feature | 39 | 5 | 0.311 | 0.206 | -0.079 |  |
| 1 club phase vs contact_kept | All classes 2023-2025 (main) | C: feature only | 39 | 1 | 0.142 | 0.119 | -0.070 |  |
| 1 club phase vs contact_kept | All classes 2023-2025 (main) | Reference: mean only | 39 | 0 | 0.000 | 0.000 | -0.094 |  |
| 1 club phase vs contact_kept | 2023-2024 (check) | A: draft only | 28 | 3 | 0.130 | 0.021 | -0.188 |  |
| 1 club phase vs contact_kept | 2023-2024 (check) | B: draft + feature | 28 | 4 | 0.313 | 0.193 | -0.136 |  |
| 1 club phase vs contact_kept | 2023-2024 (check) | C: feature only | 28 | 1 | 0.136 | 0.103 | -0.146 |  |
| 1 club phase vs contact_kept | 2023-2024 (check) | Reference: mean only | 28 | 0 | 0.000 | 0.000 | -0.123 |  |
| 1 club phase vs contact_kept | 2025 only (small sample) | A: draft only | 11 | 1 | 0.031 | -0.077 | -0.323 | left out (constant here): undrafted |
| 1 club phase vs contact_kept | 2025 only (small sample) | B: draft + feature | 11 | 2 | 0.232 | 0.040 | -1.133 | left out (constant here): undrafted |
| 1 club phase vs contact_kept | 2025 only (small sample) | C: feature only | 11 | 1 | 0.160 | 0.067 | -0.408 |  |
| 1 club phase vs contact_kept | 2025 only (small sample) | Reference: mean only | 11 | 0 | 0.000 | 0.000 | -0.211 |  |
| 2 contact_kept vs pressure_rate | All classes 2023-2025 (main) | A: draft only | 42 | 4 | 0.485 | 0.429 | 0.296 |  |
| 2 contact_kept vs pressure_rate | All classes 2023-2025 (main) | B: draft + feature | 42 | 5 | 0.487 | 0.415 | 0.239 |  |
| 2 contact_kept vs pressure_rate | All classes 2023-2025 (main) | C: feature only | 42 | 1 | 0.186 | 0.166 | -0.032 |  |
| 2 contact_kept vs pressure_rate | All classes 2023-2025 (main) | Reference: mean only | 42 | 0 | 0.000 | 0.000 | -0.092 |  |
| 2 contact_kept vs pressure_rate | 2023-2024 (check) | A: draft only | 31 | 3 | 0.444 | 0.382 | 0.234 |  |
| 2 contact_kept vs pressure_rate | 2023-2024 (check) | B: draft + feature | 31 | 4 | 0.445 | 0.359 | 0.153 |  |
| 2 contact_kept vs pressure_rate | 2023-2024 (check) | C: feature only | 31 | 1 | 0.163 | 0.135 | -0.104 |  |
| 2 contact_kept vs pressure_rate | 2023-2024 (check) | Reference: mean only | 31 | 0 | 0.000 | 0.000 | -0.107 |  |
| 2 contact_kept vs pressure_rate | 2025 only (small sample) | A: draft only | 11 | 1 | 0.010 | -0.100 | -0.412 | left out (constant here): undrafted |
| 2 contact_kept vs pressure_rate | 2025 only (small sample) | B: draft + feature | 11 | 2 | 0.054 | -0.182 | -0.978 | left out (constant here): undrafted |
| 2 contact_kept vs pressure_rate | 2025 only (small sample) | C: feature only | 11 | 1 | 0.036 | -0.071 | -0.537 |  |
| 2 contact_kept vs pressure_rate | 2025 only (small sample) | Reference: mean only | 11 | 0 | 0.000 | 0.000 | -0.149 |  |

Gain from adding the feature (B minus A), the Spearman link in each subset, and the drop-one-player range of the leave-one-out gain:

| link | dataset | n | rho | p | added_in_sample | added_adjusted | added_loo | drop_min | drop_max | three_lowest_when_dropped |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 club phase vs contact_kept | All classes 2023-2025 (main) | 39 | -0.425 | 0.007 | 0.165 | 0.161 | 0.071 | -0.084 | 0.453 | Isaiah McGuire (-0.084), Will McDonald (-0.012), Jared Verse (+0.014) |
| 1 club phase vs contact_kept | 2023-2024 (check) | 28 | -0.420 | 0.026 | 0.183 | 0.172 | 0.052 | -0.160 | 0.590 | Isaiah McGuire (-0.160), Will McDonald (-0.068), Jared Verse (-0.022) |
| 1 club phase vs contact_kept | 2025 only (small sample) | 11 | -0.382 | 0.247 | 0.201 | 0.117 | -0.809 | -2.155 | 0.502 | Ashton Gillotte (-2.155), Oluwafemi Oladejo (-1.263), Tyler Baron (-1.119) |
| 2 contact_kept vs pressure_rate | All classes 2023-2025 (main) | 42 | 0.325 | 0.036 | 0.002 | -0.014 | -0.057 | -0.093 | 0.022 | Tuli Tuipulotu (-0.093), Will Anderson (-0.092), YaYa Diaby (-0.077) |
| 2 contact_kept vs pressure_rate | 2023-2024 (check) | 31 | 0.311 | 0.088 | 0.001 | -0.023 | -0.080 | -0.133 | 0.013 | Tuli Tuipulotu (-0.133), Will Anderson (-0.124), YaYa Diaby (-0.114) |
| 2 contact_kept vs pressure_rate | 2025 only (small sample) | 11 | 0.364 | 0.272 | 0.044 | -0.082 | -0.566 | -1.000 | -0.125 | Ashton Gillotte (-1.000), Jordan Burch (-0.823), Kyle Kennard (-0.781) |

- 1 club phase vs contact_kept: All classes 2023-2025 (main) rho -0.42 (p 0.007, n 39); 2023-2024 (check) rho -0.42 (p 0.026, n 28); 2025 only (small sample) rho -0.38 (p 0.247, n 11). Same direction in every subset. All classes, out of sample: mean only -0.094, draft only -0.150, draft + feature -0.079, so adding the feature helps (+0.071). Drop-one range of that gain -0.084 to +0.453: it turns negative when one player is removed (lowest: Isaiah McGuire (-0.084), Will McDonald (-0.012), Jared Verse (+0.014)).
- 2 contact_kept vs pressure_rate: All classes 2023-2025 (main) rho +0.32 (p 0.036, n 42); 2023-2024 (check) rho +0.31 (p 0.088, n 31); 2025 only (small sample) rho +0.36 (p 0.272, n 11). Same direction in every subset. All classes, out of sample: mean only -0.092, draft only +0.296, draft + feature +0.239, so adding the feature does NOT help (-0.057). Drop-one range of that gain -0.093 to +0.022: it turns negative when one player is removed (lowest: Tuli Tuipulotu (-0.093), Will Anderson (-0.092), YaYa Diaby (-0.077)).

### q-values across all 20 tests

Benjamini-Hochberg across the 16 planned tests (8 plain, 8 controlling for the forty) and the 4 here: **2 of 20 tests have q < 0.10**: added: 1 club phase vs contact_kept (plain); added: 1 club phase vs contact_kept (controlling for forty). q for the 4 added tests:

| test | kind | p | q |
|---|---|---|---|
| added: 1 club phase vs contact_kept | plain | 0.007 | 0.070 |
| added: 1 club phase vs contact_kept | controlling for forty | 0.005 | 0.070 |
| added: 2 contact_kept vs pressure_rate | plain | 0.036 | 0.102 |
| added: 2 contact_kept vs pressure_rate | controlling for forty | 0.035 | 0.102 |

Figure: `figs/translation/03_club_vs_contact.png`.
