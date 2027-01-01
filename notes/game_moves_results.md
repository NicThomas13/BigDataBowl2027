# Game moves: how each edge rusher got his pressures

*Made by `src/game_moves/rush_moves.py`, `move_types.py` and `move_charts.py`. Description only: nothing here is related to Combine drills.*

## Who and what

- 42 pressure-population players; regular season; penalty-nullified plays removed; pass rush = `blitzing == True`: **15553 rushes** (54 on non-pass plays, kept).
- Pressure = `time_to_pressure` not missing: **1851 pressures**, of which **217 unblocked** (left out of the move types) and **602 quick**. Typed blocked pressures: **1634**.
- Window: ball snap to the pressure moment (snap + `time_to_pressure`); for non-pressures, snap to the first of pass_forward, qb_sack or 4.0 s. 5 rushes had no snap frame and were dropped. Paths are rotated so upfield is +y and the start is (0, 0).

## Step 0: conventions checked on the data

- **upfield:** play_direction=left: 99.4% of rushes move positive x in the first 2 s, so upfield is +x
- **upfield:** play_direction=right: 99.5% of rushes move negative x in the first 2 s, so upfield is -x
- **dir:** dir equals the movement heading (0 = +y, clockwise): median gap 0.7 deg, 100.0% within 20 deg (154284 fast frames)
- **o:** o is on the same compass scale (median o minus dir = +2.0 deg); it is body facing, within 45 deg of dir on 76% of fast frames
- **lined_up_position:** values {'EDGE': 14106, 'INTERIOR_LINE': 1356, 'SLOT_CB': 43, 'MLB': 41, 'OLB': 12}; none says left or right, and the tracking has no ball or blocker positions, so inside/outside is NOT used

## Move-type rules (applied in this order to blocked pressures)

1. spin: body facing (`o`) turns 270 degrees or more within 1.0 s while moving at 1.0 yd/s or more.
2. counter: sideways position swings 1.0 yd one way and then back 1.0 yd.
3. bend: total turn of 80 degrees or more and speed kept of 0.75 or more.
4. power: total turn of 40 degrees or less and lowest speed after 0.5 s of 1.5 yd/s or less.
5. other: everything else (also where a measure is missing).

| move_type | n | share | turn | kept | slow |
|---|---|---|---|---|---|
| spin | 6 | 0.00 | 67.80 | 0.67 | 1.75 |
| counter | 158 | 0.10 | 95.38 | 0.56 | 1.23 |
| bend | 113 | 0.07 | 96.24 | 0.89 | 1.99 |
| power | 99 | 0.06 | 29.07 | 0.68 | 0.89 |
| other | 1258 | 0.77 | 53.27 | 0.75 | 2.23 |

### Rule check (from `figs/game_moves/01_move_type_examples.png` and a spot check; read before using the types)

- **spin is not trustworthy.** Only 6 cases. In 5 of them `o` jumps 100-180 degrees in a single 0.1 s frame, which a body cannot do, so these look like orientation glitches. The example paths show no visible spin.
- **counter is generous.** At a 1.0 yd swing it labels about 9.7% of blocked pressures; a 1.5 yd swing gives about 5% and 2.0 yd about 4% (600-rush sample). Several examples are gentle S-curves, not a clear counter.
- **power may partly mean something else.** 29% of power cases have their lowest speed within 0.5-1.0 s (a slow start), and slowing at the end of the window can be the rusher arriving at the quarterback, not a blocker. Contact cannot be seen.
- **bend looks right:** curved paths that keep speed. **other (77%)** is a wide mix of ordinary rushes.

## Per-player summary (data_out/player_moves.csv)

Shares are of each player's blocked pressures. Medians are over all rushes (`_all`) or over all pressures (`_pressures`). Move-type shares for players with few blocked pressures are noisy.

| name | rushes | pressures | unblocked_pressures | blocked_pressures | share_spin | share_counter | share_bend | share_power | share_other | median_bend_speed_all | median_speed_kept_all | median_bend_speed_pressures | median_speed_kept_pressures | median_get_off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Will Anderson | 1151 | 209 | 15 | 194 | 0.01 | 0.06 | 0.06 | 0.04 | 0.84 | 3.22 | 0.78 | 3.69 | 0.79 | 0.75 |
| Lukas Van Ness | 549 | 57 | 6 | 51 | 0.00 | 0.08 | 0.08 | 0.04 | 0.80 | 2.91 | 0.75 | 3.50 | 0.83 | 0.85 |
| Will McDonald | 872 | 117 | 15 | 102 | 0.00 | 0.08 | 0.12 | 0.04 | 0.76 | 3.12 | 0.74 | 3.52 | 0.78 | 0.82 |
| Isaiah Foskey | 101 | 7 | 1 | 6 | 0.00 | 0.00 | 0.17 | 0.00 | 0.83 | 2.74 | 0.74 | 3.25 | 0.92 | 0.77 |
| Keion White | 984 | 91 | 6 | 85 | 0.00 | 0.07 | 0.09 | 0.05 | 0.79 | 2.77 | 0.79 | 3.57 | 0.86 | 0.92 |
| Tuli Tuipulotu | 1194 | 146 | 18 | 128 | 0.00 | 0.16 | 0.07 | 0.06 | 0.71 | 3.09 | 0.78 | 3.59 | 0.78 | 0.85 |
| Byron Young | 1206 | 170 | 24 | 146 | 0.00 | 0.09 | 0.08 | 0.10 | 0.73 | 3.24 | 0.73 | 3.59 | 0.68 | 0.88 |
| YaYa Diaby | 1144 | 149 | 19 | 130 | 0.00 | 0.04 | 0.06 | 0.04 | 0.86 | 2.98 | 0.72 | 3.72 | 0.78 | 0.83 |
| Dylan Horton | 321 | 27 | 5 | 22 | 0.00 | 0.14 | 0.05 | 0.09 | 0.73 | 2.83 | 0.77 | 2.84 | 0.58 | 0.82 |
| Tavius Robinson | 639 | 41 | 10 | 31 | 0.00 | 0.26 | 0.10 | 0.06 | 0.58 | 2.79 | 0.73 | 2.95 | 0.65 | 0.95 |
| Isaiah McGuire | 495 | 59 | 11 | 48 | 0.04 | 0.04 | 0.06 | 0.08 | 0.77 | 2.92 | 0.76 | 3.25 | 0.73 | 0.80 |
| Yasir Abdullah | 110 | 9 | 0 | 9 | 0.00 | 0.00 | 0.11 | 0.11 | 0.78 | 2.84 | 0.77 | 2.65 | 0.77 | 0.80 |
| Nick Hampton | 81 | 8 | 2 | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 2.99 | 0.72 | 3.41 | 0.63 | 0.88 |
| Robert Beal | 126 | 12 | 1 | 11 | 0.00 | 0.18 | 0.09 | 0.18 | 0.55 | 2.86 | 0.74 | 2.78 | 0.60 | 0.86 |
| Brenton Cox | 138 | 19 | 2 | 17 | 0.00 | 0.06 | 0.12 | 0.12 | 0.71 | 3.10 | 0.83 | 3.52 | 0.75 | 0.85 |
| Isaiah Land | 68 | 7 | 0 | 7 | 0.00 | 0.14 | 0.00 | 0.00 | 0.86 | 3.17 | 0.77 | 3.41 | 0.83 | 0.74 |
| Tyrus Wheat | 124 | 10 | 1 | 9 | 0.00 | 0.22 | 0.00 | 0.22 | 0.56 | 2.91 | 0.76 | 3.74 | 0.89 | 0.97 |
| Thomas Incoom | 38 | 3 | 0 | 3 | 0.00 | 0.33 | 0.00 | 0.00 | 0.67 | 2.90 | 0.69 | 2.99 | 0.53 | 0.83 |
| Caleb Murphy | 105 | 7 | 0 | 7 | 0.00 | 0.14 | 0.00 | 0.00 | 0.86 | 3.01 | 0.77 | 3.02 | 0.78 | 0.89 |
| Laiatu Latu | 781 | 104 | 10 | 94 | 0.00 | 0.13 | 0.06 | 0.03 | 0.78 | 3.09 | 0.77 | 3.79 | 0.76 | 0.82 |
| Jared Verse | 937 | 144 | 7 | 137 | 0.01 | 0.05 | 0.04 | 0.05 | 0.85 | 3.03 | 0.75 | 3.33 | 0.71 | 0.82 |
| Chop Robinson | 551 | 86 | 12 | 74 | 0.00 | 0.04 | 0.05 | 0.08 | 0.82 | 3.08 | 0.73 | 3.54 | 0.71 | 0.73 |
| Marshawn Kneeland | 201 | 16 | 2 | 14 | 0.00 | 0.07 | 0.00 | 0.00 | 0.93 | 2.80 | 0.78 | 2.79 | 0.71 | 0.90 |
| Jalyx Hunt | 449 | 63 | 9 | 54 | 0.00 | 0.13 | 0.07 | 0.09 | 0.70 | 3.08 | 0.74 | 3.46 | 0.72 | 0.86 |
| Austin Booker | 451 | 43 | 4 | 39 | 0.00 | 0.28 | 0.05 | 0.10 | 0.56 | 2.94 | 0.75 | 3.40 | 0.77 | 0.94 |
| Javon Solomon | 195 | 26 | 3 | 23 | 0.00 | 0.13 | 0.00 | 0.04 | 0.83 | 2.84 | 0.73 | 3.27 | 0.71 | 0.90 |
| Cedric Johnson | 187 | 28 | 2 | 26 | 0.04 | 0.19 | 0.08 | 0.04 | 0.65 | 2.97 | 0.75 | 3.57 | 0.75 | 0.87 |
| Javontae Jean-Baptiste | 123 | 9 | 0 | 9 | 0.00 | 0.00 | 0.00 | 0.11 | 0.89 | 2.96 | 0.77 | 3.60 | 0.69 | 0.89 |
| Myles Cole | 57 | 0 | 0 | 0 | nan | nan | nan | nan | nan | 2.78 | 0.73 | nan | nan | 1.02 |
| Jaylen Harrell | 299 | 21 | 6 | 15 | 0.00 | 0.13 | 0.00 | 0.20 | 0.67 | 2.95 | 0.71 | 3.32 | 0.65 | 0.85 |
| Eric Watts | 145 | 8 | 1 | 7 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 2.62 | 0.76 | 2.57 | 0.63 | 1.00 |
| Donovan Ezeiruaku | 319 | 31 | 8 | 23 | 0.00 | 0.26 | 0.09 | 0.04 | 0.61 | 2.99 | 0.76 | 3.22 | 0.69 | 0.89 |
| Nic Scourton | 337 | 32 | 2 | 30 | 0.00 | 0.07 | 0.13 | 0.03 | 0.77 | 3.13 | 0.75 | 3.53 | 0.71 | 0.88 |
| Oluwafemi Oladejo | 86 | 6 | 1 | 5 | 0.00 | 0.00 | 0.20 | 0.40 | 0.40 | 3.42 | 0.76 | 3.85 | 0.75 | 0.77 |
| Ashton Gillotte | 254 | 22 | 5 | 17 | 0.00 | 0.41 | 0.00 | 0.12 | 0.47 | 2.90 | 0.78 | 3.00 | 0.64 | 0.91 |
| Princely Umanmielen | 131 | 8 | 1 | 7 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 2.87 | 0.71 | 3.25 | 0.65 | 0.85 |
| Jordan Burch | 214 | 20 | 2 | 18 | 0.06 | 0.00 | 0.06 | 0.11 | 0.78 | 3.25 | 0.75 | 3.88 | 0.74 | 0.97 |
| Jack Sawyer | 146 | 17 | 4 | 13 | 0.00 | 0.08 | 0.15 | 0.00 | 0.77 | 3.32 | 0.79 | 4.57 | 0.85 | 0.85 |
| Barryn Sorrell | 95 | 9 | 1 | 8 | 0.00 | 0.12 | 0.38 | 0.00 | 0.50 | 2.71 | 0.79 | 2.93 | 0.78 | 0.87 |
| Kyle Kennard | 38 | 1 | 0 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 2.89 | 0.68 | 2.35 | 0.46 | 0.80 |
| Tyrion Ingram-Dawkins | 68 | 6 | 1 | 5 | 0.00 | 0.40 | 0.00 | 0.00 | 0.60 | 2.48 | 0.76 | 2.58 | 0.60 | 1.03 |
| Tyler Baron | 43 | 3 | 0 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 2.86 | 0.78 | 3.16 | 0.65 | 0.94 |

## Step 4: context (description only)

Formations with 100+ rushes are shown; the rest are grouped as 'other'. Pressure rate = pressures / rushes. **Formation is a confounder that is described here, not controlled for.**

| formation | rushes | pressures | pressure_rate | blocked_pressures | spin_share | counter_share | bend_share | power_share | other_share |
|---|---|---|---|---|---|---|---|---|---|
| SHOTGUN | 10886 | 1330 | 0.122 | 1219 | 0.002 | 0.080 | 0.060 | 0.062 | 0.795 |
| SINGLEBACK | 2005 | 212 | 0.106 | 153 | 0.007 | 0.222 | 0.124 | 0.059 | 0.588 |
| EMPTY | 1662 | 217 | 0.131 | 200 | 0.010 | 0.105 | 0.080 | 0.060 | 0.745 |
| PISTOL | 580 | 43 | 0.074 | 32 | 0.000 | 0.062 | 0.031 | 0.031 | 0.875 |
| I_FORM | 364 | 40 | 0.110 | 25 | 0.000 | 0.080 | 0.120 | 0.040 | 0.760 |
| other | 56 | 9 | 0.161 | 5 | 0.000 | 0.200 | 0.200 | 0.000 | 0.600 |

Move mix by time to pressure (blocked pressures):

| time_to_pressure | blocked_pressures | spin_share | counter_share | bend_share | power_share | other_share |
|---|---|---|---|---|---|---|
| 2.5 s and over | 1131 | 0.004 | 0.137 | 0.098 | 0.078 | 0.683 |
| under 2.5 s | 503 | 0.002 | 0.006 | 0.004 | 0.022 | 0.966 |

## Figures

- `figs/game_moves/01_move_type_examples.png`: 5 random pressures of each type.
- `figs/game_moves/02_league_move_mix.png`: share of blocked pressures by move type.
- `figs/game_moves/03_player_pressure_paths.png`: pressure paths of McGuire, Cox, Young and Booker.

## Limits

- There are no blocker or quarterback positions in the data, so we do not know who blocked a rusher, where the quarterback was, or whether a path was forced by the pocket.
- Tracking sees movement, not hands: a rusher's hand work, a push or a club is invisible, so 'power' is only an inference from slowing down.
- Move types are simple rules, not film labels. They have not been compared with film, and the thresholds are judgment calls.
- Inside/outside is not used because `lined_up_position` has no left/right and there is no formation reference.
- Move types need time to show: pressures under 2.5 s are 97% 'other' because a short window cannot show a reversal or a bend, so the time split reflects window length, not only how the rusher won.
- The `unblocked_pressure` flag is the league's; windows differ in length by design; `o` has glitches; 54 rushes are on non-pass plays; formation and score situation are not controlled for.
