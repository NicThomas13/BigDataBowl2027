# Population Definition

Generated and checked by `src/population_audit.py`. Full per-player table: `notes/population_audit.csv`. Summary tables: `notes/population_summary.md`. Plot: `figs/population_map.png`.

## Starting point
All players listed as **DE or OLB** in `players.csv`: **66 players** (2023: 26, 2024: 19, 2025: 21).

Position labels alone do not define an edge rusher. Some "DEs" rush almost entirely from the interior, and some players never played a regular-season snap. Each player is therefore classified by **what he was asked to do on the field**, using the rules below.

## Data rules (apply to every player)
1. **Regular season only.** Preseason and postseason games are removed, since rotations, resting starters and opponents differ.
2. **Penalty-nullified plays are removed.** A play wiped out by a penalty did not officially happen.
3. **Pass rush only.** A rush is a snap where `blitzing == True`, and a coverage drop is `blitzing == False`. Snaps with `blitzing` missing are almost all run plays (98.5% have no pass result). They are excluded from all rates. **This study does not measure run defense.**
4. **Pressure stats use real pass plays only.** 103 rushes on plays with no pass attempt count toward usage, but not toward pressure rate.

## Classification rules
Each player gets exactly one category, checked in this order:

| Order | Category | Rule | Why |
|---|---|---|---|
| 1 | NO_COMBINE_TRACKING | No pass-rush drill in Combine tracking | The project needs Combine movement data (nobody excluded: all players have it) |
| 2 | NO_NFL_PASS_RUSH | 0 regular-season pass rushes | No NFL rush data to evaluate |
| 3 | INTERIOR_RUSHER | < 50% of rushes from the EDGE alignment, and interior line is his most common alignment | He plays inside, a different job from edge rushing |
| 4 | OFF_BALL_HYBRID | Drops into coverage on > 30% of snaps, or OLB/MLB is his most common alignment | He is an off-ball linebacker (nobody excluded: the highest drop rate is 26%) |
| 5 | LIMITED_SAMPLE | Edge role but < 30 pass rushes | Too few rushes to measure (30 rushes is about two games) |
| 6 | CORE_EDGE | Everyone remaining | True edge rushers with enough sample |

**Hybrid flag (not a category):** players with 50–65% of rushes from the EDGE alignment are flagged `hybrid_edge` and kept, so results can be checked with and without them. Hybrids are **Keion White** (56% EDGE) and **Tyrion Ingram-Dawkins** (62% EDGE).

**Players outside DE/OLB:** any player with 25+ regular-season rushes from the EDGE alignment was also checked. Five DTs qualified, and all five rush mostly from the interior (INTERIOR_RUSHER). No player outside DE/OLB plays a true edge role. Safeties who blitz off the edge have at most 23 regular-season edge rushes.

## Results

| Category | 2023 | 2024 | 2025 | Total |
|---|---|---|---|---|
| CORE_EDGE | 19 | 12 | 11 | **42** |
| LIMITED_SAMPLE | 1 | 2 | 5 | 8 |
| INTERIOR_RUSHER (6 DE + 5 DT) | 5 | 5 | 1 | 11 |
| NO_NFL_PASS_RUSH | 3 | 3 | 4 | 10 |
| **Total checked** | 28 | 22 | 21 | 71 |

## Two analysis populations
The project asks two questions, so it uses two populations:

| Population | Size | 2023 / 2024 / 2025 | Question | Definition |
|---|---|---|---|---|
| **Role population** | **60** | 23 / 17 / 20 | Did the edge prospect earn an NFL role? | All DE/OLB except interior rushers. Players with 0 or few rushes **stay in** as the prospects who did not earn a role. |
| **Pressure population** | **42** | 19 / 12 / 11 | Once he played, how well did he rush the passer? | CORE_EDGE players (30+ rushes). Players are weighted by number of rushes, so small samples count less. |

Why keep non-players in the role population: dropping prospects who never earned snaps would remove the misses and bias the results toward players who already succeeded.

Interior rushers are excluded from the role population (`INCLUDE_INTERIOR_IN_ROLE = False`) because they play a different position than the one this project studies.

## Excluded players (with reason)

**INTERIOR_RUSHER, labeled DE:** Dante Stills, Jalen Redmond, Tyler Lacy (2023); Braden Fiske, Justin Eboigbe (2024); Elijah Roberts (2025)

**INTERIOR_RUSHER, labeled DT (outside the label):** Adetomiwa Adebawore, Gervon Dexter (2023); Darius Robinson, Brandon Dorlus, Ruke Orhorhoro (2024)

**NO_NFL_PASS_RUSH (in the role population as misses, not in the pressure population):** Habakkuk Baldonado, Ikenna Enechukwu, Lonnie Phelps (2023); Bralen Trice, Nelson Ceaser, Trajan Jeffcoat (2024); Ahmed Hassanein, Antwaun Powell-Ryland, David Walker, Jah Joyner (2025). All 10 also have 0 career defensive snaps in `player_career_successes.csv`.

**LIMITED_SAMPLE, under 30 rushes (in the role population, not in the pressure population):** Jose Ramirez (2023); Mohamed Kamara, Solomon Byrd (2024); Bradyn Swinson, Ethan Downs, Fadil Diggs, Landon Jackson, Tyler Batty (2025)

## Known limitations
- **2025 class:** one season of data only, so these players have smaller samples.
- **Missing first-round edges:** several notable edge rushers are not in the dataset (e.g., Abdul Carter, Dallas Turner, Tyree Wilson). Results describe the players provided.
- **Run defense** is not measured.
- **Offensive line matchups** are not yet accounted for.

## Thresholds (all set at the top of `src/population_audit.py`)

| Constant | Value |
|---|---|
| MIN_RUSHES | 30 |
| MIN_EDGE_SHARE | 0.50 |
| HYBRID_EDGE_SHARE | 0.50–0.65 |
| MAX_DROP_RATE | 0.30 |
| OUTSIDE_LABEL_MIN_EDGE_RUSHES | 25 |
| INCLUDE_INTERIOR_IN_ROLE | False |



4 of 66 worked out with the LB group.