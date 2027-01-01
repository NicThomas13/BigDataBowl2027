# Big Data Bowl 2027 – Edge Rusher Combine Profiles
Do combine movement traits predict NFL pass-rush success for edge rushers?

## Structure
- `src/population_audit.py`  decides who is in the study (the 60 role players and the 42 pressure players)
- `src/models/`  outcome and feature builders (`build_outcomes.py`, `build_features.py`)
- `src/run_and_club/`  the run-and-club drill analysis (`analysis.py`)
- `src/hoop/`  run-the-hoop drill features (`hoop_features.py`)
- `src/game_moves/`  how each rusher got his NFL pressures, from game tracking (three scripts, see `notes/code_map.md`)
- `src/translation/`  do Combine drill movements show up in NFL pass rushes? (two scripts)
- `archive/`  exploratory studies 1-3 and old setup tools (each folder has its own README)
- `notes/`  population definition, methods, results write-ups, and `code_map.md` (what each script does)
- `figs/`  visuals (`figs/drills/`, population map, `figs/run_and_club/`, `figs/hoop/`)

Data: download from the NFL Big Data Bowl 2027 Kaggle page into data.

## Modeling pipeline

Run these commands **from the project root**, in order, with Python and the
packages pandas and numpy installed:

```powershell
python src\models\build_outcomes.py
python src\models\build_features.py
```

The builders write player-level tables to `data_out` (outcomes and features) and
feature coverage to `notes/results/feature_coverage.csv`. The exploratory studies
that used these tables (Studies 1-3) are archived in `archive/exploratory_studies/`;
their scripts need path edits and scikit-learn/scipy/matplotlib to rerun. Thresholds
are constants at the top of the builder scripts.

### Interpretation and assumptions (builders and archived studies)

- The audited inclusion flags are authoritative; career snaps are required, not
  silently replaced with zero. Seasons available are fixed at 3, 2 and 1 for
  the 2023, 2024 and 2025 classes respectively. Undrafted pick is coded 260.
- Plays use the population audit's regular-season, non-nullified rules. Rush
  weights are pass-play rush counts; sacks and get-off are from those same rushes.
- Rep time starts two frames before speed first exceeds 1 yd/s, if available.
  The 2-yard anchor uses displacement from the start; path times use cumulative
  position distance. Turn headings are evaluated from the anchor onward to avoid
  noisy early directions; turn landmarks use the first qualifying 10 Hz frame.
  Reps too short for a landmark have a missing measurement. Features average
  available reps; attempt counts include all recorded reps for the drill.
- The exported descriptive z-scores use all role players within draft year and
  drill group, with sample standard deviations. A singleton or constant group
  has no defined z-score. For predictive CV these scores are **recomputed from
  the training fold**, including within the inner Ridge CV; missing values are
  median-imputed within each fold. A test group absent or too small in training
  is therefore imputed. Descriptive tests use the exported cohort z-scores.
- Group comparisons correct all draft and role tests together. Study 2 corrects
  raw and draft-adjusted correlations across both outcomes together. Partial
  Spearman uses rank residuals and a t approximation. These tests are exploratory,
  unweighted, and do not establish causality.
- Predictive scores use pooled held-out predictions per repeat; reported percentile
  ranges describe variation across resplits, **not confidence intervals**. Study 3
  uses rush weights for fitting, Ridge selection, R² and MAE; Spearman is unweighted.
  Its best-tracking-model selection and held-out permutation importance are
  exploratory and evaluated on the same resampling used for selection.
- Role and pressure samples are small, some drill measurements are missing, and
  the LB subgroup is especially small. Results may not generalize to other
  prospects or draft classes, and should not be read as causal effects.
