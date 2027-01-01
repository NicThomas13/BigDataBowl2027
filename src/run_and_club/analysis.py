"""
Run-and-club drill analysis (edge rushers, Combine tracking vs NFL pass-rush pressure).

Idea being tested: the club-move phase of the RUN_AND_CLUB_DRILL (5 to 10 yd along the drill) is not
just straight-line speed, was little valued in the draft, but is linked to NFL pass-rush success,
especially for mid-round picks.

Run from the project root:  python src/run_and_club/analysis.py
Writes: data_out/run_and_club_features.csv, figs/run_and_club/01..05 *.png, notes/run_and_club_results.md
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: we only write image files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# 0. CONSTANTS (every judgment call lives here so it can be changed and explained)
# ---------------------------------------------------------------------------
START_SPEED = 1.0          # yd/s; a rep starts at the first frame above this
BURST_END = 5.0            # yards along the drill direction
CLUB_END = 10.0            # club-move phase = BURST_END to CLUB_END
MIN_RUSHES = 30            # success requires at least this many regular-season pass rushes
MID_ROUNDS = (3, 4, 5)     # mid-round definition
ROUND_GROUPS = {"Early": (1, 2), "Mid": MID_ROUNDS, "Late": (6, 7)}  # no draft pick = "Undrafted"
GROUP_ORDER = ["Early", "Mid", "Late", "Undrafted"]
GROUP_COLORS = {"Early": "#1b6ca8", "Mid": "#d95f02", "Late": "#7a7a7a", "Undrafted": "#7b2cbf"}
ALL_YEARS = (2023, 2024, 2025)  # MAIN pressure result: all three classes
CHECK_YEARS = (2023, 2024)      # CHECK: the two older classes (2025 has only one NFL season)
MAIN_LABEL, CHECK_LABEL, SMALL_LABEL = "All classes 2023-2025 (main)", "2023-2024 (check)", "2025 only (small sample)"
DATASETS_MAIN_CHECK = [(MAIN_LABEL, ALL_YEARS), (CHECK_LABEL, CHECK_YEARS)]
DATASETS_PRESSURE = DATASETS_MAIN_CHECK + [(SMALL_LABEL, (2025,))]  # 2025 alone is reported, never used as the main result
SMALL_N = 15               # fewer players than this is flagged as a small sample
FRAME_SECONDS = 0.1        # tracking is 10 Hz
FRAME_TOLERANCE = 0.01     # allowed deviation (s) from 0.1 s between frames
COURSE_RANGE = (12.0, 20.0)  # sanity range (yd) for the along-drill distance to the apex
# A rep outside COURSE_RANGE is a bad rep (e.g. a 22 yd course with a 3.2 s club phase vs the typical 1.4 s).
# True = it is excluded from player averages (it is still printed and reported); False = keep it.
EXCLUDE_FAILED_REPS = True
PATH_YEAR = 2024           # class shown in the path chart (figure 1)
DRILL = "RUN_AND_CLUB_DRILL"
REP_FEATURES = ["t_burst", "t_club", "v_club_min", "t_to_turn", "v_turn", "course_to_apex", "return_leg"]
# NFL outcome columns that must never be model inputs (no leakage).
OUTCOME_COLUMNS = {"pressure_rate", "pressures", "rushes", "rush_weight", "success", "sacks",
                   "median_get_off", "snaps_per_season", "earned_role", "career_defensive_snaps"}

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)  # so every relative path below resolves, wherever Python was launched
FIG_DIR = Path("figs/run_and_club")
FEATURES_OUT = Path("data_out/run_and_club_features.csv")
RESULTS_MD = Path("notes/run_and_club_results.md")
for folder in (FIG_DIR, FEATURES_OUT.parent, RESULTS_MD.parent):
    folder.mkdir(parents=True, exist_ok=True)

PROBLEMS = []  # every failed sanity check is collected here, printed, and written to the results file


def check(condition, message):
    """WHAT: record a failed sanity check. WHY: the user wants failures listed, not a crash."""
    if not condition:
        PROBLEMS.append(message)
        print(f"  CHECK FAILED: {message}")
    return bool(condition)


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ---------------------------------------------------------------------------
# 1. LOAD POPULATION TABLES
# ---------------------------------------------------------------------------
def load_population():
    """WHAT: one row per role-population player with outcomes, draft info and traditional Combine times.
    WHY: outcomes.csv has no draft round (it lives in the audit), and forty / ten_yd_split live in
    features.csv; we merge them once so every later step uses the same table."""
    outcomes = pd.read_csv("data_out/outcomes.csv")
    audit = pd.read_csv("notes/population_audit.csv",
                        usecols=["nfl_id", "draft_round", "overall_pick", "pass_rushes"])
    old = pd.read_csv("data_out/features.csv", usecols=["nfl_id", "drill_group", "forty", "ten_yd_split", "three_cone", "short_shuttle"])
    base = (outcomes.merge(audit, on="nfl_id", validate="one_to_one")
            .merge(old, on="nfl_id", validate="one_to_one"))
    assert len(base) == len(outcomes) == 60 and base["nfl_id"].is_unique, "expected 60 unique role players"
    assert base["in_role_analysis"].all()
    # Cross-check the two sources of the same facts, so a stale file cannot slip through silently.
    assert np.allclose(base["draft_pick"].fillna(-1), base["overall_pick"].fillna(-1)), "draft pick mismatch"
    assert np.allclose(base["rushes"], base["pass_rushes"]), "rush count mismatch"
    assert (base["draft_round"].isna() == base["draft_pick"].isna()).all(), "round/pick missing mismatch"

    def round_group(r):
        if pd.isna(r):
            return "Undrafted"
        return next(g for g, rounds in ROUND_GROUPS.items() if r in rounds)

    base["round_group"] = base["draft_round"].map(round_group)
    # Draft position: log(pick) for drafted players. Undrafted players get log(last pick + 1) so the
    # separate `undrafted` flag carries the difference instead of an invented pick number.
    last_pick = float(pd.read_csv("data/players.csv", usecols=["draft_overall_pick"]).max().iloc[0])
    base["log_pick"] = np.log(base["draft_pick"].fillna(last_pick + 1))
    base["undrafted"] = base["draft_pick"].isna().astype(int)
    return base, last_pick


# ---------------------------------------------------------------------------
# 2. STEP 1: DRILL PHASES FROM THE RAW TRACKING
# ---------------------------------------------------------------------------
def time_at(distance, along, t, apex):
    """WHAT: time when the player first reaches `distance` yd along the drill, up to the apex.
    WHY: frames are 0.1 s apart, so we interpolate between the two frames around the crossing
    instead of snapping to the nearest frame (which would add up to 0.1 s of noise)."""
    hits = np.flatnonzero(along[: apex + 1] >= distance)
    if hits.size == 0:
        return np.nan
    i = hits[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (distance - along[i - 1]) / (along[i] - along[i - 1]) * (t[i] - t[i - 1]))


def measure_rep(ev):
    """WHAT: turn one rep (one event_id) into phase features and a normalized path.
    WHY: everything is measured along the drill's own direction so reps run toward different
    parts of the field are comparable, and only up to the apex (the U-turn) because the return
    leg after the turn is not the same length in every year."""
    eid = ev["event_id"].iloc[0]
    ev = ev.sort_values("time")  # the data has no frame id, so time order defines the frames
    check(ev["nfl_id"].nunique() == 1, f"event {eid} has more than one player")
    times = (ev["time"] - ev["time"].iloc[0]).dt.total_seconds().to_numpy()
    gaps = np.diff(times)
    check(bool(np.all(np.abs(gaps - FRAME_SECONDS) <= FRAME_TOLERANCE)),
          f"event {eid} has frames not ~0.1 s apart (min {gaps.min():.3f}, max {gaps.max():.3f})")

    # Trim to the moving segment: first to last frame faster than START_SPEED. t restarts at 0.
    speed_all = ev["s"].to_numpy()
    moving = np.flatnonzero(speed_all > START_SPEED)
    if moving.size < 3:
        check(False, f"event {eid} has too few moving frames to measure")
        return None
    sl = slice(moving[0], moving[-1] + 1)
    t = times[sl] - times[sl][0]
    x, y, s = ev["x"].to_numpy()[sl], ev["y"].to_numpy()[sl], speed_all[sl]

    # Drill direction = from the start point to the point farthest from it (the far end, before the U-turn).
    dx, dy = x - x[0], y - y[0]
    far = int(np.argmax(np.hypot(dx, dy)))
    ux, uy = dx[far], dy[far]
    norm = float(np.hypot(ux, uy))
    ux, uy = ux / norm, uy / norm
    along = dx * ux + dy * uy        # yards along the drill direction
    lateral = -dx * uy + dy * ux     # yards sideways (left/right of the drill line)
    apex = int(np.argmax(along))     # the U-turn: farthest along-drill point

    t5, t10 = time_at(BURST_END, along, t, apex), time_at(CLUB_END, along, t, apex)
    check(not (np.isnan(t5) or np.isnan(t10)), f"event {eid} never reaches {CLUB_END:g} yd before the apex")
    if np.isnan(t5) or np.isnan(t10):
        return None
    # Minimum speed inside the club window: the in-window frames plus the interpolated window edges.
    inside = (t >= t5) & (t <= t10)
    window_speeds = np.concatenate([s[inside], np.interp([t5, t10], t, s)])

    rep = {
        "event_id": eid, "nfl_id": int(ev["nfl_id"].iloc[0]), "draft_year": int(ev["draft_year"].iloc[0]),
        "t_burst": t5, "t_club": t10 - t5, "v_club_min": float(window_speeds.min()),
        "t_to_turn": float(t[apex]), "v_turn": float(s[apex]),
        "course_to_apex": float(along[apex]), "return_leg": float(along[apex] - along[-1]),
    }
    rep["course_ok"] = COURSE_RANGE[0] <= rep["course_to_apex"] <= COURSE_RANGE[1]
    check(rep["course_ok"], f"event {eid} (nfl_id {rep['nfl_id']}): course_to_apex {rep['course_to_apex']:.2f} yd "
                            f"is outside {COURSE_RANGE[0]:g}-{COURSE_RANGE[1]:g} yd "
                            f"({'rep excluded from player averages' if EXCLUDE_FAILED_REPS else 'rep kept, flagged'})")
    path = {"t": t, "along": along, "lateral": lateral, "apex": apex}
    return rep, path


def build_rep_table():
    """WHAT: measure every run-and-club rep in the Combine tracking file.
    WHY: one row per rep is the raw material; players are averaged afterwards."""
    cols = ["event_id", "nfl_id", "entity_type", "time", "drill_name", "x", "y", "s", "draft_year"]
    tr = pd.read_csv("data/combine_tracking.csv", usecols=cols, parse_dates=["time"])
    tr = tr[(tr["drill_name"] == DRILL) & (tr["entity_type"] == "PLAYER")]
    reps, paths = [], {}
    for eid, ev in tr.groupby("event_id", sort=False):
        out = measure_rep(ev)
        if out is not None:
            reps.append(out[0])
            paths[eid] = out[1]
    reps = pd.DataFrame(reps)
    check(reps["event_id"].is_unique, "duplicate event_id in the rep table")
    return reps, paths


def build_player_features(reps, base):
    """WHAT: average each role-population player's reps, add within-class z-scores, save the file.
    WHY: a player is the unit of analysis. z-scores are computed within draft year (among the
    role-population players who have the drill) because drill setups differ by class. The file holds
    features only, never NFL outcomes. Reps that failed the course check are left out when
    EXCLUDE_FAILED_REPS is True, so one bad rep cannot distort a player's average or a class's z-scores."""
    usable = reps[reps["course_ok"]] if EXCLUDE_FAILED_REPS else reps
    agg = usable.groupby("nfl_id").agg(**{f: (f, "mean") for f in REP_FEATURES},
                                       n_attempts=("event_id", "nunique"),
                                       course_flag=("course_ok", lambda s: bool((~s).any()))).reset_index()
    feat = base[["nfl_id", "name", "draft_year"]].merge(agg, on="nfl_id", how="inner", validate="one_to_one")
    year_in_tracking = reps.groupby("nfl_id")["draft_year"].first()
    assert (feat["nfl_id"].map(year_in_tracking) == feat["draft_year"]).all(), "draft year mismatch"
    for f in REP_FEATURES:
        feat[f"{f}_z"] = feat.groupby("draft_year")[f].transform(lambda v: (v - v.mean()) / v.std(ddof=1))
    feat.to_csv(FEATURES_OUT, index=False)
    return feat


# ---------------------------------------------------------------------------
# 3. SMALL STATISTICS HELPERS
# ---------------------------------------------------------------------------
def association(d, x, y):
    """WHAT: Spearman rho (+ p) and simple-linear R^2 between two columns, using complete pairs.
    WHY: rho is robust to outliers and does not assume a straight line; R^2 says how much of the
    variation is shared, which is the 'is it hidden?' question."""
    s = d[[x, y]].dropna()
    if len(s) < 3 or s[x].nunique() < 2 or s[y].nunique() < 2:
        return {"n": len(s), "rho": np.nan, "p": np.nan, "r2": np.nan}
    rho, p = stats.spearmanr(s[x], s[y])
    return {"n": len(s), "rho": float(rho), "p": float(p), "r2": float(stats.pearsonr(s[x], s[y]).statistic ** 2)}


def strength(rho):
    """Plain-language label for a correlation size (a convention, not a test)."""
    a = abs(rho)
    return "negligible" if a < 0.2 else "weak" if a < 0.4 else "moderate" if a < 0.6 else "strong"


def small_flag(n):
    return f"small sample (n<{SMALL_N})" if n < SMALL_N else ""


def wls_fit(X, y, w):
    """Weighted least squares via sqrt-weight scaling. WHY: each player's pressure rate is based on a
    different number of rushes, so players with more rushes should count more."""
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def model_metrics(X, y, w, label):
    """WHAT: in-sample R^2, adjusted R^2 and leave-one-out R^2 for one weighted linear model.
    WHY: in-sample R^2 can only go up when a variable is added; adjusted R^2 penalizes that; leave-one-out
    R^2 (fit without a player, predict him) is the honest out-of-sample number. All are weighted,
    and all measure error against the weighted mean of the outcome."""
    n, p = X.shape
    k = p - 1
    if np.linalg.matrix_rank(X * np.sqrt(w)[:, None]) < p:
        check(False, f"{label}: design matrix is rank deficient")
    beta = wls_fit(X, y, w)
    ybar = np.average(y, weights=w)
    sst = float(np.sum(w * (y - ybar) ** 2))
    sse = float(np.sum(w * (y - X @ beta) ** 2))
    r2 = 1 - sse / sst
    adj = 1 - (1 - r2) * (n - 1) / (n - k - 1) if n - k - 1 > 0 else np.nan
    press = 0.0
    for i in range(n):
        keep = np.arange(n) != i
        b_i = wls_fit(X[keep], y[keep], w[keep])
        press += float(w[i] * (y[i] - X[i] @ b_i) ** 2)
    return {"n": n, "k": k, "r2": r2, "adj_r2": adj, "loo_r2": 1 - press / sst, "beta": beta, "sse": sse}


def coefficient_inference(X, y, w, j):
    """Classical weighted-least-squares standard error, 95% CI and p-value for coefficient j."""
    n, p = X.shape
    sw = np.sqrt(w)
    beta = wls_fit(X, y, w)
    resid = (y - X @ beta) * sw
    dof = n - p
    cov = (resid @ resid / dof) * np.linalg.inv((X * sw[:, None]).T @ (X * sw[:, None]))
    se = float(np.sqrt(cov[j, j]))
    t_stat = float(beta[j] / se)
    crit = stats.t.ppf(0.975, dof)
    return {"coef": float(beta[j]), "se": se, "p": float(2 * stats.t.sf(abs(t_stat), dof)),
            "ci_low": float(beta[j] - crit * se), "ci_high": float(beta[j] + crit * se), "dof": dof}


# ---------------------------------------------------------------------------
# 4. STEP 2: IS THE CLUB PHASE "HIDDEN"?
# ---------------------------------------------------------------------------
def step2_hidden(df):
    """WHAT: relate club-phase time (and, for comparison, time-to-turn and burst time) to the 40, 10-yard
    split, three-cone and short shuttle, and to draft position. WHY: the idea is that club speed is NOT
    straight-line speed and was barely valued by teams. Three-cone and shuttle times exist for far fewer
    players than the 40, so every row reports its own n. Undrafted players get a yes/no comparison
    instead of an invented pick number."""
    rows, undrafted_rows = [], []
    drafted = df[df["undrafted"] == 0]
    for feat in ["t_club", "t_to_turn", "t_burst"]:
        for other in ["forty", "ten_yd_split", "three_cone", "short_shuttle"]:
            rows.append({"feature": feat, "compared_with": other, **association(df, feat, other)})
        rows.append({"feature": f"{feat}_z", "compared_with": "log_pick (drafted only)",
                     **association(drafted, f"{feat}_z", "log_pick")})
        und, dra = df.loc[df["undrafted"] == 1, f"{feat}_z"], drafted[f"{feat}_z"]
        undrafted_rows.append({"feature": f"{feat}_z", "n_undrafted": len(und), "n_drafted": len(dra),
                               "median_z_undrafted": und.median(), "median_z_drafted": dra.median(),
                               "mann_whitney_p": float(stats.mannwhitneyu(und, dra).pvalue)})
    hidden = pd.DataFrame(rows)
    hidden["note"] = hidden["n"].map(small_flag)
    undrafted_tbl = pd.DataFrame(undrafted_rows)
    return hidden, undrafted_tbl


# ---------------------------------------------------------------------------
# 5. STEP 3: DOES THE CLUB PHASE PREDICT PRESSURE?
# ---------------------------------------------------------------------------
def step3_models(press, outcome="pressure_rate", score_col="t_club_z", score_name="club", datasets=None):
    """WHAT: weighted linear models of an NFL outcome: A draft only, B draft + a run-and-club score,
    C score only, plus a mean-only reference. Run on every dataset in `datasets` (default: all classes
    = main, and 2023-24 = check).
    WHY: the question is whether the Combine score adds anything that draft position does not already say.
    Inputs are draft position, class and the score only. The NFL outcome (pressure rate or get-off) is
    never an input; the asserts below enforce that."""
    datasets = DATASETS_MAIN_CHECK if datasets is None else datasets
    assert outcome in OUTCOME_COLUMNS and score_col not in OUTCOME_COLUMNS, "outcome/predictor roles are mixed up"
    name_a, name_b, name_c = "A: draft only", f"B: draft + {score_name}", f"C: {score_name} only"
    results, coefs = [], {}
    for label, years in datasets:
        d = press[press["draft_year"].isin(years)].copy()
        year_cols = []
        for yr in sorted(d["draft_year"].unique())[1:]:  # first class is the reference level
            d[f"yr_{yr}"] = (d["draft_year"] == yr).astype(float)
            year_cols.append(f"yr_{yr}")
        # A predictor that never varies inside a dataset (e.g. no undrafted player in the 2025-only sample) carries
        # no information and makes the fit singular, so it is left out and the table says so.
        draft_cols = [c for c in ["log_pick", "undrafted"] + year_cols if d[c].nunique() > 1]
        left_out = [c for c in ["log_pick", "undrafted"] + year_cols if c not in draft_cols]
        note = f"left out (constant here): {', '.join(left_out)}" if left_out else ""
        sets = {name_a: draft_cols,
                name_b: draft_cols + [score_col],
                name_c: [score_col],
                "Reference: mean only": []}
        y, w = d[outcome].to_numpy(float), d["rush_weight"].to_numpy(float)
        for name, cols in sets.items():
            assert not (set(cols) & OUTCOME_COLUMNS), f"outcome leaked into predictors: {set(cols) & OUTCOME_COLUMNS}"
            X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cols])
            m = model_metrics(X, y, w, f"{label} / {name}")
            results.append({"dataset": label, "model": name, "n": m["n"], "predictors": m["k"],
                            "in_sample_r2": m["r2"], "adj_r2": m["adj_r2"], "loo_r2": m["loo_r2"],
                            "note": note if name in (name_a, name_b) else ""})
            if name == name_b:
                coefs[label] = {**coefficient_inference(X, y, w, X.shape[1] - 1), "n": len(d)}
    res = pd.DataFrame(results)
    added = []
    for label in res["dataset"].unique():
        r = res[res["dataset"] == label].set_index("model")
        added.append({"dataset": label, "n": int(r.loc[name_a, "n"]),
                      "added_in_sample": r.loc[name_b, "in_sample_r2"] - r.loc[name_a, "in_sample_r2"],
                      "added_adjusted": r.loc[name_b, "adj_r2"] - r.loc[name_a, "adj_r2"],
                      "added_loo": r.loc[name_b, "loo_r2"] - r.loc[name_a, "loo_r2"]})
    return res, pd.DataFrame(added), coefs


def club_score(reps, base, exclude_failed, kind):
    """WHAT: a per-player club-phase score within draft class, in one of two forms.
    'z' = (t_club - class mean) / class SD; 'pct' = within-class percentile rank rescaled to ~unit SD
    (unaffected by extreme values). WHY: a z-score uses the class SD, so a single bad rep can shrink every
    z in its class; the percentile form is the check that the result is not an artifact of that."""
    usable = reps[reps["course_ok"]] if exclude_failed else reps
    f = base[["nfl_id", "draft_year"]].merge(usable.groupby("nfl_id")[["t_club"]].mean().reset_index(), on="nfl_id")
    if kind == "z":
        s = f.groupby("draft_year")["t_club"].transform(lambda v: (v - v.mean()) / v.std(ddof=1))
    else:
        s = (f.groupby("draft_year")["t_club"].rank(pct=True) - 0.5) * np.sqrt(12)
    return pd.Series(s.to_numpy(), index=f["nfl_id"])


def drop_one_fits(d, outcome, score_col, score_name, datasets):
    """WHAT: refit draft-only vs draft + score with each player removed in turn, for the main and check sets.
    WHY: with 28-39 players one or two players can carry a result; this shows how far the added
    leave-one-out R^2 moves when any single player is left out. (z-scores are kept as computed.)"""
    rows = []
    for pid, nm in zip(d["nfl_id"], d["name"]):
        _, add, co = step3_models(d[d["nfl_id"] != pid], outcome, score_col, score_name, datasets)
        a = add.set_index("dataset")
        row = {"dropped": nm}
        for tag, (label, _) in zip(("main", "check"), datasets):
            row[f"{tag}_added_loo"] = a.loc[label, "added_loo"]
            row[f"{tag}_coef"] = co[label]["coef"]
            row[f"{tag}_p"] = co[label]["p"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("main_added_loo").reset_index(drop=True)


def summarize_drops(drops):
    """Range of the added leave-one-out R^2 over the drop-one fits, plus the players whose removal hurts most."""
    return {"n_fits": len(drops),
            "main_min": drops["main_added_loo"].min(), "main_max": drops["main_added_loo"].max(),
            "check_min": drops["check_added_loo"].min(), "check_max": drops["check_added_loo"].max(),
            "share_positive_main": float((drops["main_added_loo"] > 0).mean()),
            "share_positive_check": float((drops["check_added_loo"] > 0).mean()),
            "lowest": drops.head(3)[["dropped", "main_added_loo"]].values.tolist()}


def step3b_robustness(press, reps, base):
    """WHAT: (1) rerun the draft-vs-draft+club comparison with other defensible ways to score and clean
    the club phase; (2) drop one player at a time and see how far the added R^2 moves.
    WHY: with 28-39 players a result can hinge on one data-cleaning choice or one or two players.
    This shows how much of the result survives. main = all classes, check = 2023-24."""
    rows = []
    for kind in ("z", "pct"):
        for excl in (EXCLUDE_FAILED_REPS, not EXCLUDE_FAILED_REPS):
            p2 = press.copy()
            p2["t_club_z"] = p2["nfl_id"].map(club_score(reps, base, excl, kind))
            _, add, co = step3_models(p2)
            a = add.set_index("dataset")
            label = ("z-score" if kind == "z" else "within-class percentile rank") + \
                    (", failed rep excluded" if excl else ", failed rep kept") + \
                    (" (as run above)" if kind == "z" and excl == EXCLUDE_FAILED_REPS else "")
            rows.append({"club score": label,
                         "main: added LOO R2": a.loc[MAIN_LABEL, "added_loo"], "main: coef": co[MAIN_LABEL]["coef"], "main: p": co[MAIN_LABEL]["p"],
                         "check: added LOO R2": a.loc[CHECK_LABEL, "added_loo"], "check: coef": co[CHECK_LABEL]["coef"], "check: p": co[CHECK_LABEL]["p"]})
    variants = pd.DataFrame(rows)
    drops = drop_one_fits(press, "pressure_rate", "t_club_z", "club", DATASETS_MAIN_CHECK)
    return variants, drops, summarize_drops(drops)


def explain_coef(c):
    """Plain-words meaning of the t_club_z coefficient (units: pressure-rate points per 1 SD)."""
    pts = abs(c["coef"]) * 100
    if pts < 0.05:
        return ("the club phase goes with essentially no difference in pressure rate (the coefficient is about zero), "
                "holding draft position and class fixed")
    if c["coef"] < 0:
        return (f"each 1 SD FASTER club phase (relative to the class) goes with about {pts:.1f} percentage points "
                f"HIGHER pressure rate, holding draft position and class fixed (negative coefficient = faster club, "
                f"more pressure: the direction the idea predicts)")
    return (f"each 1 SD SLOWER club phase (relative to the class) goes with about {pts:.1f} percentage points "
            f"HIGHER pressure rate, holding draft position and class fixed (positive coefficient = slower club, "
            f"more pressure: the OPPOSITE of the direction the idea predicts)")


# ---------------------------------------------------------------------------
# 5c. RUN TO THE TURN vs NFL GET-OFF
# ---------------------------------------------------------------------------
GETOFF_SEGMENTS = [("t_to_turn_z", "run to the turn (start to U-turn)"), ("t_burst_z", "burst (0-5 yd)"),
                   ("t_club_z", "club move (5-10 yd)"), ("t_after_club_z", "10 yd to the turn")]


def find_data_dictionary():
    """WHAT: look for a data-dictionary file anywhere in the project. WHY: the definition of player_get_off
    should come from the competition's own dictionary, not from a guess; if no file is there we say so."""
    keys = ("dictionary", "codebook", "data_dict")
    return sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                  if p.is_file() and ".git" not in p.parts and any(k in p.name.lower() for k in keys))


def partial_spearman(d, x, y, controls):
    """WHAT: Spearman correlation of x and y after removing what the control columns explain (rank-residual
    method). WHY: shows whether a relation survives once the 40 (or draft position) is accounted for.
    Only players with every column present are used; the plain rho on those same players is returned too,
    so the before/after comparison uses identical players."""
    s = d[[x, y] + controls].dropna()
    n, k = len(s), len(controls)
    if n < k + 4:
        return {"n": n, "rho_same_players": np.nan, "partial_rho": np.nan, "p": np.nan}
    ranks = s.rank().to_numpy()
    Z = np.column_stack([np.ones(n), ranks[:, 2:]])
    resid = ranks[:, :2] - Z @ np.linalg.lstsq(Z, ranks[:, :2], rcond=None)[0]
    r = float(np.clip(np.corrcoef(resid.T)[0, 1], -1, 1))
    dof = n - k - 2
    p = 0.0 if abs(r) >= 1 else float(2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r * r)), dof))
    return {"n": n, "rho_same_players": float(stats.spearmanr(s[x], s[y]).statistic), "partial_rho": r, "p": p}


def explain_coef_getoff(c):
    """Plain-words meaning of the t_to_turn_z coefficient (units: seconds of median get-off per 1 SD)."""
    secs = abs(c["coef"])
    return (f"each 1 SD {'SLOWER' if c['coef'] > 0 else 'FASTER'} run to the turn (relative to the class) goes with a median get-off "
            f"about {secs:.3f} s {'LONGER (slower)' if c['coef'] > 0 else 'SHORTER (quicker)'}, holding draft position and class fixed")


def step_getoff(g):
    """WHAT: does the run to the turn relate to NFL get-off? Uses players with MIN_RUSHES+ pass rushes who
    have the drill and a median get-off. Reports association, association after controlling for the 40 and
    for draft position, draft-only vs draft + turn models (weighted, leave-one-out), a drop-one-player
    range, and the burst / club / 10-yd-to-turn segments separately; for all classes (main) and 2023-24 (check).
    WHY: get-off is an NFL game measure used ONLY as an outcome here, never as a predictor (step3_models
    asserts that), so this asks whether the Combine run predicts it."""
    segments, partial = [], []
    for label, years in DATASETS_MAIN_CHECK:
        sub = g[g["draft_year"].isin(years)]
        for col, name in GETOFF_SEGMENTS:
            segments.append({"dataset": label, "run segment": name, **association(sub, col, "median_get_off")})
        for cname, controls in [("the 40", ["forty"]), ("log draft pick (+ undrafted flag)", ["log_pick", "undrafted"])]:
            partial.append({"dataset": label, "controlling for": cname,
                            **partial_spearman(sub, "t_to_turn_z", "median_get_off", controls)})
    models, added, coefs = step3_models(g, "median_get_off", "t_to_turn_z", "turn", DATASETS_MAIN_CHECK)
    drops = drop_one_fits(g, "median_get_off", "t_to_turn_z", "turn", DATASETS_MAIN_CHECK)
    return {"segments": pd.DataFrame(segments), "partial": pd.DataFrame(partial), "models": models, "added": added,
            "coefs": coefs, "drops": drops, "drop_summary": summarize_drops(drops),
            "n": {label: int(g["draft_year"].isin(years).sum()) for label, years in DATASETS_MAIN_CHECK},
            "dictionary_hits": find_data_dictionary()}


# ---------------------------------------------------------------------------
# 6. STEP 4: NON-LINEAR CHECK (QUARTILES)
# ---------------------------------------------------------------------------
def step4_quartiles(df, press_ids):
    """WHAT: within each draft class, split players with the drill into quartiles of t_club, then
    summarize NFL pressure for the quartile members who reached the rush minimum.
    WHY: a straight-line model can hide a threshold (e.g. only the slowest quartile is bad). Quartiles
    come from all role-population players with the drill (a bigger reference group per class)."""
    d = df[df["n_attempts"].notna()].copy()
    d["club_quartile"] = d.groupby("draft_year")["t_club"].transform(
        lambda s: np.ceil(4 * s.rank(method="first") / len(s))).astype(int)
    labels = {1: "Q1 (fastest club)", 2: "Q2", 3: "Q3", 4: "Q4 (slowest club)"}
    rows = []
    for q in range(1, 5):
        g = d[d["club_quartile"] == q]
        gp = g[g["nfl_id"].isin(press_ids)]
        rows.append({"quartile": labels[q], "players_with_drill": len(g), "players_in_pressure_pop": len(gp),
                     "mean_t_club_sec": g["t_club"].mean(), "mean_pressure_rate": gp["pressure_rate"].mean(),
                     "success_rate": gp["success"].mean(), "note": small_flag(len(gp))})
    tbl = pd.DataFrame(rows)
    means = tbl["mean_pressure_rate"].to_numpy()
    steps = np.diff(means)
    total = means[-1] - means[0]
    if np.any(np.isnan(means)):
        pattern = "cannot be judged (an empty quartile)"
    elif np.all(steps * total > 0):
        pattern = "a steady trend (every step between neighboring quartiles moves the same way)"
    elif np.abs(steps).max() >= 0.6 * np.abs(steps).sum():
        j = int(np.abs(steps).argmax())
        pattern = f"threshold-like (most of the movement is the jump from Q{j + 1} to Q{j + 2})"
    else:
        pattern = "neither a steady trend nor a clear threshold"
    return tbl, pattern, d


# ---------------------------------------------------------------------------
# 7. STEP 5: MID-ROUND AND UNDRAFTED TABLES
# ---------------------------------------------------------------------------
def player_table(d):
    """WHAT: tidy per-player table for the mid-round / undrafted focus. WHY: this is the evidence a reader
    can check player by player. Success needs >= MIN_RUSHES and pressure above the average."""
    t = d.sort_values("t_club").copy()
    t["success_label"] = np.where(t["rushes"] < MIN_RUSHES, "No (<30 rushes)", np.where(t["success"], "Yes", "No"))
    return t[["name", "draft_year", "draft_round", "draft_pick", "forty", "t_club", "t_club_z", "rushes",
              "pressure_rate", "success_label"]].rename(columns={"draft_pick": "pick", "t_club": "t_club_sec",
                                                                  "success_label": "success"}).reset_index(drop=True)


def step5_mid_round(df, press_ids):
    d = df[df["n_attempts"].notna()]
    mid = d[d["round_group"] == "Mid"]
    und = d[d["round_group"] == "Undrafted"]
    # Fastest half vs slowest half of t_club_z among mid-rounders who reached the rush minimum.
    # z (within class) is used for the split so classes are compared fairly; with an odd count the
    # middle player is left out so the two halves are the same size.
    mp = mid[mid["nfl_id"].isin(press_ids)].sort_values(["t_club_z", "t_club"])
    half = len(mp) // 2
    fast, slow = mp.iloc[:half], mp.iloc[len(mp) - half:]
    table = [[int(fast["success"].sum()), half - int(fast["success"].sum())],
             [int(slow["success"].sum()), half - int(slow["success"].sum())]]
    halves = {"n_each": half, "n_mid_total": len(mp), "fast_success": table[0][0], "slow_success": table[1][0],
              "fast_rate": table[0][0] / half if half else np.nan, "slow_rate": table[1][0] / half if half else np.nan,
              "fast_mean_pr": fast["pressure_rate"].mean(), "slow_mean_pr": slow["pressure_rate"].mean(),
              "fisher_p": float(stats.fisher_exact(table)[1]) if half else np.nan}
    return player_table(mid), player_table(und), halves


# ---------------------------------------------------------------------------
# 8. STEP 6: CHARTS
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11.5,
                     "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False})


def titled(fig, title, caption):
    """Title plus a one-line caption (the 'so what')."""
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.935, caption, fontsize=11, ha="left", color="#444444")


def last_name(name):
    return name.split()[-1]


def place_labels(ax, xs, ys, names, sizes, all_x, all_y, all_sizes, fontsize=8.5):
    """WHAT: write each name next to its dot, trying several offsets and keeping the first that does not
    cover another dot or label. WHY: with 20+ labelled players, fixed offsets pile names on top of each
    other. Call this AFTER the final layout, so the pixel measurements match the saved picture.
    xs/ys/sizes are the labelled dots; all_x/all_y/all_sizes are every dot in the panel (labels avoid all of them)."""
    fig = ax.figure
    fig.canvas.draw()  # text sizes can only be measured after a draw
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    xs, ys, sizes = np.asarray(xs, float), np.asarray(ys, float), np.asarray(sizes, float)
    centers = ax.transData.transform(np.column_stack([np.asarray(all_x, float), np.asarray(all_y, float)]))
    all_radii = np.sqrt(np.asarray(all_sizes, float)) / 2 * px_per_pt + 2
    occupied = [(cx - r, cy - r, cx + r, cy + r) for (cx, cy), r in zip(centers, all_radii)]
    radii = np.sqrt(sizes) / 2 * px_per_pt + 2
    offsets = [(6, 4), (6, -11), (-6, 4), (-6, -11), (0, 11), (0, -15), (14, 14), (-14, 14), (14, -19), (-14, -19),
               (24, 2), (-24, 2), (30, 24), (-30, 24), (30, -28), (-30, -28), (44, 8), (-44, 8), (0, 30), (0, -34)]

    def overlaps(a, b):
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    for x, y, name, r in zip(xs, ys, names, radii):
        best = None
        for dx, dy in offsets:
            extra = r / px_per_pt  # push the label clear of big dots
            ox = dx + (extra if dx > 0 else -extra if dx < 0 else 0)
            t = ax.annotate(name, (x, y), xytext=(ox, dy), textcoords="offset points", fontsize=fontsize,
                            ha="left" if dx >= 0 else "right", color="#222222",
                            arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.6, shrinkA=1, shrinkB=2))
            t.update_positions(renderer)  # an annotation is only positioned once told to; without this the box is wrong
            bb = matplotlib.text.Text.get_window_extent(t, renderer)  # the text box only, not the leader line
            box = (bb.x0, bb.y0, bb.x1, bb.y1)
            inside = ax.bbox.x0 <= bb.x0 and bb.x1 <= ax.bbox.x1 and ax.bbox.y0 <= bb.y0 and bb.y1 <= ax.bbox.y1
            score = sum(overlaps(box, o) for o in occupied) + (0 if inside else 3)
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, t, box)
            else:
                t.remove()
            if score == 0:
                break
        occupied.append(best[2])


def fig1_phases(paths, reps, year_check):
    """Figure 1: every path for one class along the drill direction, with the phases shaded."""
    fig = plt.figure(figsize=(14, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1], wspace=0.22)
    ax = fig.add_subplot(gs[0])
    ids = reps.loc[reps["draft_year"] == PATH_YEAR, "event_id"]
    ax.axvspan(0, BURST_END, color="#9ecae1", alpha=0.35, zorder=0)
    ax.axvspan(BURST_END, CLUB_END, color="#fdae6b", alpha=0.35, zorder=0)
    for eid in ids:
        p = paths[eid]
        lat = p["lateral"] * (1 if p["lateral"][-1] >= 0 else -1)  # mirror so every rep ends on the + side
        ax.plot(p["along"], lat, color="#7a7a7a", alpha=0.35, lw=1)
        ax.scatter(p["along"][p["apex"]], lat[p["apex"]], color="#c8102e", s=22, zorder=3)
    ax.scatter([0], [0], color="black", s=45, zorder=4)
    ax.annotate("start (0, 0)", (0, 0), xytext=(0.2, -3.1), fontsize=10)
    ax.text(BURST_END / 2, 3.65, f"BURST\n0-{BURST_END:g} yd", ha="center", va="top", fontsize=11, fontweight="bold")
    ax.text((BURST_END + CLUB_END) / 2, 3.65, f"CLUB MOVE\n{BURST_END:g}-{CLUB_END:g} yd", ha="center", va="top",
            fontsize=11, fontweight="bold")
    ax.scatter([], [], color="#c8102e", s=22, label="U-turn (apex)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(-0.8, 18)
    ax.set_ylim(-3.6, 3.9)
    ax.set_aspect("equal")
    ax.set_xlabel("distance along the drill direction (yards)")
    ax.set_ylabel("sideways distance (yards)")
    ax.set_title(f"{PATH_YEAR} class: {len(ids)} reps (gray), drawn from the start to the end of the moving segment")
    ax2 = fig.add_subplot(gs[1])
    yrs = year_check.index.astype(str)
    bars = ax2.bar(yrs, year_check["median_return_leg"], color=["#7a7a7a", "#7a7a7a", "#c8102e"][: len(yrs)])
    for b, n in zip(bars, year_check["n_reps"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.1f} yd\n(n={n})",
                 ha="center", fontsize=10)
    ax2.set_ylim(0, year_check["median_return_leg"].max() * 1.3)
    ax2.set_xlabel("draft class")
    ax2.set_ylabel("median return leg after the apex (yards)")
    ax2.set_title("Return leg by class")
    titled(fig, "Run-and-club drill: the burst, the club move and the U-turn",
           "Phases are measured only up to the U-turn, so classes compare fairly (the 2025 return leg after the turn is about twice as long).")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.12)  # tight_layout cannot handle equal-aspect axes
    fig.savefig(FIG_DIR / "01_drill_phases.png", dpi=150)
    plt.close(fig)


def fig2_club_vs_forty(df, hidden):
    """Figure 2: club time vs 40-yard time (club speed is not straight-line speed)."""
    d = df[(df["n_attempts"].notna()) & df["forty"].notna()]
    row = hidden[(hidden["feature"] == "t_club") & (hidden["compared_with"] == "forty")].iloc[0]
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    played = d[d["rushes"] >= MIN_RUSHES]
    ax.scatter(d.loc[d["rushes"] < MIN_RUSHES, "forty"], d.loc[d["rushes"] < MIN_RUSHES, "t_club"], s=60,
               facecolors="none", edgecolors="#9a9a9a", lw=1.4, label=f"fewer than {MIN_RUSHES} NFL rushes (no success label)")
    for ok, color, lab in [(False, "#e08214", "not successful (pressure rate at or below average)"),
                           (True, "#1b7837", "successful (pressure rate above average)")]:
        g = played[played["success"] == ok]
        ax.scatter(g["forty"], g["t_club"], s=75, color=color, edgecolor="white", lw=0.8, label=lab, zorder=3)
    # R² in the lower-left corner, where there are no dots.
    ax.text(0.02, 0.03, f"R² = {row['r2']:.2f}   (Spearman rho = {row['rho']:+.2f}, n = {int(row['n'])})",
            transform=ax.transAxes, va="bottom", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("40-yard dash time (seconds)")
    ax.set_ylabel("club-phase time, 5 to 10 yd (seconds)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10)
    titled(fig, "Club-phase time is not 40-yard speed",
           "Each dot is an edge rusher; labels = mid-round (rounds 3-5) and undrafted players. A fast 40 does not predict a fast club phase.")
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    lab = d[d["round_group"].isin(["Mid", "Undrafted"])]
    place_labels(ax, lab["forty"], lab["t_club"], [last_name(n) for n in lab["name"]], np.full(len(lab), 75.0),
                 d["forty"], d["t_club"], np.full(len(d), 75.0))
    fig.savefig(FIG_DIR / "02_club_vs_forty.png", dpi=150)
    plt.close(fig)


def scatter_by_group(ax, d, xcol, ycol, size):
    """Dots coloured by draft-round group; 2025-class players drawn as triangles, earlier classes as circles."""
    for grp in GROUP_ORDER:
        for marker, mask in (("o", d["draft_year"] != 2025), ("^", d["draft_year"] == 2025)):
            g = d[mask & (d["round_group"] == grp)]
            ax.scatter(g[xcol], g[ycol], s=size[g.index], marker=marker, color=GROUP_COLORS[grp], alpha=0.8,
                       edgecolor="white", lw=0.8, zorder=3)


def group_legend_handles(d):
    """Legend entries for the round groups and the two class markers (shared by charts 03 and 05)."""
    handles = [plt.Line2D([], [], marker="o", ls="", color=GROUP_COLORS[g], markersize=10,
                          label=f"{g} (n={int((d['round_group'] == g).sum())})") for g in GROUP_ORDER]
    handles.append(plt.Line2D([], [], marker="o", ls="", color="#555555", markersize=9, label="2023-24 classes"))
    handles.append(plt.Line2D([], [], marker="^", ls="", color="#555555", markersize=10, label="2025 class (one NFL season only)"))
    return handles


def fig3_club_vs_pressure(press, avg_pr):
    """Figure 3: club-phase z-score vs NFL pressure rate, all three classes in one panel (main result)."""
    fig, ax = plt.subplots(figsize=(12.5, 8.4))
    size = (30 + 330 * press["rush_weight"] / press["rush_weight"].max()) * np.where(press["draft_year"] == 2025, 1.35, 1.0)
    scatter_by_group(ax, press, "t_club_z", "pressure_rate", size)
    ax.axhline(avg_pr, color="black", ls="--", lw=1.2)
    ax.axvline(0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_title(f"All three classes, n={len(press)}")
    ax.set_xlabel("club-phase time vs class average (z-score; left = faster)")
    ax.set_ylabel("NFL pressure rate (share of pass rushes)")
    handles = group_legend_handles(press)
    handles.append(plt.Line2D([], [], color="black", ls="--", label=f"success line = average pressure rate ({avg_pr:.3f})"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10.5,
               title="Draft round group (dot size = number of pass rushes)")
    titled(fig, "Club-phase speed vs NFL pass-rush pressure",
           "Left of 0 = faster club phase than the class. Labels = mid-round picks (rounds 3-5). 2025 players (triangles) have only one NFL season, so fewer rushes.")
    fig.tight_layout(rect=[0, 0.12, 1, 0.92])
    m = press[press["round_group"] == "Mid"]
    place_labels(ax, m["t_club_z"], m["pressure_rate"], [last_name(n) for n in m["name"]], size[m.index],
                 press["t_club_z"], press["pressure_rate"], size)
    fig.savefig(FIG_DIR / "03_club_vs_pressure.png", dpi=150)
    plt.close(fig)


def fig5_turn_vs_getoff(g, seg_main, partial_main):
    """Figure 5: run-to-the-turn z-score vs NFL median get-off (an NFL game measure used only as an outcome)."""
    fig, ax = plt.subplots(figsize=(12.5, 8.4))
    size = (30 + 330 * g["rush_weight"] / g["rush_weight"].max()) * np.where(g["draft_year"] == 2025, 1.35, 1.0)
    scatter_by_group(ax, g, "t_to_turn_z", "median_get_off", size)
    ax.axvline(0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_title(f"All three classes, players with {MIN_RUSHES}+ pass rushes, n={len(g)}")
    ax.set_xlabel("run to the turn vs class average (z-score; left = faster)")
    ax.set_ylabel("NFL median get-off (seconds; lower = quicker)")
    fig.legend(handles=group_legend_handles(g), loc="lower center", ncol=3, frameon=False, fontsize=10.5,
               title="Draft round group (dot size = number of pass rushes)")
    p40 = partial_main[partial_main["controlling for"] == "the 40"].iloc[0]
    pdr = partial_main[partial_main["controlling for"] != "the 40"].iloc[0]
    titled(fig, "Run to the U-turn vs NFL get-off",
           f"rho = {seg_main['rho']:+.2f} (p = {seg_main['p']:.3f}, n = {len(g)}); after draft position {pdr['partial_rho']:+.2f}; "
           f"after the 40 {p40['partial_rho']:+.2f} (n = {int(p40['n'])}). Get-off is an NFL outcome, never a predictor.")
    fig.tight_layout(rect=[0, 0.12, 1, 0.92])
    m = g[g["round_group"] == "Mid"]
    place_labels(ax, m["t_to_turn_z"], m["median_get_off"], [last_name(n) for n in m["name"]], size[m.index],
                 g["t_to_turn_z"], g["median_get_off"], size)
    fig.savefig(FIG_DIR / "05_turn_vs_getoff.png", dpi=150)
    plt.close(fig)


def fig4_r2_added(models, added):
    """Figure 4: R^2 of draft-only vs draft + club, in-sample and leave-one-out (main = all classes, check = 2023-24)."""
    datasets = [MAIN_LABEL, CHECK_LABEL]  # the 2025-only fit (n=11) is in the results table, not charted
    shown = models[models["dataset"].isin(datasets)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(13, 6.8), sharey=True)
    lo = min(0.0, shown["loo_r2"].min())
    hi = max(shown["in_sample_r2"].max(), shown["loo_r2"].max())
    for ax, label in zip(np.atleast_1d(axes), datasets):
        r = models[models["dataset"] == label].set_index("model")
        x = np.arange(2)
        for off, name, color in [(-0.19, "A: draft only", "#9a9a9a"), (0.19, "B: draft + club", "#1b6ca8")]:
            vals = [r.loc[name, "in_sample_r2"], r.loc[name, "loo_r2"]]
            bars = ax.bar(x + off, vals, 0.36, color=color, label=name)
            for b, v in zip(bars, vals):
                text = "0.00" if abs(v) < 0.005 else f"{v:.2f}"
                ax.text(b.get_x() + b.get_width() / 2, v + (0.012 if v >= 0 else -0.012), text, ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=10.5)
        a = added.set_index("dataset").loc[label]
        ax.axhline(0, color="black", lw=1)
        ax.set_ylim(lo - 0.07, hi + 0.07)
        ax.tick_params(labelleft=True)
        ax.set_xticks(x, ["In-sample R²\n(fit and scored on the same players)", "Leave-one-out R²\n(each player predicted unseen)"])
        ax.set_title(f"{label}, n={int(r['n'].iloc[0])}\nR² added by club phase: in-sample {a['added_in_sample']:+.2f}, "
                     f"leave-one-out {a['added_loo']:+.2f}")
        ax.set_ylabel("weighted R² for pressure rate")
    np.atleast_1d(axes)[-1].legend(loc="upper right", frameon=False)  # the right panel's top-right corner is empty
    titled(fig, "How much does the club phase add beyond draft position?",
           "In-sample R² can only rise when a variable is added; leave-one-out R² (below zero = worse than the average) shows if the gain holds up.")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(FIG_DIR / "04_r2_added.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. STEP 7: RESULTS FILE
# ---------------------------------------------------------------------------
def fmt(v, d=3):
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "Yes" if v else "No"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        x = 0.0 if round(float(v), d) == 0 else float(v)  # avoid printing "-0.000"
        return f"{x:.{d}f}"
    return str(v)


def md_table(df, d=3, decimals=None):
    """Markdown table without extra dependencies. `decimals` overrides rounding per column."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(fmt(r[c], (decimals or {}).get(c, d)) for c in cols) + " |")
    return "\n".join(lines)


def build_findings(R):
    """WHAT: 8 plain-English findings, each with what was found and how strong it is.
    WHY: wording is chosen from the computed numbers (not hard-coded), so it cannot claim support the
    data does not give. Strength words are a convention: |rho| <0.2 negligible, <0.4 weak, <0.6 moderate.
    R is the dictionary of results built in main()."""
    hidden, undrafted_tbl, added, coefs = R["hidden"], R["undrafted_tbl"], R["added"], R["coefs"]
    q_pattern, q_tbl, halves = R["q_pattern"], R["q_tbl"], R["halves"]
    n_press, n_press_pop, n_flag = R["n_press"], R["n_press_pop"], R["n_flag"]
    variants, drop_summary, go = R["variants"], R["drop_summary"], R["getoff"]
    h = lambda f, o: hidden[(hidden["feature"] == f) & (hidden["compared_with"] == o)].iloc[0]
    out = []
    c40, t40, b40 = h("t_club", "forty"), h("t_to_turn", "forty"), h("t_burst", "forty")
    cten, ccone, cshut = h("t_club", "ten_yd_split"), h("t_club", "three_cone"), h("t_club", "short_shuttle")
    verdict = ("consistent with the idea that club speed is separate from straight-line speed"
               if abs(c40["rho"]) < 0.3 and abs(t40["rho"]) >= 0.3 else
               "only partly consistent with the idea that club speed is separate from straight-line speed"
               if abs(c40["rho"]) < 0.4 else "NOT consistent with the idea that club speed is separate from straight-line speed")
    shuttle_note = (" The short shuttle (a change-of-direction test) is the one drill the club phase tracks, but it rests on a small sample and the p-value is not corrected for the several drills checked."
                    if cshut["p"] < 0.05 else " Neither change-of-direction drill shows a clear link.")
    out.append(f"**Club phase vs the other drills:** vs the 40, Spearman rho = {c40['rho']:+.2f} ({strength(c40['rho'])}), R² = {c40['r2']:.2f} (n = {c40['n']}); "
               f"vs the 10-yard split rho = {cten['rho']:+.2f}, R² = {cten['r2']:.2f} (n = {cten['n']}); "
               f"vs the three-cone rho = {ccone['rho']:+.2f}, R² = {ccone['r2']:.2f} (n = {ccone['n']}, p = {ccone['p']:.2f}); "
               f"vs the short shuttle rho = {cshut['rho']:+.2f}, R² = {cshut['r2']:.2f} (n = {cshut['n']}, p = {cshut['p']:.2f}). "
               f"Time to the turn vs the 40 is rho = {t40['rho']:+.2f}, R² = {t40['r2']:.2f}, and the 0-5 yd burst vs the 40 is rho = {b40['rho']:+.2f}. "
               f"Against the 40 this is {verdict}.{shuttle_note}")
    dr, ud = h("t_club_z", "log_pick (drafted only)"), undrafted_tbl[undrafted_tbl["feature"] == "t_club_z"].iloc[0]
    direction = "a slower club phase goes with later picks" if dr["rho"] > 0 else "a slower club phase goes with earlier picks"
    undrafted_slower = ud["median_z_undrafted"] > ud["median_z_drafted"]
    if ud["mann_whitney_p"] < 0.10 and undrafted_slower:
        verdict2 = ("so undrafted players do have slower club phases than drafted ones, which means the idea that teams "
                    "ignored this trait is only partly supported (teams may use it, or it may track something they do use)")
    else:
        verdict2 = "so there is no clear sign that undrafted players differ on this trait"
    out.append(f"**Draft value:** among drafted players, club-phase z vs log(pick) has rho = {dr['rho']:+.2f} ({strength(dr['rho'])}, p = {dr['p']:.2f}, n = {dr['n']}); "
               f"{direction}. Undrafted players' median club z is {ud['median_z_undrafted']:+.2f} vs {ud['median_z_drafted']:+.2f} for drafted "
               f"(Mann-Whitney p = {ud['mann_whitney_p']:.2f}, n undrafted = {ud['n_undrafted']}{', small sample' if ud['n_undrafted'] < SMALL_N else ''}), {verdict2}.")

    def qual(x):
        return "did not improve out-of-sample prediction" if x <= 0 else "gave a very small out-of-sample gain" if x < 0.05 else "gave a modest out-of-sample gain" if x < 0.15 else "gave a substantial out-of-sample gain"

    def pressure_bullet(label, tag):
        a, c = added.set_index("dataset").loc[label], coefs[label]
        ci_note = ("the 95% interval includes zero, so this is suggestive, not established"
                   if c["ci_low"] < 0 < c["ci_high"] else "the 95% interval excludes zero")
        return (f"**{tag} (n = {int(a['n'])}):** adding the club phase to draft position changed R² by {a['added_in_sample']:+.3f} in-sample, "
                f"{a['added_adjusted']:+.3f} adjusted and {a['added_loo']:+.3f} leave-one-out, so it {qual(a['added_loo'])}. "
                f"The coefficient is {c['coef']:+.3f} per SD (95% CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f}, p = {c['p']:.2f}; {ci_note}): {explain_coef(c)}.")

    out.append(pressure_bullet(MAIN_LABEL, "Main pressure result, all three classes"))
    a_s, c_s, c_m = added.set_index("dataset").loc[SMALL_LABEL], coefs[SMALL_LABEL], coefs[MAIN_LABEL]
    if abs(c_s["coef"]) * 100 < 0.05:
        rel = "an essentially zero relationship, so the main result does not show up in the 2025 class on its own"
    else:
        rel = f"{'the same direction as' if np.sign(c_s['coef']) == np.sign(c_m['coef']) else 'the OPPOSITE direction from'} the main result"
    out.append(pressure_bullet(CHECK_LABEL, "Check, 2023-24 classes")
               + f" **2025 alone** (n = {int(a_s['n'])}, small sample, only one NFL season): the club phase changed R² by {a_s['added_in_sample']:+.3f} in-sample "
                 f"and {a_s['added_loo']:+.3f} leave-one-out, with a coefficient of {c_s['coef']:+.4f} per SD (p = {c_s['p']:.2f}): {rel}.")
    shape = (f"**Shape and mid-round picks:** pressure rate by club-phase quartile (fastest to slowest) is "
             f"{', '.join(fmt(v) for v in q_tbl['mean_pressure_rate'])}; this looks like {q_pattern}, but each quartile has only about "
             f"{int(q_tbl['players_in_pressure_pop'].min())}-{int(q_tbl['players_in_pressure_pop'].max())} players with a pressure rate, so differences of a few points are within noise.")
    if halves["n_each"] > 0:
        shape += (f" Among {halves['n_mid_total']} mid-rounders (rounds 3-5) with 30+ rushes, success rate is {halves['fast_rate']:.0%} "
                  f"({halves['fast_success']}/{halves['n_each']}) in the faster half of club-phase z vs {halves['slow_rate']:.0%} ({halves['slow_success']}/{halves['n_each']}) in the slower half "
                  f"(mean pressure rate {halves['fast_mean_pr']:.3f} vs {halves['slow_mean_pr']:.3f}; Fisher exact p = {halves['fisher_p']:.2f}); "
                  f"small sample (n < {SMALL_N} per half), a pattern to check rather than a result.")
    out.append(shape)
    # Robustness bullet: how much of the club-phase gain survives other scoring/cleaning choices and drop-one-player fits.
    pct = variants[variants["club score"].str.startswith("within-class")]
    z_other = variants[variants["club score"].str.startswith("z-score") & ~variants["club score"].str.contains("as run")].iloc[0]
    lows = "; ".join(f"without {n}: {v:+.3f}" for n, v in drop_summary["lowest"])
    fragile = drop_summary["main_min"] <= 0.01
    out.append(f"**Robustness (pressure):** scoring the club phase by within-class percentile rank (not affected by extreme values) gives an all-class added leave-one-out R² of "
               f"{pct['main: added LOO R2'].min():+.3f} to {pct['main: added LOO R2'].max():+.3f} whether or not the failed rep is kept. The plain z-score with the failed rep "
               f"{'kept' if EXCLUDE_FAILED_REPS else 'excluded'} gives {z_other['main: added LOO R2']:+.3f}, because one extreme rep inflates a class's standard deviation and shrinks its z-scores. "
               f"Dropping one player at a time moves the all-class gain between {drop_summary['main_min']:+.3f} and {drop_summary['main_max']:+.3f} "
               f"({drop_summary['share_positive_main']:.0%} of the {drop_summary['n_fits']} fits stay above 0); the lowest are {lows}. "
               + ("So the gain **leans on a few players**: treat it as a lead, not a finding. " if fragile else
                  "So the gain holds up to these checks, but it is still small. ")
               + "These checks were run after seeing the first results, so the p-values are descriptive, not confirmatory.")

    # Get-off bullet: association, controls, models, drop-one, segments, and the 2023-24 check.
    seg, par, gdrop = go["segments"], go["partial"], go["drop_summary"]
    seg_m = seg[(seg["dataset"] == MAIN_LABEL)].set_index("run segment")
    seg_c = seg[(seg["dataset"] == CHECK_LABEL)].set_index("run segment")
    turn_name = GETOFF_SEGMENTS[0][1]
    tm, tc = seg_m.loc[turn_name], seg_c.loc[turn_name]
    pm = par[par["dataset"] == MAIN_LABEL].set_index("controlling for")
    p40, pdr = pm.loc["the 40"], pm.loc["log draft pick (+ undrafted flag)"]
    am, ac = go["added"].set_index("dataset").loc[MAIN_LABEL], go["added"].set_index("dataset").loc[CHECK_LABEL]
    cm = go["coefs"][MAIN_LABEL]
    parts = {name: seg_m.loc[name] for _, name in GETOFF_SEGMENTS[1:]}
    seg_txt = "; ".join(f"{name} rho = {r['rho']:+.2f} (p = {r['p']:.2f})" for name, r in parts.items())
    out.append(f"**Run to the turn vs NFL get-off (get-off is an NFL game measure used only as an outcome, never as a predictor):** among {go['n'][MAIN_LABEL]} players with {MIN_RUSHES}+ pass rushes "
               f"the run to the turn has Spearman rho = {tm['rho']:+.2f} ({strength(tm['rho'])}, p = {tm['p']:.3f}, R² = {tm['r2']:.2f}); positive = slower run, slower (longer) get-off. "
               f"After controlling for the 40 it is {p40['partial_rho']:+.2f} (p = {p40['p']:.3f}, n = {int(p40['n'])}, vs {p40['rho_same_players']:+.2f} on those same players); after draft position {pdr['partial_rho']:+.2f} (p = {pdr['p']:.3f}). "
               f"Adding it to draft position changes weighted R² for get-off by {am['added_in_sample']:+.3f} in-sample and {am['added_loo']:+.3f} leave-one-out (coefficient {cm['coef']:+.3f} s per SD, p = {cm['p']:.3f}); "
               f"dropping one player at a time moves the leave-one-out gain between {gdrop['main_min']:+.3f} and {gdrop['main_max']:+.3f} ({gdrop['share_positive_main']:.0%} of {gdrop['n_fits']} fits above 0). "
               f"By stretch: {seg_txt}. Check, 2023-24 (n = {go['n'][CHECK_LABEL]}): rho = {tc['rho']:+.2f} (p = {tc['p']:.3f}), added leave-one-out R² {ac['added_loo']:+.3f}.")
    excl = "were excluded from player averages" if EXCLUDE_FAILED_REPS else "were kept but flagged"
    out.append(f"**Limits:** only {n_press} of {n_press_pop} pressure-population players have a usable run-and-club rep (the others ran the LB drill list), pressure rate is a noisy stat, "
               f"2025 has only one NFL season, and this is correlation, not causation. {n_flag} rep(s) failed the 12-20 yd course check and {excl}. "
               f"Models with one Combine variable on a sample this size can look good or bad by chance; the leave-one-out numbers are the ones to trust, and no p-value here is corrected for the many comparisons made.")
    return out


def write_results(ctx):
    """WHAT: assemble notes/run_and_club_results.md from the computed tables. WHY: one reproducible record."""
    L = []
    add = L.append
    add("# Run-and-Club Drill: Results\n")
    add("*Generated by `src/run_and_club/analysis.py`. Numbers are rounded; do not edit by hand.*\n")
    add("## Definitions used\n")
    add(f"- Drill: `{DRILL}`. A rep starts at the first frame faster than {START_SPEED:g} yd/s and ends at the last such frame. Distances are measured along the drill direction (start point to the farthest point), only up to the apex (the U-turn). Times at 5 and 10 yd are interpolated between 10 Hz frames.")
    add(f"- Burst = 0 to {BURST_END:g} yd (`t_burst`). **Club-move phase = {BURST_END:g} to {CLUB_END:g} yd (`t_club`)**. `t_to_turn` = start to apex. z-scores (`_z`) are within draft class, among the {ctx['n_role_drill']} role-population players with the drill.")
    add(f"- Success = pressure rate above the average of the pressure population **and** at least {MIN_RUSHES} regular-season pass rushes. "
        f"**Average pressure rate = {ctx['avg_pr']:.4f}** (simple unweighted mean of {ctx['n_press_pop']} players with {MIN_RUSHES}+ rushes). "
        f"{ctx['n_success']} of the {ctx['n_press']} pressure-population players with the drill are successes.")
    add(f"- Mid-round = rounds {MID_ROUNDS[0]}-{MID_ROUNDS[-1]}. Round groups: Early = 1-2, Mid = 3-5, Late = 6-7, Undrafted = no pick.")
    add(f"- Pressure samples: **main = all three classes 2023-2025 (n = {ctx['n_press']})**; check = 2023-2024 (n = {ctx['n_check']}); 2025 alone (n = {ctx['n_2025']}) is reported separately and flagged as a small sample. "
        f"2025 has only one NFL season, so its pressure rates rest on fewer rushes (median pass rushes on pass plays: {ctx['med_rush_2025']:.0f} for 2025 vs {ctx['med_rush_older']:.0f} for 2023-24).")
    add(f"- A rep whose course to the apex is outside {COURSE_RANGE[0]:g}-{COURSE_RANGE[1]:g} yd is "
        f"{'excluded from player averages and class z-scores' if EXCLUDE_FAILED_REPS else 'kept but flagged'} (`EXCLUDE_FAILED_REPS = {EXCLUDE_FAILED_REPS}`); see the check list below.")
    add(f"- Draft position = log(pick); undrafted players get log({ctx['last_pick'] + 1:.0f}) plus a separate undrafted yes/no flag. Models are weighted by pass rushes on pass plays.\n")
    add("## Who is in and who is out\n")
    add(ctx["dropped_md"] + "\n")
    add("## Course and return-leg check by draft class (all tracked reps)\n")
    add(md_table(ctx["year_check"].reset_index().rename(columns={"draft_year": "class"}), 2, {"class": 0}) + "\n")
    add("`course_to_apex` should be about 16 yd in every class; the 2025 return leg is about twice as long, which is why everything is measured only up to the apex.\n")
    if PROBLEMS:
        add("**Checks that failed:**\n")
        for p in PROBLEMS:
            add(f"- {p}")
        add("")
    add("## Step 2: Is the club phase hidden?\n")
    hd = ctx["hidden"]
    n_cone = int(hd[(hd["feature"] == "t_club") & (hd["compared_with"] == "three_cone")]["n"].iloc[0])
    n_shut = int(hd[(hd["feature"] == "t_club") & (hd["compared_with"] == "short_shuttle")]["n"].iloc[0])
    add(f"Role-population players with the drill (n = {ctx['n_role_drill']}); each row uses the players who have both measures, so n differs by row. "
        f"Three-cone ({n_cone} players) and short-shuttle ({n_shut} players) times exist for far fewer players than the 40. "
        f"rho = Spearman; R² = simple linear. Positive rho = slower on both. Positive rho for `log_pick` = slower club phase goes with later picks. No p-value here is corrected for the many comparisons.\n")
    add(md_table(ctx["hidden"], 3, {"n": 0}) + "\n")
    add("Undrafted (yes/no) vs drafted:\n")
    add(md_table(ctx["undrafted_tbl"], 3, {"n_undrafted": 0, "n_drafted": 0}) + "\n")
    add("## Step 3: Does the club phase predict NFL pressure? (weighted linear models)\n")
    add("Outcome: pressure rate, weighted by pass rushes. A = log pick + undrafted + class dummies; B = A + `t_club_z`; C = `t_club_z` only. Leave-one-out R² below 0 means worse than predicting the average. "
        "**Main = all three classes; check = 2023-24; 2025 alone is a small sample (one NFL season).**\n")
    add(md_table(ctx["models"], 3, {"n": 0, "predictors": 0}) + "\n")
    add("R² added by the club phase (B minus A):\n")
    add(md_table(ctx["added"], 3, {"n": 0}) + "\n")
    for label, c in ctx["coefs"].items():
        flag = f" **Small sample (n < {SMALL_N}).**" if c["n"] < SMALL_N else ""
        add(f"- **{label}**, coefficient on `t_club_z` = {c['coef']:+.4f} (SE {c['se']:.4f}, 95% CI {c['ci_low']:+.4f} to {c['ci_high']:+.4f}, p = {c['p']:.3f}, n = {c['n']}): {explain_coef(c)}.{flag}")
    add("\n(Standard errors assume the rush-count weights are inverse variances; treat the p-values as rough.)\n")
    add("## Step 3b: How robust is the club-phase result?\n")
    add("Same comparison (B minus A) with other ways of scoring and cleaning the club phase. 'failed rep' = the one rep outside the 12-20 yd course check. "
        "The percentile rank is not affected by extreme values. LOO = leave-one-out. main = all classes; check = 2023-24.\n")
    add(md_table(ctx["variants"], 3) + "\n")
    ds = ctx["drop_summary"]
    add(f"Dropping one pressure-population player at a time ({ds['n_fits']} refits): added LOO R² ranges from {ds['main_min']:+.3f} to {ds['main_max']:+.3f} (main, all classes) "
        f"and {ds['check_min']:+.3f} to {ds['check_max']:+.3f} (check, 2023-24). Players whose removal lowers the main gain the most:\n")
    add(md_table(ctx["drops"].head(5)[["dropped", "main_added_loo", "check_added_loo", "main_coef", "main_p"]], 3) + "\n")
    add("## Step 4: Non-linear check (within-class quartiles of `t_club`)\n")
    add(md_table(ctx["q_tbl"], 3, {"players_with_drill": 0, "players_in_pressure_pop": 0, "mean_t_club_sec": 2}) + "\n")
    add(f"Pattern: {ctx['q_pattern']}.\n")
    add("## Step 5: Mid-round picks (rounds 3-5), sorted by `t_club`\n")
    add(md_table(ctx["mid_tbl"], 3, {"draft_year": 0, "draft_round": 0, "pick": 0, "forty": 2, "t_club_sec": 2, "t_club_z": 2, "rushes": 0}) + "\n")
    hv = ctx["halves"]
    add(f"Fastest vs slowest half of `t_club_z` among the {hv['n_mid_total']} mid-rounders with {MIN_RUSHES}+ rushes (the middle player is left out when the count is odd): "
        f"fastest half {hv['fast_success']}/{hv['n_each']} successes, slowest half {hv['slow_success']}/{hv['n_each']} (Fisher exact p = {hv['fisher_p']:.2f}). "
        f"**Small sample (n < {SMALL_N} per half).**\n")
    add(f"### Undrafted players with the drill ({len(ctx['und_tbl'])} players; {small_flag(len(ctx['und_tbl'])) or 'not a small sample'})\n")
    add(md_table(ctx["und_tbl"].drop(columns=["draft_round", "pick"]), 3, {"draft_year": 0, "forty": 2, "t_club_sec": 2, "t_club_z": 2, "rushes": 0}) + "\n")
    add(f"### Role-population players who never reached {MIN_RUSHES} pass rushes\n")
    add(md_table(ctx["never_tbl"], 3, {"draft_year": 0, "draft_round": 0, "pick": 0, "rushes": 0, "t_club_z": 2}) + "\n")
    go = ctx["getoff"]
    add("## Run to the turn vs NFL get-off\n")
    add("**Get-off is an NFL game measure (`player_get_off` in `player_play.csv`, summarized as each player's median over his regular-season pass-play rushes). "
        "It is used here only as an outcome and is never a model input** (the model code asserts this). Lower = quicker, so a positive correlation with the run to the turn "
        "means a slower run goes with a slower (longer) get-off.\n")
    hits = go["dictionary_hits"]
    add("Kaggle data dictionary definition of `player_get_off`: "
        + (f"files that may contain it were found in the project ({', '.join(hits)}); read them before describing what the number measures."
           if hits else "**not found in the project** (the script searched every file name for 'dictionary', 'codebook' and 'data_dict'), so this report does not say what the number measures beyond "
                        "that it is a time in seconds taken from the NFL game data. Check the competition's data dictionary before explaining it in the write-up.") + "\n")
    add(f"Players: those with {MIN_RUSHES}+ pass rushes who have the drill and a median get-off. **Main = all three classes (n = {go['n'][MAIN_LABEL]}); check = 2023-24 (n = {go['n'][CHECK_LABEL]}).** "
        "z-scores are within draft class. 'Run to the turn' = start to the U-turn (`t_to_turn_z`).\n")
    add("### Association, and the stretches of the run separately\n")
    add(md_table(go["segments"], 3, {"n": 0}) + "\n")
    add("### After controlling for the 40 and for draft position\n")
    add("Partial Spearman (rank-residual method) for `t_to_turn_z` vs median get-off. `rho_same_players` is the plain rho on exactly the players used, so the before/after comparison is like for like. "
        "Draft position = log pick plus the undrafted flag. The 40 is missing for some players, so n is smaller in that row.\n")
    add(md_table(go["partial"], 3, {"n": 0}) + "\n")
    add("### Draft-only vs draft + run to the turn (weighted by pass rushes)\n")
    add("A = log pick + undrafted + class dummies; B = A + `t_to_turn_z`; C = `t_to_turn_z` only. Outcome: median get-off in seconds. Leave-one-out R² below 0 means worse than predicting the average.\n")
    add(md_table(go["models"], 3, {"n": 0, "predictors": 0}) + "\n")
    add("R² added by the run to the turn (B minus A):\n")
    add(md_table(go["added"], 3, {"n": 0}) + "\n")
    for label, c in go["coefs"].items():
        add(f"- **{label}**, coefficient on `t_to_turn_z` = {c['coef']:+.4f} s (SE {c['se']:.4f}, 95% CI {c['ci_low']:+.4f} to {c['ci_high']:+.4f}, p = {c['p']:.3f}, n = {c['n']}): {explain_coef_getoff(c)}.")
    gd = go["drop_summary"]
    add(f"\nDropping one player at a time ({gd['n_fits']} refits): added LOO R² ranges from {gd['main_min']:+.3f} to {gd['main_max']:+.3f} (main) and {gd['check_min']:+.3f} to {gd['check_max']:+.3f} (check). "
        "Players whose removal lowers the main gain the most:\n")
    add(md_table(go["drops"].head(5)[["dropped", "main_added_loo", "check_added_loo", "main_coef", "main_p"]], 3) + "\n")
    add("Figure: `figs/run_and_club/05_turn_vs_getoff.png`.\n")
    add("## Findings (plain English)\n")
    for b in ctx["findings"]:
        add(f"- {b}")
    add("\n## Figures\n")
    for f, cap in [("01_drill_phases.png", "Drill paths and phases; return leg by class."),
                   ("02_club_vs_forty.png", "Club-phase time vs 40-yard time."),
                   ("03_club_vs_pressure.png", "Club-phase z vs NFL pressure rate, all three classes (2025 shown as triangles)."),
                   ("04_r2_added.png", "R² of draft-only vs draft + club: main (all classes) and check (2023-24)."),
                   ("05_turn_vs_getoff.png", "Run-to-the-turn z vs NFL median get-off, all three classes.")]:
        add(f"- `figs/run_and_club/{f}`: {cap}")
    RESULTS_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 10. MAIN
# ---------------------------------------------------------------------------
def main():
    base, last_pick = load_population()

    section("STEP 1: drill phases from Combine tracking")
    reps, paths = build_rep_table()
    print(f"  measured {len(reps)} reps from {reps['nfl_id'].nunique()} players "
          f"({int((reps['nfl_id'].value_counts() > 1).sum())} player(s) with more than one rep)")
    year_check = reps.groupby("draft_year").agg(n_reps=("event_id", "size"),
                                                 median_course_to_apex=("course_to_apex", "median"),
                                                 median_return_leg=("return_leg", "median"),
                                                 median_t_club=("t_club", "median"))
    print("\n  Median course_to_apex and return_leg by draft year (all tracked reps):")
    print(year_check.round(2).to_string())
    feat = build_player_features(reps, base)
    print(f"\n  saved {FEATURES_OUT} ({len(feat)} role-population players with the drill)")

    # Merge features into the population table; a missing drill rep means NaN features.
    df = base.merge(feat.drop(columns=["name", "draft_year"]), on="nfl_id", how="left", validate="one_to_one")
    has_drill = df["n_attempts"].notna()
    # 10 yd -> U-turn stretch of the run (what is left of the run to the turn after burst and club), z-scored within class like the others.
    df["t_after_club"] = df["t_to_turn"] - df["t_burst"] - df["t_club"]
    df["t_after_club_z"] = df.groupby("draft_year")["t_after_club"].transform(lambda v: (v - v.mean()) / v.std(ddof=1))
    press_pop = df[df["in_pressure_analysis"]]
    avg_pr = float(press_pop["pressure_rate"].mean())
    assert press_pop["rushes"].min() >= MIN_RUSHES, "pressure population contains a player under the rush minimum"
    df["success"] = (df["rushes"] >= MIN_RUSHES) & (df["pressure_rate"] > avg_pr)
    press = df[df["in_pressure_analysis"] & has_drill].copy()
    print(f"\n  AVERAGE PRESSURE RATE (simple mean, {len(press_pop)} players with {MIN_RUSHES}+ rushes) = {avg_pr:.4f}")

    dropped = df[~has_drill][["nfl_id", "name", "draft_year", "drill_group", "in_pressure_analysis", "in_role_analysis"]].copy()
    dropped["reason"] = np.select(
        [dropped["nfl_id"].isin(set(reps["nfl_id"])), dropped["drill_group"] == "LB"],
        ["only rep failed the 12-20 yd course check and was excluded", "LB-group drill list: no RUN_AND_CLUB_DRILL rep"],
        default="no RUN_AND_CLUB_DRILL rep (unexpected)")
    dropped["population"] = np.where(dropped["in_pressure_analysis"], "pressure + role", "role only")
    print(f"\n  Players without a run-and-club rep: {len(dropped)} (pressure population: {int(dropped['in_pressure_analysis'].sum())}; "
          f"role population: {len(dropped)})")
    print(dropped[["name", "draft_year", "population", "reason"]].to_string(index=False))
    print(f"  pressure population with the drill: {len(press)} of {len(press_pop)}; role population with the drill: {int(has_drill.sum())} of {len(df)}")
    print(f"  successes among the {len(press)}: {int(press['success'].sum())}")
    role_drill = df[has_drill].copy()

    section("STEP 2: is the club phase hidden? (role population with the drill)")
    hidden, undrafted_tbl = step2_hidden(role_drill)
    print(hidden.round(3).to_string(index=False))
    print(undrafted_tbl.round(3).to_string(index=False))

    section("STEP 3: does the club phase predict pressure? (weighted linear models; main = all classes, check = 2023-24)")
    models, added, coefs = step3_models(press, datasets=DATASETS_PRESSURE)
    print(models.round(3).to_string(index=False))
    print(added.round(3).to_string(index=False))
    for label, c in coefs.items():
        print(f"\n  {label}: coefficient on t_club_z = {c['coef']:+.4f} "
              f"(95% CI {c['ci_low']:+.4f} to {c['ci_high']:+.4f}, p = {c['p']:.3f}, n = {c['n']}{', SMALL SAMPLE' if c['n'] < SMALL_N else ''})\n    -> {explain_coef(c)}")

    section("STEP 3b: robustness of the club-phase result")
    variants, drops, drop_summary = step3b_robustness(press, reps, base)
    print(variants.round(3).to_string(index=False))
    print(f"\n  drop-one-player fits: main (all classes) added LOO R2 from {drop_summary['main_min']:+.3f} to {drop_summary['main_max']:+.3f}; "
          f"{drop_summary['share_positive_main']:.0%} of {drop_summary['n_fits']} fits above 0; check (2023-24) from {drop_summary['check_min']:+.3f} to {drop_summary['check_max']:+.3f}")
    print(drops.head(5).round(3).to_string(index=False))

    section("STEP 4: non-linear check (within-class quartiles of t_club)")
    q_tbl, q_pattern, role_q = step4_quartiles(df, set(press["nfl_id"]))
    print(q_tbl.round(3).to_string(index=False))
    print(f"  pattern: {q_pattern}")

    section("STEP 5: mid-round focus (rounds 3-5) and undrafted players")
    mid_tbl, und_tbl, halves = step5_mid_round(df, set(press["nfl_id"]))
    print(mid_tbl.round(3).to_string(index=False))
    print(f"\n  Fastest vs slowest half of t_club_z among {halves['n_mid_total']} mid-rounders with {MIN_RUSHES}+ rushes: "
          f"{halves['fast_success']}/{halves['n_each']} vs {halves['slow_success']}/{halves['n_each']} successes "
          f"(Fisher p = {halves['fisher_p']:.2f}); small sample")
    print("\n  Undrafted players with the drill:")
    print(und_tbl.round(3).to_string(index=False))
    never = df[df["rushes"] < MIN_RUSHES].copy()
    never = never.assign(t_club_z=never["t_club_z"])[["name", "draft_year", "draft_round", "draft_pick", "rushes", "t_club_z"]] \
        .rename(columns={"draft_pick": "pick"}).sort_values(["draft_year", "name"]).reset_index(drop=True)
    print(f"\n  Role-population players who never reached {MIN_RUSHES} pass rushes: {len(never)}")

    section("STEP 5b: run to the turn vs NFL get-off (get-off = NFL game measure, used only as an outcome)")
    g = df[has_drill & (df["rushes"] >= MIN_RUSHES)].copy()
    n_missing_go = int(g["median_get_off"].isna().sum())
    check(n_missing_go == 0, f"{n_missing_go} player(s) with {MIN_RUSHES}+ rushes and the drill have no median get-off (left out of the get-off section)")
    g = g[g["median_get_off"].notna()].reset_index(drop=True)
    print(f"  players with {MIN_RUSHES}+ pass rushes, the drill and a median get-off: {len(g)} "
          f"(same players as the pressure sample: {set(g['nfl_id']) == set(press['nfl_id'])})")
    getoff = step_getoff(g)
    print(f"  n: {getoff['n']}")
    print(getoff["segments"].round(3).to_string(index=False))
    print(getoff["partial"].round(3).to_string(index=False))
    print(getoff["models"].round(3).to_string(index=False))
    print(getoff["added"].round(3).to_string(index=False))
    for label, c in getoff["coefs"].items():
        print(f"\n  {label}: coefficient on t_to_turn_z = {c['coef']:+.4f} s (95% CI {c['ci_low']:+.4f} to {c['ci_high']:+.4f}, p = {c['p']:.3f}, n = {c['n']})\n    -> {explain_coef_getoff(c)}")
    gd = getoff["drop_summary"]
    print(f"\n  drop-one-player fits ({gd['n_fits']}): main added LOO R2 from {gd['main_min']:+.3f} to {gd['main_max']:+.3f} "
          f"({gd['share_positive_main']:.0%} above 0); check from {gd['check_min']:+.3f} to {gd['check_max']:+.3f}")
    print(getoff["drops"].head(5).round(3).to_string(index=False))
    print(f"  data dictionary files found in the project: {getoff['dictionary_hits'] or 'none (definition of player_get_off not found)'}")

    section("STEP 6: charts")
    fig1_phases(paths, reps, year_check)
    fig2_club_vs_forty(df, hidden)
    fig3_club_vs_pressure(press.reset_index(drop=True), avg_pr)
    fig4_r2_added(models, added)
    seg_main = getoff["segments"][getoff["segments"]["dataset"] == MAIN_LABEL].iloc[0]  # first row = run to the turn
    fig5_turn_vs_getoff(g, seg_main, getoff["partial"][getoff["partial"]["dataset"] == MAIN_LABEL])
    print(f"  wrote 5 figures to {FIG_DIR}/")

    section("STEP 7: results file")
    n_flag = int((~reps["course_ok"]).sum())
    findings = build_findings({
        "hidden": hidden, "undrafted_tbl": undrafted_tbl, "added": added, "coefs": coefs, "q_pattern": q_pattern,
        "q_tbl": q_tbl, "halves": halves, "n_press": len(press), "n_press_pop": len(press_pop), "n_flag": n_flag,
        "variants": variants, "drop_summary": drop_summary, "getoff": getoff})
    dropped_md = ("Players with no usable run-and-club rep (the reason is in the last column):\n\n"
                  + md_table(dropped[["name", "draft_year", "population", "reason"]], 3, {"draft_year": 0})
                  + f"\n\nPressure population with the drill: **{len(press)} of {len(press_pop)}**. Role population with the drill: **{int(has_drill.sum())} of {len(df)}**.")
    write_results({
        "n_role_drill": int(has_drill.sum()), "n_press_pop": len(press_pop), "n_press": len(press), "avg_pr": avg_pr,
        "n_success": int(press["success"].sum()), "last_pick": last_pick, "dropped_md": dropped_md,
        "n_check": int(press["draft_year"].isin(CHECK_YEARS).sum()), "n_2025": int((press["draft_year"] == 2025).sum()),
        "med_rush_2025": float(press.loc[press["draft_year"] == 2025, "rush_weight"].median()),
        "med_rush_older": float(press.loc[press["draft_year"].isin(CHECK_YEARS), "rush_weight"].median()),
        "getoff": getoff,
        "year_check": year_check, "hidden": hidden, "undrafted_tbl": undrafted_tbl, "models": models, "added": added,
        "coefs": coefs, "variants": variants, "drops": drops, "drop_summary": drop_summary,
        "q_tbl": q_tbl, "q_pattern": q_pattern, "mid_tbl": mid_tbl, "und_tbl": und_tbl, "halves": halves,
        "never_tbl": never, "findings": findings,
    })
    print(f"  wrote {RESULTS_MD}")
    print(f"\n  {len(PROBLEMS)} sanity check(s) failed (listed above and in the results file)." if PROBLEMS
          else "\n  All sanity checks passed.")
    print("\nFINDINGS")
    for b in findings:
        print(" -", b.replace("**", ""))


if __name__ == "__main__":
    main()
