"""
Drill animator: replay one player's NFL Combine drill rep (10 Hz tracking) as a GIF.

Same idea as the Big Data Bowl play animations, but for a single Combine rep:
a player dot moves over a field background (raw view) and/or over a grid where every
rep of the drill has been aligned to the same start/heading (normalized view).

Run from the project root, for example:
    python src/drill_animator.py --player "Will Anderson" --drill PASS_RUSH_DRILL --view both
    python src/drill_animator.py --player "Will Anderson" --all-drills
"""

import argparse
import difflib
import functools
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: we only write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

# ---------------------------------------------------------------------------
# 0. SETTINGS (everything you might want to change lives here)
# ---------------------------------------------------------------------------
# --- rep trimming -----------------------------------------------------------
START_SPEED = 1.0          # yd/s: a frame with speed above this counts as "moving"
PAD_SEC = 0.3              # keep this much standing time before the first / after the last moving frame
FPS = 10                   # tracking is 10 Hz, so 10 fps plays back in real time
SLOW_FACTOR = 0.5          # --slow plays at this fraction of real time
FRAME_DT = 0.1             # seconds between tracking frames
DT_TOL = 0.01              # allowed deviation (s) from FRAME_DT before we call a frame gap an error
DL_DRILL_TYPE = "SKILL_DRILLS_DL"
# Some edge players (OLB-labeled) did their drills in the LB group instead. When a player has reps of
# the same drill name under several drill types, or no DL reps at all, we use the first type present here.
DRILL_TYPE_PREFERENCE = (DL_DRILL_TYPE, "SKILL_DRILLS_LB")

# --- normalization ----------------------------------------------------------
# ANCHOR_DIST: the rotation uses the direction from the start to the first frame at least this many yards
# away. WHY: the first few 0.1 s steps are tiny (a fraction of a yard) and dominated by tracking noise and
# body sway; waiting until the player is 2 yd out lets the real direction of travel decide the rotation.
ANCHOR_DIST = 2.0
MIN_REP_FRAMES = 6         # a trimmed rep needs at least this many frames to draw a path
MIRROR = True              # mirror reps so they all finish on the same side (see normalize_rep)
FINISH_SIDE = 1            # +1 = every rep finishes on the + (right) side after mirroring, -1 = left
DIR_CHECK_MIN_SPEED = 1.0  # yd/s: only check heading on frames at least this fast (slower = noisy heading)
DIR_TOL_DEG = 15.0         # transformed dir must match the position-derived heading within this
DIR_MIN_FRACTION = 0.85    # ...on at least this fraction of the checked frames (median must be within tol)
TRANSFORM_ATOL = 1e-6      # float tolerance for "the transform changed nothing it shouldn't"

# --- drawing ----------------------------------------------------------------
TRAIL_SEC = 1.0            # length of the fading trail behind the player
END_HOLD_FRAMES = 10       # extra frames holding the last pose so the GIF doesn't snap back instantly
PLAYER_RADIUS = 0.8        # yards (the circle is drawn in field units so it scales with the zoom)
ARROW_LEN_YD = 1.4         # length of the direction arrow (yards), starting at the circle edge
ARROW_MIN_SPEED = 0.3      # hide the arrow below this speed: dir is meaningless while standing still
RAW_PAD_YD = 5.0           # padding around the rep in the raw view
NORM_PAD_YD = 2.0          # padding around the rep/ghosts in the normalized view
MIN_WINDOW_YD = 12.0       # never zoom in tighter than this (yards across)
GHOST_PCT = (1, 99)        # ghost paths set the normalized window using these percentiles (ignores outliers)
DOT_EVERY_SEC = 0.5        # time markers on the static PNG
LABEL_EVERY_SEC = 1.0      # ...but only label every 1 s so the numbers don't crowd each other
# Drill group = which Combine drill list the player was in. Shown in titles, and used to keep ghosts comparable.
GROUP_LABELS = {"SKILL_DRILLS_DL": "DL", "SKILL_DRILLS_LB": "LB"}
# Ghost colors used only with --compare-groups (one color per drill group, so the two layouts can be told apart).
GROUP_COLORS = {"SKILL_DRILLS_DL": "#7b2cbf", "SKILL_DRILLS_LB": "#00b7c3"}
COMPARE_GHOST_ALPHA = 0.35
GIF_DPI = 80
PNG_DPI = 150
FIG_H = 8.0
FIG_W_PER_PANEL = 6.2
STYLE = {
    "raw": dict(ghost="#d9d9d9", ghost_alpha=0.25, path="white", trail="#ffd400", arrow="#ffd400",
                player="#c8102e", text="white"),
    "normalized": dict(ghost="gray", ghost_alpha=0.15, path="black", trail="#ff7f0e", arrow="black",
                       player="#1f4e9c", text="black"),
}
FIELD_COLOR, ENDZONE_COLOR, OUT_COLOR = "#2e7d32", "#1b5e20", "#14451a"
VIEW_TITLES = {
    "raw": "raw field coordinates",
    "normalized": f"normalized (rotated to the first {ANCHOR_DIST:g} yd, "
                  f"mirrored to finish {'right' if FINISH_SIDE > 0 else 'left'})",
}
SPEED_CMAP = "turbo"       # colormap for the static speed-colored path
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}  # ignored when building initials

# --- field geometry (NFL field coordinates: x along the length incl. end zones, y across) ---
FIELD_LEN, FIELD_WID, ENDZONE = 120.0, 160 / 3, 10.0
HASH_Y = (70.75 / 3, FIELD_WID - 70.75 / 3)  # hash marks are 70'9" from each sideline

# Run from the project root regardless of where Python was launched, so "data/..." resolves.
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
OUT_DIR = Path("figs/drills")


# ---------------------------------------------------------------------------
# 1. LOADING
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def load_tracking():
    """Read Combine tracking once (it is ~80 MB) and keep only what we use.

    WHY: only PLAYER rows are animated (other drills contain BALL rows); we sort by
    (event_id, time) so frame order is guaranteed. `dis` is deliberately NOT loaded: in this
    data it is not a per-frame distance in yards, so distance is computed from x/y instead.
    """
    cols = ["event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt",
            "x", "y", "s", "a", "dir"]
    df = pd.read_csv("data/combine_tracking.csv", usecols=cols, parse_dates=["time"])
    df = df[df["entity_type"] == "PLAYER"]
    return df.sort_values(["event_id", "time"]).reset_index(drop=True)


@functools.lru_cache(maxsize=1)
def load_players():
    """Player names for matching the --player argument (display_name -> nfl_id)."""
    return pd.read_csv("data/players.csv", usecols=["nfl_id", "display_name", "nfl_position", "draft_year"])


# ---------------------------------------------------------------------------
# 2. FINDING THE REP
# ---------------------------------------------------------------------------
def resolve_player(player_name, tracking, players, nfl_id=None, drill_name=None):
    """Turn a name into one (nfl_id, canonical name). Raises a clear ValueError if it can't.

    WHY the care: display names are not unique in players.csv, and typos are common, so we
    only accept a match that actually has tracking (for the requested drill, when given).
    """
    if nfl_id is not None:
        row = players[players["nfl_id"] == nfl_id]
        if row.empty:
            raise ValueError(f"nfl_id {nfl_id} not found in players.csv")
        return int(nfl_id), row["display_name"].iloc[0]

    pool = tracking
    if drill_name:
        pool = pool[pool["drill_name"].str.upper() == drill_name.strip().upper()]
        if pool.empty:  # a typo'd drill is a different problem from a typo'd name, so say so
            known = ", ".join(sorted(tracking["drill_name"].unique()))
            raise ValueError(f"Unknown drill '{drill_name}'. Drills in the data: {known}")
    named = players[players["display_name"].str.strip().str.lower() == player_name.strip().lower()]
    match = named[named["nfl_id"].isin(pool["nfl_id"].unique())]

    if match.empty:
        if named["nfl_id"].isin(tracking["nfl_id"].unique()).any():
            have = sorted(tracking.loc[tracking["nfl_id"].isin(named["nfl_id"]), "drill_name"].unique())
            raise ValueError(f"'{player_name}' has no reps of '{drill_name}'. Drills on file: {', '.join(have)}")
        with_tracking = players[players["nfl_id"].isin(tracking["nfl_id"].unique())]
        close = difflib.get_close_matches(player_name, with_tracking["display_name"].tolist(), n=5, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(f"No player named '{player_name}' with Combine tracking.{hint}")
    if match["nfl_id"].nunique() > 1:
        opts = "; ".join(f"nfl_id {r.nfl_id} ({r.nfl_position}, drafted {r.draft_year})" for r in match.itertuples())
        raise ValueError(f"'{player_name}' matches several players: {opts}. Re-run with --nfl-id.")
    return int(match["nfl_id"].iloc[0]), match["display_name"].iloc[0]


def build_rep(ev):
    """Turn one event's raw rows into a clean per-frame table (frame, t, x, y, s, a, dir).

    WHAT: the data has no frame_id, so we sort by time and number the rows. WHY the asserts:
    everything downstream (speed, distance, 0.5 s burst, 1 s trail) assumes one player and
    evenly spaced 0.1 s frames; if that were false the animation would silently lie.
    """
    assert ev["nfl_id"].nunique() == 1, f"event {ev['event_id'].iloc[0]} has more than one player"
    assert ev["attempt"].nunique() == 1 and ev["drill_name"].nunique() == 1, "event mixes attempts/drills"
    ev = ev.sort_values("time")
    t = (ev["time"] - ev["time"].iloc[0]).dt.total_seconds().to_numpy()
    assert np.all(np.abs(np.diff(t) - FRAME_DT) <= DT_TOL), f"uneven frame spacing in event {ev['event_id'].iloc[0]}"
    return pd.DataFrame({
        "frame": np.arange(len(ev)), "t": t,
        "x": ev["x"].to_numpy(), "y": ev["y"].to_numpy(), "s": ev["s"].to_numpy(),
        "a": ev["a"].to_numpy(), "dir": ev["dir"].to_numpy(),
    })


def trim_rep(rep):
    """Cut the standing time before/after the rep and restart the clock at 0.

    WHAT: start = first frame with speed > START_SPEED minus PAD_SEC; end = last such frame
    plus PAD_SEC. WHY: recordings include several seconds of standing around, which would make
    the GIF mostly empty and would pollute the start position used for normalization.
    """
    moving = np.flatnonzero(rep["s"].to_numpy() > START_SPEED)
    assert moving.size > 0, "no frame exceeds START_SPEED; cannot find the rep"
    pad = int(round(PAD_SEC / FRAME_DT))
    i0 = max(moving[0] - pad, 0)
    i1 = min(moving[-1] + pad, len(rep) - 1)
    out = rep.iloc[i0:i1 + 1].copy().reset_index(drop=True)
    out["t"] = out["t"] - out["t"].iloc[0]
    assert len(out) >= MIN_REP_FRAMES, "trimmed rep has too few frames left"
    return out


def list_attempts(groups, selected_event=None):
    """Print every attempt for this player+drill and return {event_id: max speed}."""
    rows = []
    for eid, ev in groups.items():
        rep = build_rep(ev)
        tr = trim_rep(rep)
        rows.append((int(ev["attempt"].iloc[0]), eid, len(rep), rep["s"].max(), tr["t"].iloc[-1]))
    rows.sort()
    print("Available attempts (attempt | frames | max speed yd/s | trimmed length s | event_id):")
    for att, eid, n, mx, dur in rows:
        star = "*" if eid == selected_event else " "
        print(f" {star} {att:>3} | {n:>4} | {mx:5.2f} | {dur:5.1f} | {eid}")
    return {eid: mx for _, eid, _, mx, _ in rows}


# ---------------------------------------------------------------------------
# 3. COORDINATE TRANSFORMS (the part to understand)
# ---------------------------------------------------------------------------
def angdiff(a, b):
    """Smallest absolute difference between two angles in degrees (359 vs 1 -> 2, not 358)."""
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def dir_errors(x, y, d, s):
    """How far each frame's `dir` is from the heading implied by the positions.

    `dir` convention (verified on this data): 0 deg = +y, increasing clockwise, so 90 deg = +x
    and the unit vector for heading h is (sin h, cos h). The heading from positions is
    atan2(dx, dy) using the step INTO each frame (that is the one that matches `s` and `dir`).
    Frames that are too slow (heading is noise) or have no previous frame are NaN.
    """
    dx = np.diff(x, prepend=np.nan)
    dy = np.diff(y, prepend=np.nan)
    heading = np.degrees(np.arctan2(dx, dy)) % 360.0
    err = angdiff(heading, d)
    err[~((s > DIR_CHECK_MIN_SPEED) & np.isfinite(heading))] = np.nan
    return err


def normalize_rep(rep):
    """Put a trimmed rep into a common frame so reps of the same drill can be compared.

    Steps (each one also has to be applied to `dir`, or arrows would point the wrong way):
      1. TRANSLATE: subtract the start position -> start is (0, 0). Does not change dir.
      2. ROTATE: find the anchor = the first frame at least ANCHOR_DIST yards from the start, and
         turn the picture so the straight line start -> anchor points up (+y). If that heading is
         beta (degrees clockwise from +y), rotating the picture counter-clockwise by beta takes it
         to 0, so every heading drops by beta: dir' = (dir - beta) mod 360.
         WHY an anchor 2 yd out and not a fixed time: early steps are tiny and noisy, so a far-enough
         point gives the real direction of travel.
      3. MIRROR: after rotating, "lateral" is x. If the rep ENDS on the wrong side (sign of the last
         frame's x differs from FINISH_SIDE), flip x -> -x. A mirror reverses left/right, so a heading
         h (vector (sin h, cos h)) becomes -h: dir' = (360 - dir) mod 360.
         WHY: the same drill is run bending either way; mirroring makes every rep finish on the same
         side so their shapes can be overlaid. It is decided from where the rep ends (its bend), not
         from the start, so it is unaffected by start-up noise. Rotation comes first so that
         "lateral" means sideways relative to the direction the player actually left in.
    Distances, speeds, accelerations and times are untouched: rotation and mirroring preserve
    lengths, and translation only moves the origin.
    """
    x = rep["x"].to_numpy() - rep["x"].iloc[0]          # step 1
    y = rep["y"].to_numpy() - rep["y"].iloc[0]
    d = rep["dir"].to_numpy().copy()

    far = np.flatnonzero(np.hypot(x, y) >= ANCHOR_DIST)  # step 2
    assert far.size > 0, f"rep never gets {ANCHOR_DIST} yd from its start; lower ANCHOR_DIST"
    anchor = far[0]
    ax_, ay_ = x[anchor], y[anchor]
    beta = float(np.degrees(np.arctan2(ax_, ay_)) % 360.0)  # heading to the anchor, clockwise from +y
    th = np.radians(beta)
    # Counter-clockwise rotation by beta: (ax, ay) -> (0, distance), i.e. straight up.
    xr = x * np.cos(th) - y * np.sin(th)
    yr = x * np.sin(th) + y * np.cos(th)
    dr = (d - beta) % 360.0

    mirrored = bool(MIRROR and xr[-1] * FINISH_SIDE < 0)  # step 3
    if mirrored:
        xr = -xr
        dr = (360.0 - dr) % 360.0

    out = rep.copy()
    out["x"], out["y"], out["dir"] = xr, yr, dr
    return out, dict(mirrored=mirrored, beta=beta, anchor_t=float(rep["t"].iloc[anchor]),
                     x0=float(rep["x"].iloc[0]), y0=float(rep["y"].iloc[0]))


def verify_transform(raw, norm, strict):
    """Prove the transform kept positions and `dir` consistent with each other.

    (a) Step lengths are identical before/after (rotation+mirror+shift preserve distance).
    (b) The angular error between `dir` and the position-derived heading is the same frame by
        frame before/after, i.e. the transform moved both by exactly the same angle.
    (c) strict only (the rep being animated): after transforming, recomputing the heading from
        frame-to-frame dx/dy must match the new dir within DIR_TOL_DEG (median within the tolerance
        and at least DIR_MIN_FRACTION of fast frames within it). Raw data has a few noisy frames,
        so we do not demand 100%.
    """
    step_raw = np.hypot(np.diff(raw["x"]), np.diff(raw["y"]))
    step_norm = np.hypot(np.diff(norm["x"]), np.diff(norm["y"]))
    assert np.allclose(step_raw, step_norm, atol=TRANSFORM_ATOL), "transform changed distances"

    s = raw["s"].to_numpy()
    e_raw = dir_errors(raw["x"].to_numpy(), raw["y"].to_numpy(), raw["dir"].to_numpy(), s)
    e_norm = dir_errors(norm["x"].to_numpy(), norm["y"].to_numpy(), norm["dir"].to_numpy(), s)
    ok = np.isfinite(e_raw)
    assert np.array_equal(ok, np.isfinite(e_norm)), "heading availability changed"
    assert np.allclose(e_raw[ok], e_norm[ok], atol=TRANSFORM_ATOL), "dir and positions were transformed differently"

    if strict:
        assert ok.sum() > 0, "no fast frames to check dir against"
        assert np.median(e_norm[ok]) <= DIR_TOL_DEG, "normalized dir disagrees with movement heading (median)"
        frac = float((e_norm[ok] <= DIR_TOL_DEG).mean())
        assert frac >= DIR_MIN_FRACTION, f"only {frac:.0%} of fast frames match normalized dir within {DIR_TOL_DEG} deg"
        return frac
    return None


# ---------------------------------------------------------------------------
# 4. DRAWING HELPERS
# ---------------------------------------------------------------------------
def get_initials(name):
    """'First Last' -> 'FL' (suffixes like Jr. skipped): the data has no jersey numbers."""
    tokens = [t for t in name.split() if t.strip(".").lower() not in NAME_SUFFIXES]
    return (tokens[0][0] + (tokens[-1][0] if len(tokens) > 1 else "")).upper()


def slugify(text):
    """Filename-safe version of a name."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def draw_field(ax, xlim, ylim):
    """Football-field background in raw field coordinates (yards).

    WHAT: green turf, darker end zones, white yard lines every 5 yards, hash ticks every yard,
    sidelines. WHY: gives the raw view real-world context. Yard numbers are pinned to the bottom
    of the visible window (the real numbers sit near the sidelines and would be off-screen when
    zoomed in on a drill).
    """
    ax.set_facecolor(OUT_COLOR)
    ax.add_patch(Rectangle((0, 0), FIELD_LEN, FIELD_WID, color=FIELD_COLOR, zorder=0))
    ax.add_patch(Rectangle((0, 0), ENDZONE, FIELD_WID, color=ENDZONE_COLOR, zorder=0))
    ax.add_patch(Rectangle((FIELD_LEN - ENDZONE, 0), ENDZONE, FIELD_WID, color=ENDZONE_COLOR, zorder=0))
    for xl in np.arange(ENDZONE, FIELD_LEN - ENDZONE + 1, 5):
        if xlim[0] <= xl <= xlim[1]:
            ax.axvline(xl, color="white", lw=1.6 if xl % 10 == 0 else 0.8, alpha=0.8, zorder=1)
    for yl in (0, FIELD_WID):
        ax.axhline(yl, color="white", lw=2.5, zorder=1)
    ticks = [[(xv, hy - 0.3), (xv, hy + 0.3)]
             for xv in np.arange(np.ceil(xlim[0]), np.floor(xlim[1]) + 1) for hy in HASH_Y]
    ax.add_collection(LineCollection(ticks, colors="white", linewidths=0.8, alpha=0.7, zorder=1))
    for xl in np.arange(20, 101, 10):  # 10-yard lines with numbers (goal lines are at x = 10 and 110)
        if xlim[0] <= xl <= xlim[1]:
            ax.text(xl, ylim[0] + 0.03 * (ylim[1] - ylim[0]), str(int(min(xl - 10, 110 - xl))),
                    color="white", ha="center", va="bottom", fontsize=10, fontweight="bold", alpha=0.85, zorder=1)
    ax.set_xlabel("field x (yd)")
    ax.set_ylabel("field y (yd)")


def draw_grid(ax):
    """Plain white grid for the normalized view (no field: after rotating, field lines are meaningless)."""
    ax.set_facecolor("white")
    ax.grid(True, color="#dddddd", lw=0.8)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.plot([0], [0], marker="s", color="black", ms=5, zorder=2)  # the start of every rep
    ax.set_xlabel("lateral (yd): every rep mirrored to finish on the + side")
    ax.set_ylabel(f"along the first {ANCHOR_DIST:g} yd of travel (yd)")  # follows ANCHOR_DIST so it can't contradict the setting


def window(points_x, points_y, pad):
    """Square-ish padded bounding box; never tighter than MIN_WINDOW_YD."""
    x0, x1, y0, y1 = np.min(points_x), np.max(points_x), np.min(points_y), np.max(points_y)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = max((x1 - x0) / 2 + pad, MIN_WINDOW_YD / 2), max((y1 - y0) / 2 + pad, MIN_WINDOW_YD / 2)
    return (cx - hx, cx + hx), (cy - hy, cy + hy)


def make_panel_data(view, rep_raw, rep_norm, ghost_groups):
    """Everything one field panel needs: coordinates, headings, ghost paths, and axis limits.

    ghost_groups is a list of dicts (label, color, alpha, raw, norm): one entry normally, one per drill
    group with --compare-groups. Keeping them separate lets each group be drawn in its own color.
    """
    if view == "raw":
        xs, ys, ds = rep_raw["x"].to_numpy(), rep_raw["y"].to_numpy(), rep_raw["dir"].to_numpy()
        ghosts = [(g["label"], g["color"] or STYLE["raw"]["ghost"], g["alpha"] or STYLE["raw"]["ghost_alpha"], g["raw"])
                  for g in ghost_groups]
        xlim, ylim = window(xs, ys, RAW_PAD_YD)
    else:
        xs, ys, ds = rep_norm["x"].to_numpy(), rep_norm["y"].to_numpy(), rep_norm["dir"].to_numpy()
        ghosts = [(g["label"], g["color"] or STYLE["normalized"]["ghost"],
                   g["alpha"] or STYLE["normalized"]["ghost_alpha"], g["norm"]) for g in ghost_groups]
        # The window covers the rep plus the bulk of ALL ghost groups so the drill's shape is visible.
        every = [p for _, _, _, segs in ghosts for p in segs]
        gx = np.concatenate([p[:, 0] for p in every]) if every else xs
        gy = np.concatenate([p[:, 1] for p in every]) if every else ys
        allx = np.r_[xs, np.percentile(gx, GHOST_PCT)]
        ally = np.r_[ys, np.percentile(gy, GHOST_PCT)]
        xlim, ylim = window(allx, ally, NORM_PAD_YD)
    return dict(view=view, xs=xs, ys=ys, ds=ds, ghosts=ghosts, xlim=xlim, ylim=ylim)


def add_ghosts(ax, data):
    """Draw the ghost paths (one faint LineCollection per drill group) and, if there are several groups, a legend.

    WHY separate collections: with --compare-groups each group gets its own color so you can see whether
    the DL and LB versions of a drill have the same layout.
    """
    handles = []
    for label, color, alpha, segs in data["ghosts"]:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=0.8, alpha=alpha, zorder=2))
        handles.append(Line2D([0], [0], color=color, lw=2, label=f"{label} ({len(segs)} reps)"))
    if len(handles) > 1:
        ax.legend(handles=handles, loc="upper right", fontsize=7, title="ghost reps by group", title_fontsize=7)


class Panel:
    """One field axes with its moving artists (path so far, trail, player circle, arrow)."""

    def __init__(self, ax, data, initials):
        self.ax, self.d = ax, data
        st = STYLE[data["view"]]
        self.st = st
        ax.set_aspect("equal", adjustable="box")
        # Background first so its limits don't override ours.
        if data["view"] == "raw":
            draw_field(ax, data["xlim"], data["ylim"])
        else:
            draw_grid(ax)
        ax.set_xlim(*data["xlim"])
        ax.set_ylim(*data["ylim"])
        ax.set_title(VIEW_TITLES[data["view"]], fontsize=10)

        # Ghosts: every other rep of this drill group, very faint, so the drill's layout shows through.
        add_ghosts(ax, data)
        # Faint path run so far (grows with the animation).
        (self.path,) = ax.plot([], [], color=st["path"], alpha=0.35, lw=1.5, zorder=3)
        # Fading trail of the last TRAIL_SEC seconds.
        self.trail = LineCollection([], linewidths=3.5, zorder=4)
        ax.add_collection(self.trail)
        # Direction arrow, player circle and initials.
        self.arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=14, lw=2.2,
                                     color=st["arrow"], zorder=5)
        ax.add_patch(self.arrow)
        self.circle = Circle((0, 0), PLAYER_RADIUS, facecolor=st["player"], edgecolor="white", lw=1.5, zorder=6)
        ax.add_patch(self.circle)
        self.label = ax.text(0, 0, initials, color="white", ha="center", va="center",
                             fontsize=8, fontweight="bold", zorder=7)
        self.trail_frames = int(round(TRAIL_SEC / FRAME_DT))

    def update(self, i):
        """Move everything to frame i."""
        xs, ys, ds = self.d["xs"], self.d["ys"], self.d["ds"]
        self.path.set_data(xs[:i + 1], ys[:i + 1])
        lo = max(0, i - self.trail_frames)
        pts = np.c_[xs[lo:i + 1], ys[lo:i + 1]]
        if len(pts) >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            alphas = np.linspace(0.05, 0.9, len(segs))  # oldest segment faint, newest strong
            self.trail.set_segments(segs)
            self.trail.set_color([to_rgba(self.st["trail"], a) for a in alphas])
        else:
            self.trail.set_segments([])
        self.circle.center = (xs[i], ys[i])
        self.label.set_position((xs[i], ys[i]))
        h = np.radians(ds[i])
        u = np.array([np.sin(h), np.cos(h)])  # unit vector for a clockwise-from-+y heading
        base = np.array([xs[i], ys[i]]) + u * PLAYER_RADIUS
        self.arrow.set_positions(tuple(base), tuple(base + u * ARROW_LEN_YD))


def view_list(view):
    return ["raw", "normalized"] if view == "both" else [view]


# ---------------------------------------------------------------------------
# 5. OUTPUTS: GIF + STATIC PNG
# ---------------------------------------------------------------------------
def save_gif(path, panels_data, rep, info_prefix, initials, fps):
    """Build the figure (info panel, field panel(s), speed plot) and write the GIF."""
    views = [p["view"] for p in panels_data]
    fig = plt.figure(figsize=(FIG_W_PER_PANEL * len(views), FIG_H), dpi=GIF_DPI)
    gs = fig.add_gridspec(3, len(views), height_ratios=[0.5, 5, 1.6], left=0.07, right=0.98,
                          top=0.98, bottom=0.07, hspace=0.3, wspace=0.2)
    ax_info = fig.add_subplot(gs[0, :])
    ax_info.axis("off")
    panels = [Panel(fig.add_subplot(gs[1, k]), pd_, initials) for k, pd_ in enumerate(panels_data)]
    ax_s = fig.add_subplot(gs[2, :])

    t, s, a = rep["t"].to_numpy(), rep["s"].to_numpy(), rep["a"].to_numpy()
    n = len(rep)
    # Distance covered so far = running sum of frame-to-frame step lengths from the raw positions.
    dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(rep["x"]), np.diff(rep["y"])))]
    max_so_far = np.maximum.accumulate(s)

    # Speed-vs-time subplot: faint full curve, solid curve so far, moving marker + vertical line.
    ax_s.plot(t, s, color="#bbbbbb", lw=1.5)
    ax_s.axhline(START_SPEED, color="gray", ls=":", lw=1)
    (s_line,) = ax_s.plot([], [], color="#1f77b4", lw=2)
    (s_dot,) = ax_s.plot([], [], "o", color="#d62728")
    v_line = ax_s.axvline(0, color="#d62728", lw=1)
    ax_s.set_xlim(0, t[-1])
    ax_s.set_ylim(0, s.max() * 1.15)
    ax_s.set_xlabel("time since start of rep (s)")
    ax_s.set_ylabel("speed (yd/s)")
    ax_s.grid(True, alpha=0.3)

    info = ax_info.text(0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=9,
                        bbox=dict(boxstyle="round", facecolor="#f4f4f4", edgecolor="#999999"))

    def update(frame):
        i = min(frame, n - 1)  # frames past the end hold the last pose
        for p in panels:
            p.update(i)
        s_line.set_data(t[:i + 1], s[:i + 1])
        s_dot.set_data([t[i]], [s[i]])
        v_line.set_xdata([t[i], t[i]])
        info.set_text(f"{info_prefix}\n"
                      f"t = {t[i]:4.1f} s   speed = {s[i]:4.1f} yd/s   accel = {a[i]:4.1f} yd/s\u00b2 (magnitude)   "
                      f"max speed so far = {max_so_far[i]:4.1f} yd/s   distance = {dist[i]:5.1f} yd")

    anim = animation.FuncAnimation(fig, update, frames=n + END_HOLD_FRAMES, interval=1000 / fps, blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)


def save_static(path, panels_data, rep, title, initials):
    """Static PNG: full path colored by speed, with a dot (and time label) every DOT_EVERY_SEC."""
    views = [p["view"] for p in panels_data]
    fig, axes = plt.subplots(1, len(views), figsize=(FIG_W_PER_PANEL * len(views), 6.5), squeeze=False)
    axes = axes[0]
    s = rep["s"].to_numpy()
    norm = plt.Normalize(0, s.max())
    step = int(round(DOT_EVERY_SEC / FRAME_DT))
    label_step = int(round(LABEL_EVERY_SEC / FRAME_DT))
    lc = None
    for ax, data in zip(axes, panels_data):
        ax.set_aspect("equal", adjustable="box")
        if data["view"] == "raw":
            draw_field(ax, data["xlim"], data["ylim"])
        else:
            draw_grid(ax)
        ax.set_xlim(*data["xlim"])
        ax.set_ylim(*data["ylim"])
        ax.set_title(VIEW_TITLES[data["view"]], fontsize=10)
        st = STYLE[data["view"]]
        add_ghosts(ax, data)
        pts = np.c_[data["xs"], data["ys"]]
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=SPEED_CMAP, norm=norm, linewidths=3.5, zorder=4)
        lc.set_array(s[1:])  # each segment takes the speed of the frame it arrives at
        ax.add_collection(lc)
        idx = np.arange(0, len(pts), step)
        ax.scatter(pts[idx, 0], pts[idx, 1], s=22, color="black", edgecolor="white", zorder=5)
        # Time labels only every LABEL_EVERY_SEC (dots stay every DOT_EVERY_SEC) so the numbers don't crowd;
        # t = 0 is skipped because the "start" label already marks it.
        for k in idx:
            if k % label_step == 0 and k > 0:
                ax.annotate(f"{rep['t'].iloc[k]:.0f} s", pts[k], xytext=(4, 4), textcoords="offset points",
                            fontsize=8, color=st["text"], zorder=6)
        ax.annotate(initials + " start", pts[0], xytext=(-6, -14), textcoords="offset points",
                    fontsize=8, color=st["text"], fontweight="bold", zorder=6)
    fig.colorbar(lc, ax=list(axes), label="speed (yd/s)", shrink=0.8)
    fig.suptitle(f"{title}  (dots every {DOT_EVERY_SEC:g} s, labels every {LABEL_EVERY_SEC:g} s)", fontsize=10)
    fig.savefig(path, dpi=PNG_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. MAIN FUNCTION
# ---------------------------------------------------------------------------
def build_ghosts(reps_df, exclude_event=None):
    """Trim + normalize every rep in reps_df (except exclude_event) so it can be drawn as a ghost path.

    Returns (raw_paths, norm_paths, n_skipped, n_mirrored). WHY the try/except: a rep that is too
    short or never gets ANCHOR_DIST from its start can't be normalized; it is dropped from the ghosts only.
    The same normalize_rep (rotate to the anchor, mirror to finish on FINISH_SIDE) is applied to every
    ghost as to the shown rep, so all paths live in one comparable frame.
    """
    chk = reps_df.groupby("event_id")[["nfl_id", "attempt"]].nunique()
    assert (chk == 1).all().all(), "an event holds more than one player or attempt"
    raw, norm, skipped, mirrored = [], [], 0, 0
    for eid, ev in reps_df.groupby("event_id", sort=False):
        if eid == exclude_event:
            continue
        try:
            g_raw = trim_rep(build_rep(ev))
            g_norm, tf = normalize_rep(g_raw)
            verify_transform(g_raw, g_norm, strict=False)
        except AssertionError:
            skipped += 1
            continue
        raw.append(g_raw[["x", "y"]].to_numpy())
        norm.append(g_norm[["x", "y"]].to_numpy())
        mirrored += tf["mirrored"]
    return raw, norm, skipped, mirrored


def animate_rep(player_name, drill_name, attempt=None, view="normalized", out=None, slow=False, nfl_id=None,
                compare_groups=False):
    """Animate one rep. Returns {'gif': path, 'png': path, 'event_id': ..., 'attempt': ...}.

    attempt=None -> the attempt with the highest max speed. out=None -> figs/drills/<player>_<drill>_<attempt>_<view>.gif
    compare_groups=True -> ghosts for this drill from EVERY drill group (DL and LB), in two colors.
    """
    assert view in ("raw", "normalized", "both"), "view must be raw, normalized or both"
    tracking, players = load_tracking(), load_players()

    # --- 1. select the rep ---------------------------------------------------
    pid, name = resolve_player(player_name, tracking, players, nfl_id=nfl_id, drill_name=drill_name)
    mine = tracking[(tracking["nfl_id"] == pid) & (tracking["drill_name"].str.upper() == drill_name.strip().upper())]
    if mine.empty:
        have = sorted(tracking.loc[tracking["nfl_id"] == pid, "drill_name"].unique())
        raise ValueError(f"{name} has no reps of '{drill_name}'. Drills on file: {', '.join(have)}")
    drill = mine["drill_name"].iloc[0]
    # PASS_RUSH_DRILL, SHORT_ZONE_BREAKS etc. exist under both the DL and LB drill types; prefer DL.
    # Ghosts use the same drill type as the rep: LB and DL versions of a drill can have different layouts.
    dtypes = list(mine["drill_type"].unique())
    dtype = next((d for d in DRILL_TYPE_PREFERENCE if d in dtypes), dtypes[0])
    mine = mine[mine["drill_type"] == dtype]

    groups = dict(tuple(mine.groupby("event_id", sort=False)))
    print(f"\n{name} - {drill} ({dtype}): {len(groups)} rep(s)")
    max_speeds = list_attempts(groups)
    by_attempt = {int(ev["attempt"].iloc[0]): eid for eid, ev in groups.items()}
    if attempt is None:
        event_id = max(max_speeds, key=max_speeds.get)  # fastest rep
        attempt = int(groups[event_id]["attempt"].iloc[0])
        print(f"No attempt given -> using attempt {attempt} (highest max speed).")
    elif attempt in by_attempt:
        event_id = by_attempt[attempt]
    else:
        raise ValueError(f"attempt {attempt} not found; choose from {sorted(by_attempt)}")

    # --- 2. build + trim the chosen rep, then normalize ----------------------------
    rep_raw = trim_rep(build_rep(groups[event_id]))
    rep_norm, tf = normalize_rep(rep_raw)
    frac = verify_transform(rep_raw, rep_norm, strict=True)
    print(f"Trimmed to {len(rep_raw)} frames ({rep_raw['t'].iloc[-1]:.1f} s). Normalization: start=({tf['x0']:.1f}, "
          f"{tf['y0']:.1f}), rotation={tf['beta']:.0f} deg (anchor {ANCHOR_DIST:g} yd out at t={tf['anchor_t']:.1f} s), "
          f"mirrored={tf['mirrored']}. "
          f"dir check: {frac:.0%} of fast frames within {DIR_TOL_DEG:g} deg of the movement heading.")

    # --- 3. ghosts: every OTHER rep of this drill, with the same trim + transform ----------
    # WHY by drill group: DL and LB versions of a drill can be laid out differently, so by default only
    # reps from the shown rep's own group are drawn. --compare-groups draws every group in its own color.
    group = GROUP_LABELS.get(dtype, dtype.replace("SKILL_DRILLS_", ""))
    types_for_ghosts = [dtype]
    if compare_groups:
        present = set(tracking.loc[tracking["drill_name"] == drill, "drill_type"])
        types_for_ghosts = [t for t in DRILL_TYPE_PREFERENCE if t in present]
        if len(types_for_ghosts) < 2:
            print(f"Note: {drill} exists in only one drill group; nothing to compare.")
    ghost_groups = []
    n_reps, n_mirrored = 1, int(tf["mirrored"])  # the shown rep counts toward the mirror tally
    for gt in types_for_ghosts:
        subset = tracking[(tracking["drill_type"] == gt) & (tracking["drill_name"] == drill)]
        g_raw, g_norm, skipped, g_mir = build_ghosts(subset, exclude_event=event_id)
        label = GROUP_LABELS.get(gt, gt)
        ghost_groups.append(dict(label=label, raw=g_raw, norm=g_norm,
                                 color=GROUP_COLORS.get(gt) if len(types_for_ghosts) > 1 else None,
                                 alpha=COMPARE_GHOST_ALPHA if len(types_for_ghosts) > 1 else None))
        n_reps += len(g_raw)
        n_mirrored += g_mir
        print(f"Ghost paths ({label}): {len(g_raw)} other reps of this drill ({skipped} skipped), "
              f"{g_mir} of them mirrored.")
    print(f"Mirrored {n_mirrored} of {n_reps} reps in total (shown rep + ghosts) so all finish on the "
          f"{'+' if FINISH_SIDE > 0 else '-'} side.")

    # --- 4. output paths -----------------------------------------------------------------
    stem = f"{slugify(name)}_{drill}_{attempt}_{view}" + ("_compare" if compare_groups else "")
    gif_path = Path(out) if out else OUT_DIR / f"{stem}.gif"
    png_path = gif_path.with_suffix(".png")
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    # --- 5. render -----------------------------------------------------------------------
    panels_data = [make_panel_data(v, rep_raw, rep_norm, ghost_groups) for v in view_list(view)]
    initials = get_initials(name)
    # Drill group (DL / LB) goes in the title and info box so it is clear which version of the drill is shown.
    prefix = f"{name}  |  group: {group}  |  {drill}  |  attempt {attempt}  |  view: {view}"
    fps = FPS * SLOW_FACTOR if slow else FPS
    save_gif(gif_path, panels_data, rep_raw, prefix, initials, fps)
    save_static(png_path, panels_data, rep_raw, prefix, initials)
    print(f"Saved {gif_path} ({fps:g} fps) and {png_path}")
    return dict(gif=gif_path, png=png_path, event_id=event_id, attempt=attempt)


# ---------------------------------------------------------------------------
# 7. COMMAND-LINE INTERFACE
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Animate a Combine drill rep from tracking data.")
    ap.add_argument("--player", required=True, help='player name, case-insensitive, e.g. "Will Anderson"')
    ap.add_argument("--drill", help="drill_name, e.g. PASS_RUSH_DRILL (not needed with --all-drills)")
    ap.add_argument("--attempt", type=int, help="attempt number (default: the attempt with the highest max speed)")
    ap.add_argument("--view", choices=["raw", "normalized", "both"], default="normalized")
    ap.add_argument("--out", help="output GIF path (default figs/drills/<player>_<drill>_<attempt>_<view>.gif)")
    ap.add_argument("--slow", action="store_true", help="half-speed playback")
    ap.add_argument("--all-drills", action="store_true", help="one GIF per DL drill for this player")
    ap.add_argument("--compare-groups", action="store_true",
                    help="draw ghosts for the drill from both the DL and LB groups, in two colors")
    ap.add_argument("--nfl-id", type=int, help="use when two players share a display name")
    args = ap.parse_args()

    try:
        if args.all_drills:
            if args.drill or args.out or args.attempt:
                ap.error("--all-drills cannot be combined with --drill, --attempt or --out")
            tracking, players = load_tracking(), load_players()
            pid, name = resolve_player(args.player, tracking, players, nfl_id=args.nfl_id)
            # One GIF per DL drill; if this player has no DL reps, fall back to the next type in the preference list.
            mine_all = tracking[tracking["nfl_id"] == pid]
            dtype = next((d for d in DRILL_TYPE_PREFERENCE if (mine_all["drill_type"] == d).any()), None)
            if dtype is None:
                raise ValueError(f"{name} has no reps in any of {', '.join(DRILL_TYPE_PREFERENCE)}")
            if dtype != DL_DRILL_TYPE:
                print(f"Note: {name} has no {DL_DRILL_TYPE} reps; using {dtype} drills instead.")
            drills = sorted(mine_all.loc[mine_all["drill_type"] == dtype, "drill_name"].unique())
            for d in drills:
                animate_rep(name, d, view=args.view, slow=args.slow, nfl_id=pid, compare_groups=args.compare_groups)
        else:
            if not args.drill:
                ap.error("--drill is required unless --all-drills is used")
            animate_rep(args.player, args.drill, attempt=args.attempt, view=args.view, out=args.out,
                        slow=args.slow, nfl_id=args.nfl_id, compare_groups=args.compare_groups)
    except ValueError as e:  # user-input problems get a clean message instead of a traceback
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
