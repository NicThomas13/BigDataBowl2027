"""
Export an Excel sheet: every player in the population audit and the Combine tracking drills they completed.

Run from the project root:  python src/export_population_drills.py
Needs: pandas + openpyxl.
"""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
OUT_PATH = "notes/population_drills.xlsx"

# WHAT: the players come from the audit table (already sorted by category, draft year, name).
# WHY: so this sheet always matches the population definition instead of re-deriving it.
audit = pd.read_csv("notes/population_audit.csv")
players = audit[["name", "nfl_id", "nfl_position", "draft_year", "category",
                 "in_role_analysis", "in_pressure_analysis", "missing_timed_drills"]].copy()
players = players.rename(columns={"missing_timed_drills": "combine_timed_drills_missing"})

# WHAT: count reps per player per drill. In the tracking data one rep = one event_id.
# WHY: "completed" = at least one recorded rep; the count shows how many attempts were tracked.
track = pd.read_csv("data/combine_tracking.csv", usecols=["nfl_id", "event_id", "drill_type", "drill_name"])
track = track[track["nfl_id"].isin(players["nfl_id"])]
reps = track.drop_duplicates("event_id").groupby(["nfl_id", "drill_name"]).size().unstack("drill_name")

# Same drill name can sit under two drill types (e.g. PASS_RUSH_DRILL is DL for some players, LB for others),
# so columns are by drill name and the drill types each player used are listed separately.
types = (track.drop_duplicates(["nfl_id", "drill_type"]).groupby("nfl_id")["drill_type"]
         .agg(lambda v: "; ".join(sorted(v))))

# Column order: timed drills first, then the rest alphabetically, so related drills sit together.
timed = [d for d in ["FORTY_YARD_DASH", "THREE_CONE_DRILL", "SHORT_SHUTTLE"] if d in reps.columns]
drill_cols = timed + sorted(c for c in reps.columns if c not in timed)

sheet = players.merge(reps[drill_cols].reset_index(), on="nfl_id", how="left")
sheet.insert(5, "drill_types_used", sheet["nfl_id"].map(types).fillna(""))
sheet.insert(6, "n_drills_completed", sheet[drill_cols].notna().sum(axis=1))
sheet[drill_cols] = sheet[drill_cols].astype("Int64")  # whole numbers; blank = drill not done

# Key sheet: how many population players did each drill, and under which drill type(s).
key = (track.drop_duplicates(["nfl_id", "drill_name", "drill_type"])
       .groupby("drill_name").agg(drill_types=("drill_type", lambda v: "; ".join(sorted(set(v)))),
                                  players=("nfl_id", "nunique"))
       .reindex(drill_cols).reset_index())

with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as xl:
    sheet.to_excel(xl, sheet_name="players", index=False)
    key.to_excel(xl, sheet_name="drill_key", index=False)
    for ws in xl.book.worksheets:
        ws.freeze_panes = "B2"  # keep header row and name column visible while scrolling
        for col in ws.columns:  # widen columns to fit their longest value (capped)
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(width + 2, 45)

print(f"Wrote {OUT_PATH}: {len(sheet)} players x {len(drill_cols)} drills")
print(sheet.groupby("category")["n_drills_completed"].agg(["count", "min", "max"]).to_string())
