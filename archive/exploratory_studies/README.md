# Exploratory studies 1-3 (archived)

These tested whether Combine tracking and traditional measurements explain who earns NFL snaps (Study 1: continuous snaps per season, plus a 100+ snaps/season yes/no role) and pass-rush pressure (Studies 2-3). They are kept as a record; the scripts read and write the old paths (`data_out/`, `notes/results/`, `figs/`) and need path edits to rerun.
- Draft pick dominated who plays: draft pick alone gave a role AUC of 0.84 (snaps R2 0.47), while tracking-only models were near chance (AUC 0.56, R2 below 0).
- Adding tracking to draft pick did not help (AUC 0.80 vs 0.84). No Study 2 correlation survived FDR correction (q < 0.10), and tracking-only pressure models did not beat the mean baseline (R2 -0.31 vs -0.11); only draft pick (R2 about 0.16) did.
- The one lead was run-and-club duration: it had the strongest association with get-off (rho 0.54, q = 0.109), was the only tracking feature with notable permutation importance, and was among the top correlates of snaps and pressure. It is a lead, not a confirmed result (it was inconsistent across draft years).
- This lead is why the project now focuses on the run-and-club drill (see `src/run_and_club/` and `notes/run_and_club.md`).
