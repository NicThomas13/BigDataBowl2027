"""
Added test (AFTER the first translation results): contact_kept = lowest speed after 0.5 s / top speed, median per player.
Run after translation_charts.py (it rewrites the results file): tests club phase vs contact_kept and contact_kept vs pressure_rate.
"""
import matplotlib

matplotlib.use("Agg")  # write image files only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import drill_to_game as dg

rc = dg.rc  # tested helpers from the run-and-club script
RESULTS, MARKER = "notes/translation_results.md", "## Added test"
PAIRS = [("1 club phase vs contact_kept", "t_club_z", "contact_kept"), ("2 contact_kept vs pressure_rate", "contact_kept", "pressure_rate")]


def contact_kept_by_player():
    """WHAT: median of (lowest speed after 0.5 s / top speed) over each player's qualifying rushes. WHY: how much speed he holds when a blocker is likely on him."""
    rushes = pd.read_csv("data_out/rush_moves.csv")
    unblocked = rushes["pressure"] & rushes["unblocked_pressure"].eq(True)
    good = rushes[(rushes["window_seconds"] >= dg.MIN_SECONDS) & ~unblocked].copy()  # same fair windows as the other tests
    good["contact_kept"] = good["slowdown"] / good["max_speed"]
    return good.groupby("nfl_id")["contact_kept"].median()


def run_pairs(players):
    """WHAT: n, Spearman rho, p and R-squared for both pairs, plain and controlling for the forty. WHY: same reporting as the planned tests."""
    rows = []
    for label, x, y in PAIRS:
        plain, controlled = rc.association(players, x, y), rc.partial_spearman(players, x, y, ["forty"])
        rows.append({"test": label, "n": plain["n"], "rho": plain["rho"], "p": plain["p"], "R2": plain["r2"], "n_forty": controlled["n"],
                     "rho_forty": controlled["partial_rho"], "p_forty": controlled["p"], "R2_forty": controlled["partial_rho"] ** 2})
    return pd.DataFrame(rows)


def scatter(players, row):
    """WHAT: club phase vs contact_kept, mid-round and undrafted players labeled. WHY: shows who sits where for test 1."""
    d = players.dropna(subset=["t_club_z", "contact_kept"])
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.scatter(d["t_club_z"], d["contact_kept"], s=70, color="#1b6ca8", edgecolor="white", alpha=0.85)
    ax.set_xlabel("club-phase time vs class average (z-score; right = slower)")
    ax.set_ylabel("contact_kept (lowest speed after 0.5 s / top speed, median)")
    ax.set_title(f"Club phase vs speed kept under contact: rho {row['rho']:+.2f}, p {row['p']:.2f}, n {int(row['n'])}; "
                 f"controlling for the forty rho {row['rho_forty']:+.2f} (n {int(row['n_forty'])})", fontsize=10.5)
    fig.tight_layout()
    lab = d[d["round_group"].isin(["Mid", "Undrafted"])]
    rc.place_labels(ax, lab["t_club_z"], lab["contact_kept"], [n.split()[-1] for n in lab["name"]], [70] * len(lab), d["t_club_z"], d["contact_kept"], [70] * len(d))
    fig.savefig("figs/translation/03_club_vs_contact.png", dpi=150)
    plt.close(fig)


def robustness(players, label, x, y):
    """WHAT: weighted models with and without the feature (all classes, 2023-24, 2025) plus drop-one-player fits, for one link. WHY: does it survive controls, a class split and losing any one player?"""
    d = players.dropna(subset=[x, y, "log_pick"]).copy()
    d["rush_weight"] = d["n_qualifying"]  # weight = qualifying rushes behind each median
    rc.OUTCOME_COLUMNS.discard(x)  # contact_kept is an outcome in link 1 but a predictor in link 2, so the model code's outcome guard is switched per link
    rc.OUTCOME_COLUMNS.add(y)
    models, added, _ = rc.step3_models(d, y, x, "feature", rc.DATASETS_PRESSURE)
    rows = []
    for name, years in rc.DATASETS_PRESSURE:
        part = d[d["draft_year"].isin(years)]
        drops = rc.drop_one_fits(part, y, x, "feature", [(name, years)])  # sorted, so the first rows are the players whose removal lowers the gain most
        gain, link = added[added["dataset"] == name].iloc[0], rc.association(part, x, y)
        lowest = ", ".join(f"{who} ({v:+.3f})" for who, v in zip(drops["dropped"][:3], drops["main_added_loo"][:3]))
        rows.append({"link": label, "dataset": name, "n": link["n"], "rho": link["rho"], "p": link["p"], "added_in_sample": gain["added_in_sample"],
                     "added_adjusted": gain["added_adjusted"], "added_loo": gain["added_loo"], "drop_min": drops["main_added_loo"].min(),
                     "drop_max": drops["main_added_loo"].max(), "three_lowest_when_dropped": lowest})
    return models.assign(link=label), pd.DataFrame(rows)


def q_values(tests):
    """WHAT: Benjamini-Hochberg q across all 20 tests of the translation work (16 planned, plain and controlling for the forty, plus the 4 here). WHY: an honest count of how many looks were taken."""
    old = pd.read_csv("data_out/translation_tests.csv")
    rows = [(t, "plain", p) for t, p in zip(old["test"], old["p"])] + [(t, "controlling for forty", p) for t, p in zip(old["test"], old["p_forty"])]
    for _, t in tests.iterrows():
        rows += [("added: " + t["test"], "plain", t["p"]), ("added: " + t["test"], "controlling for forty", t["p_forty"])]
    table = pd.DataFrame(rows, columns=["test", "kind", "p"])
    table["q"] = dg.benjamini_hochberg(table["p"])
    return table


def robustness_text(models, summary, q):
    """WHAT: the markdown for the robustness block and the q-values. WHY: keeps write_section short."""
    shown = models[["link", "dataset", "model", "n", "predictors", "in_sample_r2", "adj_r2", "loo_r2", "note"]]
    passed = q[q["q"] < 0.10]
    notes = []
    for link, part in summary.groupby("link", sort=False):
        fits = models[(models["link"] == link) & (models["dataset"] == rc.MAIN_LABEL)].set_index("model")
        a, b, ref = (fits.loc[m, "loo_r2"] for m in ("A: draft only", "B: draft + feature", "Reference: mean only"))
        main = part.iloc[0]  # the all-classes row
        same = (np.sign(part["rho"]) == np.sign(main["rho"])).all()
        by_subset = "; ".join(f"{r['dataset']} rho {r['rho']:+.2f} (p {r['p']:.3f}, n {int(r['n'])})" for _, r in part.iterrows())
        notes.append(f"- {link}: {by_subset}. {'Same direction in every subset' if same else 'Direction DIFFERS between subsets'}. "
                     f"All classes, out of sample: mean only {ref:+.3f}, draft only {a:+.3f}, draft + feature {b:+.3f}, so adding the feature {'helps' if b > a else 'does NOT help'} ({b - a:+.3f}). "
                     f"Drop-one range of that gain {main['drop_min']:+.3f} to {main['drop_max']:+.3f}: {'it turns negative when one player is removed' if main['drop_min'] < 0 else 'it stays positive'} (lowest: {main['three_lowest_when_dropped']}).")
    return ["### Robustness (also run after the first results)\n",
            "Weighted by qualifying rushes. A = log pick + undrafted flag + class dummies; B = A + the feature. Leave-one-out R2 below the mean-only row is worse than guessing the average. "
            "The 2025-only fits have no undrafted player (that flag is left out) and only about 11 players: a check, not a result.\n",
            rc.md_table(shown, 3, {"n": 0, "predictors": 0}) + "\n",
            "Gain from adding the feature (B minus A), the Spearman link in each subset, and the drop-one-player range of the leave-one-out gain:\n",
            rc.md_table(summary, 3, {"n": 0}) + "\n", "\n".join(notes) + "\n",
            "### q-values across all 20 tests\n",
            f"Benjamini-Hochberg across the 16 planned tests (8 plain, 8 controlling for the forty) and the 4 here: **{len(passed)} of {len(q)} tests have q < 0.10**"
            + (": " + "; ".join(f"{r['test']} ({r['kind']})" for _, r in passed.iterrows()) if len(passed) else "") + ". q for the 4 added tests:\n",
            rc.md_table(q[q["test"].str.startswith("added")], 3) + "\n"]


def write_section(tests, models, summary, q):
    """WHAT: add (or replace) the 'Added test' section at the end of the results file. WHY: the added test must be visibly separate from the planned ones."""
    text = open(RESULTS, encoding="utf-8").read().split(MARKER)[0].rstrip() + "\n\n"
    notes = []
    for _, t in tests.iterrows():
        verdict = "a suggestive link (p < 0.05, uncorrected)" if t["p"] < 0.05 else "no clear link"
        notes.append(f"- {t['test']}: rho {t['rho']:+.2f} (p {t['p']:.3f}, n {int(t['n'])}, R2 {t['R2']:.3f}) is {verdict}; controlling for the forty rho {t['rho_forty']:+.2f} (p {t['p_forty']:.3f}, n {int(t['n_forty'])}).")
    text += (f"{MARKER}: contact_kept (added after the first results)\n\n"
             "**This test was added after the first translation results were seen, so it is exploratory and not part of the planned pairs.** Its p-values are not part of the earlier "
             "Benjamini-Hochberg q-values and are uncorrected; counting it, 20 tests have now been run (16 planned + 4 here).\n\n"
             f"contact_kept = lowest speed after 0.5 s divided by top speed in the window, taken per rush on windows of {dg.MIN_SECONDS} s or more (unblocked pressures out), then the median per player. "
             "A low value means he slowed a lot, which can be a blocker (or just arriving at the quarterback). It cannot see hands or blockers.\n\n"
             + rc.md_table(tests, 3, {"n": 0, "n_forty": 0}) + "\n\n" + "\n".join(notes) + "\n\n"
             + "\n".join(robustness_text(models, summary, q)) + "\nFigure: `figs/translation/03_club_vs_contact.png`.\n")
    open(RESULTS, "w", encoding="utf-8").write(text)


def main():
    players = pd.read_csv("data_out/translation_players.csv").merge(contact_kept_by_player().rename("contact_kept"), on="nfl_id", how="left")
    tests = run_pairs(players)
    print(tests.round(3).to_string(index=False))
    scatter(players, tests.iloc[0])
    results = [robustness(players, label, x, y) for label, x, y in PAIRS]
    models, summary = pd.concat([r[0] for r in results]), pd.concat([r[1] for r in results], ignore_index=True)
    q = q_values(tests)
    print(summary.round(3).to_string(index=False))
    print(q.round(3).to_string(index=False))
    write_section(tests, models, summary, q)
    print(f"contact_kept median {players['contact_kept'].median():.2f} (range {players['contact_kept'].min():.2f}-{players['contact_kept'].max():.2f}); added section to {RESULTS}")


if __name__ == "__main__":
    main()
