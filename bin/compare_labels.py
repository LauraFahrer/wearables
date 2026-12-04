"""Compare label rules for attention lapses: how often each rule labels a trial as a lapse.

Usage:
    python bin/compare_labels.py --input <EXPORT_DIR> --output <OUTPUT_DIR>

Input (from preprocessing/export_to_files.m):
    trials.csv, meta.csv

Output:
    label_comparison.csv  one row per rule: share of lapse trials (overall and per group),
                          share expected by chance, number of children with fewer than
                          10 / no lapse trials
    label_comparison.png  plot of the same numbers

Chance comparison:
    Children make errors in about a third of all trials anyway, so some stretches with
    several errors occur by chance alone. To estimate how many, the order of the trials
    within each session is shuffled (--shuffles times) and the rule is applied again.
    Shuffling keeps each child's error rate but removes any clustering of errors over time.
    If a rule finds clearly more lapses in the real order than in the shuffled order,
    errors cluster in time, which is what we expect if attention fluctuates.

Uses the same lapse_label function as data_processing/version_1.py, so the numbers match the
labels in trial_table.tsv. Only describes the labels, no model is trained.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write the plot to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "data_processing"))
from version_1 import lapse_label          # same label definition as the pipeline

# Rules to compare: (rule, number of trials, minimum errors)
RULES = [
    ("count", 5, 2), ("count", 5, 3), ("count", 5, 4),
    ("consecutive", 5, 2), ("consecutive", 5, 3),
    ("count", 10, 5), ("count", 10, 6), ("consecutive", 10, 3),
]
PROPOSAL = ("count", 5, 3)                 # marked in the plot
MIN_LAPSES = 10                            # children with fewer lapse trials are hard to evaluate

GROUPS = ["Ctrl", "off-ADHD", "on-ADHD"]
GROUP_NAMES = {"Ctrl": "Controls", "off-ADHD": "ADHD off medication", "on-ADHD": "ADHD on medication"}
GROUP_COLORS = {"Ctrl": "#257de0", "off-ADHD": "#f47230", "on-ADHD": "#00b894"}


def rule_name(rule, n, k):
    if rule == "count":
        return f"≥{k} errors\nin {n} trials"
    return f"{k} in a row\nwithin {n}"


def lapse_share(sessions, n, k, rule):
    """Share of trials labelled as lapse, over all sessions (list of 0/1 error arrays)."""
    labels = np.concatenate([lapse_label(e, n, k, rule) for e in sessions])
    return np.nanmean(labels)


def chance_share(sessions, n, k, rule, shuffles, rng):
    """Lapse shares after shuffling the trial order within each session."""
    return np.array([lapse_share([rng.permutation(e) for e in sessions], n, k, rule)
                     for _ in range(shuffles)])


def compare(trials, shuffles, seed):
    """Statistics for every rule in RULES."""
    rng = np.random.default_rng(seed)
    sessions = [g["error"].values for _, g in trials.groupby("session")]
    rows = []
    for rule, n, k in RULES:
        label = trials.groupby("session")["error"].transform(
            lambda e: lapse_label(e.values, n, k, rule))
        d = trials.assign(label=label).dropna(subset=["label"])
        per_child = d.groupby("subject")["label"].sum()
        chance = chance_share(sessions, n, k, rule, shuffles, rng)
        row = dict(rule=rule, n_trials=n, min_errors=k, lapse_share=d.label.mean(),
                   chance_share=chance.mean(),
                   chance_low=np.percentile(chance, 2.5), chance_high=np.percentile(chance, 97.5))
        row["ratio_to_chance"] = row["lapse_share"] / row["chance_share"]
        for g in GROUPS:
            row[f"lapse_share_{g}"] = d[d.group == g].label.mean()
        row[f"children_below_{MIN_LAPSES}"] = int((per_child < MIN_LAPSES).sum())
        row["children_without_lapse"] = int((per_child == 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def plot(stats, path):
    names = [rule_name(r, n, k) for r, n, k in zip(stats.rule, stats.n_trials, stats.min_errors)]
    x = np.arange(len(stats))
    fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(11, 11), gridspec_kw={"height_ratios": [3, 2, 2]})

    # top: share of lapse trials per group
    width = 0.26
    for i, g in enumerate(GROUPS):
        top.bar(x + (i - 1) * width, stats[f"lapse_share_{g}"] * 100, width - 0.03,
                color=GROUP_COLORS[g], label=GROUP_NAMES[g], zorder=3)
    top.set_ylabel("Trials labelled as lapse (%)")
    top.set_title("Share of lapse trials per group, for each label rule", loc="left")
    top.legend(frameon=False, loc="upper right")
    is_proposal = ((stats.rule == PROPOSAL[0]) & (stats.n_trials == PROPOSAL[1])
                   & (stats.min_errors == PROPOSAL[2]))
    if is_proposal.any():
        i = int(np.flatnonzero(is_proposal)[0])
        height = max(stats.loc[i, f"lapse_share_{g}"] for g in GROUPS) * 100
        top.annotate("proposal", xy=(i, height + 2), ha="center", fontsize=9)

    # middle: real order vs. shuffled order (chance)
    width = 0.35
    middle.bar(x - width / 2, stats.lapse_share * 100, width - 0.03, color="#333333",
               label="real trial order", zorder=3)
    err = [(stats.chance_share - stats.chance_low) * 100, (stats.chance_high - stats.chance_share) * 100]
    middle.bar(x + width / 2, stats.chance_share * 100, width - 0.03, color="#bbbbbb",
               yerr=err, capsize=3, label="shuffled order (chance)", zorder=3)
    for xi, real, ratio in zip(x, stats.lapse_share * 100, stats.ratio_to_chance):
        middle.text(xi, real + 1.5, f"\u00d7{ratio:.2f}", ha="center", fontsize=9)
    middle.set_ylabel("Trials labelled as lapse (%)")
    middle.set_title("Real data vs. chance (all children); \u00d7 = real / chance", loc="left")
    middle.legend(frameon=False, loc="upper right")
    middle.set_ylim(0, (stats.lapse_share.max() * 100) + 10)

    # bottom: children with too few lapse trials
    below = stats[f"children_below_{MIN_LAPSES}"]
    bottom.bar(x, below, 0.5, color="#666666", zorder=3)
    for xi, v, z in zip(x, below, stats.children_without_lapse):
        bottom.text(xi, v + 0.6, f"{v}" + (f"  ({z} with none)" if z else ""), ha="center", fontsize=9)
    bottom.set_ylabel(f"Children (of {stats.attrs['n_children']})")
    bottom.set_title(f"Children with fewer than {MIN_LAPSES} lapse trials (hard to evaluate per child)", loc="left")
    bottom.set_ylim(0, below.max() + 6)

    for ax in (top, middle, bottom):
        ax.set_xticks(x, names)
        ax.grid(axis="y", color="#eeeeee", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with exported files")
    ap.add_argument("--output", required=True, help="folder for the table and the plot")
    ap.add_argument("--shuffles", type=int, default=200, help="number of shuffles for the chance level")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    trials = pd.read_csv(f"{a.input}/trials.csv")
    meta = pd.read_csv(f"{a.input}/meta.csv")[["session", "subject", "group"]]
    trials = trials.merge(meta, on="session").sort_values(["session", "Trial"])
    trials["error"] = (trials.Perform != 1).astype(int)        # wrong or no answer

    stats = compare(trials, a.shuffles, a.seed)
    stats.attrs["n_children"] = trials.subject.nunique()

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    stats.round(3).to_csv(out / "label_comparison.csv", index=False)
    plot(stats, out / "label_comparison.png")
    print(stats.round(3).to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
