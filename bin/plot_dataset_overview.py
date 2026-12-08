"""Overview plots of the dataset for the presentation: errors, practice effect, labels vs. chance.

Usage:
    python bin/plot_dataset_overview.py --input <EXPORT_DIR> --output <OUTPUT_DIR> [--shuffles 100]

Input (from bin/matlab_export.m):
    trials.csv, meta.csv, raw/session_XX.parquet (only for group_pca.png)

Output:
    error_rates.png      share of wrong or unanswered trials per group, for easy (3 dots)
                         and hard (6 dots) trials
    practice_effect.png  median reaction time per block of 20 trials, per group
    practice_per_child.png  the same per session (one thin line per session, one panel per
                         group, bold line = group median)
    label_vs_chance.png  share of trials labelled as lapse for three label rules, in the
                         real trial order and after shuffling the trial order within each
                         session (= chance level; see compare_labels.py for the details)
    group_pca.png        one point per session, coloured by group: PCA of session-level
                         behaviour features, of raw (not normalised) eye features, and of both.
                         Shows whether the groups differ in behaviour, in the eyes, or both.
    group_features.tsv   the session-level features behind group_pca.png
    overview.txt         the numbers behind the plots

The lapse labels use the same function as data_processing/version_1.py.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # write plots to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "data_processing"))
from version_1 import lapse_label         # same label definition as the pipeline

GROUPS = ["Ctrl", "off-ADHD", "on-ADHD"]
GROUP_NAMES = {"Ctrl": "Controls", "off-ADHD": "ADHD\noff medication", "on-ADHD": "ADHD\non medication"}
GROUP_COLORS = {"Ctrl": "#257de0", "off-ADHD": "#f47230", "on-ADHD": "#00b894"}

# label rules shown in label_vs_chance.png: (rule, number of trials, minimum errors, name)
RULES = [("count", 5, 3, "≥3 errors\nin 5 trials"),
         ("consecutive", 5, 3, "3 errors in a row\nwithin 5 trials"),
         ("count", 10, 5, "≥5 errors\nin 10 trials")]

plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#444444", "ytick.color": "#444444"})


def plot_error_rates(trials, path):
    """Bar chart: error rate per group, easy vs. hard trials."""
    rates = trials.groupby(["group", "Load"]).error.mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x, width = np.arange(len(GROUPS)), 0.36
    for offset, load, color, name in [(-1, 1, "#257de0", "easy (3 dots)"), (1, 2, "#f47230", "hard (6 dots)")]:
        bars = ax.bar(x + offset * width / 2, [rates.loc[g, load] for g in GROUPS], width - 0.04,
                      color=color, label=name, zorder=3)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}%",
                    ha="center", fontsize=12)
    ax.set_xticks(x, [GROUP_NAMES[g] for g in GROUPS])
    ax.set_ylabel("Trials answered wrongly\nor not at all (%)")
    ax.set_ylim(0, 60)
    ax.grid(axis="y", color="#eeeeee", zorder=0)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    return rates


def plot_practice_effect(trials, path):
    """Line chart: median reaction time per block of 20 trials, per group."""
    trials = trials.assign(block=(trials.Trial - 1) // 20 + 1)
    rt = trials.groupby(["group", "block"]).Rtime.median().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for g in GROUPS:
        ax.plot(rt.index, rt[g], color=GROUP_COLORS[g], linewidth=2.5, marker="o", markersize=7,
                label=GROUP_NAMES[g].replace("\n", " "))
    ax.set_xlabel("Block (20 trials each)")
    ax.set_ylabel("Median reaction time (ms)")
    ax.set_xticks(range(1, 9))
    ax.grid(axis="y", color="#eeeeee")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    return rt


def plot_practice_per_child(trials, path):
    """One thin line per session (median reaction time per block), one panel per group."""
    trials = trials.assign(block=(trials.Trial - 1) // 20 + 1)
    per_session = trials.groupby(["group", "session", "block"]).Rtime.median().reset_index()
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(14, 4.8), sharey=True)
    for ax, g in zip(axes, GROUPS):
        d = per_session[per_session.group == g]
        for _, s in d.groupby("session"):
            ax.plot(s.block, s.Rtime, color=GROUP_COLORS[g], linewidth=1, alpha=0.35)
        median = d.groupby("block").Rtime.median()
        ax.plot(median.index, median.values, color=GROUP_COLORS[g], linewidth=3.5, label="group median")
        ax.set_title(f"{GROUP_NAMES[g].replace(chr(10), ' ')} (n = {d.session.nunique()} sessions)",
                     fontsize=13, loc="left")
        ax.set_xticks(range(1, 9))
        ax.set_xlabel("Block (20 trials each)")
        ax.grid(axis="y", color="#eeeeee")
    axes[0].set_ylabel("Median reaction time (ms)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")


BEHAVIOUR_FEATURES = {"error_rate": "error rate", "rt_median": "median RT", "rt_sd": "RT variability",
                      "fast_guesses": "fast guesses (<400 ms)", "no_response": "missed answers"}
EYE_FEATURES = {"pupil_mean_raw": "mean pupil size (raw units)", "pupil_sd_raw": "pupil variability",
                "missing_share": "missing pupil data", "blinks_per_min": "blinks per minute",
                "gaze_sd_x": "horizontal gaze spread"}


def session_level_features(trials, raw_dir):
    """One row per session: behaviour summary and raw (not normalised) eye summary."""
    rows = []
    for session, g in trials.groupby("session"):
        raw = pd.read_parquet(f"{raw_dir}/session_{session:02d}.parquet")
        # only the part of the recording between the first and the last trial start (+ 8 s)
        starts = raw.index[raw.event.isin([1, 2])]
        raw = raw.loc[starts[0]:starts[-1] + 8000]
        pupil = raw.diameter.where(raw.diameter > 0)          # 0 = blink / tracking loss
        missing = pupil.isna().values.astype(int)
        d = np.diff(np.r_[0, missing, 0])
        gaps = np.where(d == -1)[0] - np.where(d == 1)[0]     # lengths of missing stretches in ms
        rt = g.Rtime
        rows.append(dict(
            session=session, group=g.group.iloc[0],
            error_rate=g.error.mean(), rt_median=rt.median(), rt_sd=rt.std(),
            fast_guesses=(rt < 400).mean(), no_response=rt.isna().mean(),
            pupil_mean_raw=pupil.mean(), pupil_sd_raw=pupil.std(), missing_share=pupil.isna().mean(),
            blinks_per_min=(gaps >= 50).sum() / (len(raw) / 60000), gaze_sd_x=raw.x[pupil.notna()].std(),
        ))
    return pd.DataFrame(rows)


def plot_group_pca(features, path):
    """PCA of session-level features, three panels: behaviour, raw eye, both."""
    sets = [("Behaviour only", list(BEHAVIOUR_FEATURES)),
            ("Eye only (raw, not normalised)", list(EYE_FEATURES)),
            ("Behaviour + eye", list(BEHAVIOUR_FEATURES) + list(EYE_FEATURES))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, cols) in zip(axes, sets):
        X = StandardScaler().fit_transform(features[cols].fillna(features[cols].median()))
        pca = PCA(n_components=2).fit(X)
        pcs = pca.transform(X)
        for g in GROUPS:
            m = (features.group == g).values
            ax.scatter(pcs[m, 0], pcs[m, 1], s=50, color=GROUP_COLORS[g], edgecolor="white", linewidth=1,
                       label=GROUP_NAMES[g].replace("\n", " "), zorder=3)
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_xlabel(f"PC 1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
        ax.set_ylabel(f"PC 2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
        ax.grid(color="#eeeeee", zorder=0)
    axes[0].legend(frameon=False, fontsize=11, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")


def plot_label_vs_chance(trials, path, shuffles, seed):
    """Bar chart: lapse share in the real vs. shuffled trial order, for each rule in RULES."""
    rng = np.random.default_rng(seed)
    sessions = [g.error.values for _, g in trials.groupby("session")]

    def share(sess, n, k, rule):
        return np.nanmean(np.concatenate([lapse_label(e, n, k, rule) for e in sess])) * 100

    rows = []
    for rule, n, k, name in RULES:
        chance = [share([rng.permutation(e) for e in sessions], n, k, rule) for _ in range(shuffles)]
        rows.append(dict(rule=name.replace("\n", " ").replace("\u2265", ">="),   # plain text for Windows consoles
                         real=share(sessions, n, k, rule),
                         chance=np.mean(chance), low=np.percentile(chance, 2.5),
                         high=np.percentile(chance, 97.5)))
    res = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x, width = np.arange(len(res)), 0.36
    ax.bar(x - width / 2, res.real, width - 0.04, color="#333333", label="real trial order", zorder=3)
    ax.bar(x + width / 2, res.chance, width - 0.04, color="#bbbbbb",
           yerr=[res.chance - res.low, res.high - res.chance], capsize=4,
           label="shuffled trial order (= chance)", zorder=3)
    for xi, real, chance in zip(x, res.real, res.chance):
        ax.text(xi - width / 2, real + 0.8, f"{real:.0f}%", ha="center", fontsize=12)
        ax.text(xi + width / 2, chance + 2.2, f"{chance:.0f}%", ha="center", fontsize=12, color="#555555")
    ax.set_xticks(x, [r[3] for r in RULES])
    ax.set_ylabel("Trials labelled as lapse (%)")
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.grid(axis="y", color="#eeeeee", zorder=0)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with exported files (trials.csv, meta.csv)")
    ap.add_argument("--output", required=True, help="folder for the plots")
    ap.add_argument("--shuffles", type=int, default=100, help="number of shuffles for the chance level")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    trials = pd.read_csv(f"{a.input}/trials.csv")
    meta = pd.read_csv(f"{a.input}/meta.csv")[["session", "group"]]
    trials = trials.merge(meta, on="session").sort_values(["session", "Trial"])
    trials["error"] = (trials.Perform != 1).astype(int)        # wrong or no answer

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rates = plot_error_rates(trials, out / "error_rates.png")
    rt = plot_practice_effect(trials, out / "practice_effect.png")
    plot_practice_per_child(trials, out / "practice_per_child.png")
    labels = plot_label_vs_chance(trials, out / "label_vs_chance.png", a.shuffles, a.seed)
    features = session_level_features(trials, f"{a.input}/raw")
    features.round(4).to_csv(out / "group_features.tsv", sep="\t", index=False)
    plot_group_pca(features, out / "group_pca.png")

    lines = ["Error rate (%) per group and load:", rates.round(1).to_string(), "",
             "Overall error rate (%) per group:",
             (trials.groupby("group").error.mean() * 100).round(1).to_string(), "",
             "Median reaction time (ms) per block:", rt.round(0).to_string(), "",
             "Lapse share (%) real vs. shuffled:", labels.round(1).to_string(index=False), "",
             "Session-level features, median per group:",
             features.groupby("group")[list(BEHAVIOUR_FEATURES) + list(EYE_FEATURES)].median().T.round(3).to_string()]
    (out / "overview.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
