"""Does normalising the features per session help the first model?

Usage:
    python exploratory_analyses/fit_logreg_normalized.py --input <TRIAL_TABLE> --output <OUTPUT_DIR> [--label error|class]

Idea:
    In leave-one-child-out, the model is tested on a child it has never seen. If a feature
    has a different level or spread for every child (slow vs. fast children, calm vs.
    restless eyes, different eye-tracker setup), the scale learned on the other children
    does not fit the new child, and a real signal ("slower / more restless than usual for
    this child") can be hidden. Normalising each feature within the session turns every
    value into "compared to this child's own session".

    Note: the pupil size itself is already z-scored per session in version_1.py and the
    session trend is removed in fit_logreg.py. What is NOT normalised yet are the other
    features: reaction time, gaze variability (pixels), blinks, missing data, pupil slope
    and the pupil responses of the previous trial.

Normalisations compared (same models and evaluation as fit_logreg.py):
    raw        features as in fit_logreg.py (reference)
    session    each continuous feature z-scored within the session, using all trials of
               the session. Offline only: uses trials that come later.
    running    each continuous feature z-scored with the mean and SD of the EARLIER trials
               of the same session only (at least --min-history trials, before that empty
               and filled by the imputer). This is what real glasses could do online.
    z-scores are clipped to +-5 so that single extreme values (e.g. gaze_sd_x up to
    ~950 px) do not dominate. Binary and task features (load, trial, prev_error,
    previous load and distractor type) are left as they are. The squared pupil term is
    computed again from the normalised pupil value.

Output:
    auroc_per_child.csv    AUROC per child, for every model and normalisation
    summary.txt            mean AUROC per model x normalisation, Wilcoxon tests vs. raw
                           and vs. chance
    normalization.png      mean AUROC per model and normalisation, with 95% CI over children
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # write plots to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_logreg import (GROUP_NAMES, add_features, define_models,   # same models as the first model
                        leave_one_child_out, load_table)

# continuous features that get normalised (if present in the table)
CONTINUOUS = ["prev_rt", "pupil_detrended", "pupil_slope", "missing_share", "blink_count",
              "gaze_sd_x", "prev_pupil_encoding", "prev_pupil_probe", "prev_missing_share",
              "prev_blink_count", "prev_gaze_sd_x"]
CLIP = 5
NORMALISATIONS = ["raw", "session", "running"]
COLORS = {"raw": "#999999", "session": "#257de0", "running": "#f47230"}


def zscore_session(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def zscore_running(x, min_history):
    """z-score with mean/SD of earlier trials only (current trial excluded)."""
    past = x.shift(1).expanding(min_periods=min_history)
    sd = past.std()
    return (x - past.mean()) / sd.where(sd > 0)


def normalise(t, how, min_history):
    t = t.sort_values(["session", "trial"]).copy()
    cols = [c for c in CONTINUOUS if c in t.columns]
    if how == "raw":
        return t
    g = t.groupby("session")
    for c in cols:
        if how == "session":
            z = g[c].transform(zscore_session)
        else:
            z = g[c].transform(lambda x: zscore_running(x, min_history))
        t[c] = z.clip(-CLIP, CLIP)
    t["pupil_detrended_sq"] = t.pupil_detrended ** 2
    return t


def plot(summary, path):
    models = list(dict.fromkeys(summary.model))
    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, how in enumerate(NORMALISATIONS):
        d = summary[summary.normalisation == how].set_index("model").loc[models]
        ax.bar(x + (i - 1) * width, d["mean"], width - 0.03, color=COLORS[how], label=how, zorder=3,
               yerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]], capsize=3)
        for xi, m in zip(x + (i - 1) * width, d["mean"]):
            ax.text(xi, 0.432, f"{m:.3f}", ha="center", fontsize=8, rotation=90, color="white", zorder=4)
    ax.axhline(0.5, color="#333333", linewidth=1, linestyle="--", zorder=2)
    ax.set_ylim(0.42, max(0.62, summary.ci_high.max() + 0.01))
    ax.set_xticks(x, [m.replace(" + ", "\n+ ") for m in models])
    ax.set_ylabel("Mean AUROC per child (95% CI)")
    ax.set_title("Leave-one-child-out AUROC: raw vs. per-session normalised features", loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.grid(axis="y", color="#eeeeee", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def bootstrap_ci(v, rng, n=2000):
    v = np.asarray(v)
    means = rng.choice(v, (n, len(v))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="trial table from version_1.py")
    ap.add_argument("--output", required=True, help="folder for the results")
    ap.add_argument("--label", choices=["error", "class"], default="error")
    ap.add_argument("--max-missing", type=float, default=0.5,
                    help="drop trials with more missing pupil data in the fixation window")
    ap.add_argument("--min-history", type=int, default=10,
                    help="running normalisation: earlier trials needed before a z-score is given")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t = load_table(a.input)
    t["error"] = (t.perform != 1).astype(int)                # wrong or no answer
    n_all = len(t)
    t = t[t.missing_share <= a.max_missing].copy()
    t = add_features(t)
    models = define_models(t)

    rows = []
    for how in NORMALISATIONS:
        tn = normalise(t, how, a.min_history).reset_index(drop=True)
        for name, cols in models.items():
            auc = leave_one_child_out(tn, a.label, cols, a.seed)
            rows += [dict(sample_id=s, normalisation=how, model=name, auroc=v) for s, v in auc.items()]
            print(f"{how:8s} {name:20s} {auc.mean():.3f}")
    res = pd.DataFrame(rows)
    diagnosis = (t.groupby("sample_id").group.max() > 0).astype(int).rename("group")
    res = res.merge(diagnosis.reset_index(), on="sample_id")

    rng = np.random.default_rng(a.seed)
    summary = []
    for (how, name), d in res.groupby(["normalisation", "model"], sort=False):
        lo, hi = bootstrap_ci(d.auroc, rng)
        summary.append(dict(normalisation=how, model=name, mean=d.auroc.mean(), ci_low=lo, ci_high=hi,
                            p_vs_chance=wilcoxon(d.auroc - 0.5).pvalue))
    summary = pd.DataFrame(summary)

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(out / "auroc_per_child.csv", index=False)
    plot(summary, out / "normalization.png")

    wide = res.pivot_table(index=["sample_id", "group"], columns=["normalisation", "model"], values="auroc")
    lines = [
        f"Input: {a.input}",
        f"Label: {a.label} (share of positive trials: {t[a.label].mean():.2f})",
        f"Trials used: {len(t)} of {n_all} (dropped: more than {a.max_missing:.0%} missing pupil data)",
        f"Children evaluated: {res.sample_id.nunique()}",
        f"Normalised features: {', '.join(c for c in CONTINUOUS if c in t.columns)}",
        "",
        "Mean AUROC per child [95% bootstrap CI], Wilcoxon vs. chance:",
    ]
    for name in models:
        lines.append(f"  {name}")
        for how in NORMALISATIONS:
            s = summary[(summary.model == name) & (summary.normalisation == how)].iloc[0]
            lines.append(f"    {how:8s} {s['mean']:.3f} [{s.ci_low:.3f}, {s.ci_high:.3f}]  p = {s.p_vs_chance:.3f}")
    lines += ["", "Normalised vs. raw (paired over children):"]
    for name in models:
        for how in NORMALISATIONS[1:]:
            pair = wide[[(how, name), ("raw", name)]].dropna()
            diff = pair[(how, name)] - pair[("raw", name)]
            p = wilcoxon(diff).pvalue
            lines.append(f"  {name:20s} {how:8s} {diff.mean():+.3f}, better for {(diff > 0).sum()} of "
                         f"{len(diff)} children, Wilcoxon p = {p:.3f}")
    lines += ["", "Mean AUROC per diagnosis:"]
    for g, d in res.groupby("group"):
        m = d.groupby(["normalisation", "model"], sort=False).auroc.mean()
        lines.append(f"  {GROUP_NAMES.get(g, g)}:")
        for how in NORMALISATIONS:
            lines.append(f"    {how:8s} " + ", ".join(f"{n} {m[(how, n)]:.3f}" for n in models))
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print()
    print(text)


if __name__ == "__main__":
    main()
