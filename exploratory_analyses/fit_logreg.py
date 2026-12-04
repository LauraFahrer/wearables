"""First model: do eye features predict errors, and do they add anything to behaviour?

Usage:
    python bin/fit_logreg.py --input <TRIAL_TABLE> --output <OUTPUT_DIR> [--label error|class]

Input:
    trial table from build_tables.py (.tsv or .csv)

Label (--label):
    error  1 = this trial was answered wrongly or not at all (computed from perform). Default.
    class  the label column of the table (e.g. at least 3 errors in the next 5 trials)

Models (all logistic regression, same settings):
    baseline             behaviour and task: load, trial number, error and reaction time of the
                         previous trial (+ load and distractor type of the previous trial, if the
                         table has the previous-trial features)
    eye 500 ms           pupil size in the 500 ms before the trial (trend over the session removed),
                         pupil size squared (lapses expected at low and high arousal), pupil slope,
                         share of missing pupil data, blink count, horizontal gaze variability
    eye previous trial   pupil response to the previous trial (while memorising and after the probe),
                         missing data, blinks and gaze during the previous trial
    eye both             both eye feature sets: what real glasses could use, since they do not
                         know the task or the answers
    baseline + eye       everything: do eye features add anything to behaviour?
    The previous-trial models are only run if the table contains these features
    (build_tables.py on branch prev-trial-features or later).

Evaluation:
    Leave-one-child-out: each child is predicted by a model trained on all other children.
    AUROC is computed per child (can the model tell this child's error trials from their
    correct trials?). Wilcoxon signed-rank tests: each eye model vs. chance (0.5), and
    baseline + eye vs. baseline.

Output:
    auroc_per_child.csv  AUROC of every model for every child
    coefficients.csv     standardised coefficients of the full model, fitted on all data
    summary.txt          mean AUROC per model and test results
    auroc_per_child.png  AUROC per child for every model, and baseline vs. baseline + eye

Note: the pupil trend is removed per session using all trials of that session. This is
fine for this offline analysis, but a real-time system could only use past trials.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # write plots to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINE = ["load", "trial", "prev_error", "prev_rt"]
PREV_CONTROLS = ["prev_load", "prev_distractor_3", "prev_distractor_4",
                 "prev_distractor_5", "prev_distractor_6"]
EYE_500 = ["pupil_detrended", "pupil_detrended_sq", "pupil_slope", "missing_share",
           "blink_count", "gaze_sd_x"]
EYE_PREV = ["prev_pupil_encoding", "prev_pupil_probe", "prev_missing_share",
            "prev_blink_count", "prev_gaze_sd_x"]

# per child: a child with ADHD can have an on- and an off-medication session, so the
# results are reported per diagnosis (control vs. ADHD), not per session group
GROUP_NAMES = {0: "Controls", 1: "ADHD"}
GROUP_COLORS = {0: "#257de0", 1: "#f47230"}


def load_table(path):
    sep = "\t" if str(path).endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep)


def add_features(t):
    """Pupil size relative to the session's linear trend, its square, distractor dummies."""
    def detrend(g):
        ok = g.pupil_mean.notna()
        out = pd.Series(np.nan, index=g.index)
        if ok.sum() > 10:
            fit = np.polyfit(g.trial[ok], g.pupil_mean[ok], 1)
            out[ok] = g.pupil_mean[ok] - np.polyval(fit, g.trial[ok])
        return out
    t["pupil_detrended"] = t.groupby("session", group_keys=False)[["trial", "pupil_mean"]].apply(detrend)
    t["pupil_detrended_sq"] = t.pupil_detrended ** 2
    if "prev_distractor" in t.columns:
        # distractor type is a category (3, 4, 5, 6), not a number -> one column per type
        for code in (3, 4, 5, 6):
            t[f"prev_distractor_{code}"] = (t.prev_distractor == code).astype(float).where(t.prev_distractor.notna())
    return t


def define_models(t):
    """Feature sets to compare; previous-trial models only if the table has those features."""
    has_prev = all(c in t.columns for c in EYE_PREV)
    base = BASELINE + (PREV_CONTROLS if has_prev else [])
    models = {"baseline": base, "eye 500 ms": EYE_500}
    if has_prev:
        models["eye previous trial"] = EYE_PREV
        models["eye both"] = EYE_500 + EYE_PREV
        models["baseline + eye"] = base + EYE_500 + EYE_PREV
    else:
        models["baseline + eye"] = base + EYE_500
    return models


def make_model(seed):
    # missing feature values are filled with the median of the training children
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed))


def leave_one_child_out(t, label, features, seed):
    """AUROC per held-out child."""
    aucs = {}
    for train, test in LeaveOneGroupOut().split(t, groups=t.sample_id):
        tr, te = t.iloc[train], t.iloc[test]
        if te[label].nunique() < 2:          # AUROC needs both classes
            continue
        model = make_model(seed).fit(tr[features], tr[label])
        aucs[te.sample_id.iloc[0]] = roc_auc_score(te[label], model.predict_proba(te[features])[:, 1])
    return pd.Series(aucs)


def plot(res, names, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [3, 2]})

    # left: AUROC per child for every model
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        for g in sorted(res.group.unique()):
            d = res[res.group == g]
            left.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d[name], s=28,
                         color=GROUP_COLORS.get(g, "#666666"), edgecolor="white", linewidth=1,
                         label=GROUP_NAMES.get(g, str(g)) if i == 0 else None, zorder=3)
        left.hlines(res[name].mean(), i - 0.25, i + 0.25, color="#191919", linewidth=2, zorder=4)
        left.text(i + 0.28, res[name].mean(), f"{res[name].mean():.3f}", va="center", fontsize=9)
    left.axhline(0.5, color="#999999", linewidth=1, linestyle="--", zorder=1)
    left.text(len(names) - 0.55, 0.5, "chance", va="bottom", ha="right", fontsize=8, color="#666666")
    left.set_xticks(range(len(names)), [n.replace(" + ", "\n+ ").replace("eye ", "eye\n") for n in names])
    left.set_xlim(-0.5, len(names) - 0.4)
    left.set_ylabel("AUROC per child")
    left.set_title("AUROC per child (line = mean)", loc="left", fontsize=10)
    left.legend(frameon=False, loc="upper left", fontsize=9)

    # right: baseline vs. baseline + eye
    for g in sorted(res.group.unique()):
        d = res[res.group == g]
        right.scatter(d["baseline"], d["baseline + eye"], s=40, color=GROUP_COLORS.get(g, "#666666"),
                      edgecolor="white", linewidth=1, label=GROUP_NAMES.get(g, str(g)), zorder=3)
    lo = min(res["baseline"].min(), res["baseline + eye"].min(), 0.3) - 0.02
    hi = max(res["baseline"].max(), res["baseline + eye"].max(), 0.7) + 0.02
    right.plot([lo, hi], [lo, hi], color="#999999", linewidth=1, zorder=2)
    right.axhline(0.5, color="#dddddd", linewidth=1, zorder=1)
    right.axvline(0.5, color="#dddddd", linewidth=1, zorder=1)
    right.set_xlim(lo, hi); right.set_ylim(lo, hi)
    right.set_xlabel("AUROC baseline (behaviour only)")
    right.set_ylabel("AUROC baseline + eye features")
    right.set_title("One dot per child; above the diagonal = eye features help", loc="left", fontsize=10)

    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="trial table from build_tables.py")
    ap.add_argument("--output", required=True, help="folder for the results")
    ap.add_argument("--label", choices=["error", "class"], default="error")
    ap.add_argument("--max-missing", type=float, default=0.5,
                    help="drop trials with more missing pupil data in the fixation window")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t = load_table(a.input)
    t["error"] = (t.perform != 1).astype(int)                # wrong or no answer
    n_all = len(t)
    t = t[t.missing_share <= a.max_missing].copy()
    t = add_features(t).reset_index(drop=True)
    models = define_models(t)

    res = pd.DataFrame({name: leave_one_child_out(t, a.label, cols, a.seed)
                        for name, cols in models.items()}).dropna()
    res.index.name = "sample_id"
    diagnosis = (t.groupby("sample_id").group.max() > 0).astype(int).rename("group")
    res = res.reset_index().merge(diagnosis.reset_index(), on="sample_id")
    names = list(models)

    # coefficients of the full model on all data (standardised features -> comparable sizes)
    full_cols = models["baseline + eye"]
    full = make_model(a.seed).fit(t[full_cols], t[a.label])
    coef = pd.Series(full[-1].coef_[0], index=full_cols, name="coefficient").round(3)

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv(out / "auroc_per_child.csv", index=False)
    coef.to_csv(out / "coefficients.csv")
    plot(res, names, out / "auroc_per_child.png")

    lines = [
        f"Input: {a.input}",
        f"Label: {a.label} (share of positive trials: {t[a.label].mean():.2f})",
        f"Trials used: {len(t)} of {n_all} (dropped: more than {a.max_missing:.0%} missing pupil data)",
        f"Children evaluated: {len(res)}",
        "",
        "Mean AUROC per child:",
        *[f"  {n:20s} {res[n].mean():.3f} (SD {res[n].std():.3f})" for n in names],
        "",
        "Eye models vs. chance (0.5):",
    ]
    for n in names:
        if n.startswith("eye"):
            p = wilcoxon(res[n] - 0.5).pvalue
            lines.append(f"  {n:20s} above chance for {(res[n] > 0.5).sum()} of {len(res)} children, Wilcoxon p = {p:.3f}")
    diff = res["baseline + eye"] - res["baseline"]
    p = wilcoxon(res["baseline + eye"], res["baseline"]).pvalue
    lines += [
        "",
        f"Baseline + eye vs. baseline: {diff.mean():+.3f}, better for {(diff > 0).sum()} of {len(res)} children, "
        f"Wilcoxon p = {p:.3f}",
        "",
        "Mean AUROC per diagnosis:",
        *[f"  {GROUP_NAMES.get(g, g)}: " + ", ".join(f"{n} {d[n].mean():.3f}" for n in names)
          for g, d in res.groupby("group")],
        "",
        "Coefficients of the full model (standardised):",
        coef.to_string(),
    ]
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
