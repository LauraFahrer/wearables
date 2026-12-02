"""First model: do eye features add anything over a behaviour-only baseline?

Usage:
    python bin/fit_logreg.py --input <TRIAL_TABLE> --output <OUTPUT_DIR> [--label error|class]

Input:
    trial table from build_tables.py (.tsv or .csv)

Label (--label):
    error  1 = this trial was answered wrongly or not at all (computed from perform). Default.
    class  the label column of the table (e.g. at least 3 errors in the next 5 trials)

Models (both logistic regression, same settings):
    baseline      load, trial number, error and reaction time of the previous trial
    baseline+eye  baseline + pupil size before the trial (trend over the session removed),
                  pupil size squared (lapses expected at low and high arousal), pupil slope,
                  share of missing pupil data, blink count, horizontal gaze variability

Evaluation:
    Leave-one-child-out: each child is predicted by a model trained on all other children.
    AUROC is computed per child (can the model tell this child's error trials from their
    correct trials?), then compared between the two models with a Wilcoxon signed-rank test.

Output:
    auroc_per_child.csv  AUROC of both models for every child
    coefficients.csv     standardised coefficients of the eye model, fitted on all data
    summary.txt          mean AUROC of both models and test result
    auroc_per_child.png  baseline vs. eye model, one dot per child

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
EYE = ["pupil_detrended", "pupil_detrended_sq", "pupil_slope", "missing_share",
       "blink_count", "gaze_sd_x"]

# per child: a child with ADHD can have an on- and an off-medication session, so the
# results are reported per diagnosis (control vs. ADHD), not per session group
GROUP_NAMES = {0: "Controls", 1: "ADHD"}
GROUP_COLORS = {0: "#257de0", 1: "#f47230"}


def load_table(path):
    sep = "\t" if str(path).endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep)


def add_features(t):
    """Pupil size relative to the session's linear trend, and its square."""
    def detrend(g):
        ok = g.pupil_mean.notna()
        out = pd.Series(np.nan, index=g.index)
        if ok.sum() > 10:
            fit = np.polyfit(g.trial[ok], g.pupil_mean[ok], 1)
            out[ok] = g.pupil_mean[ok] - np.polyval(fit, g.trial[ok])
        return out
    t["pupil_detrended"] = t.groupby("session", group_keys=False)[["trial", "pupil_mean"]].apply(detrend)
    t["pupil_detrended_sq"] = t.pupil_detrended ** 2
    return t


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


def plot(res, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for g in sorted(res.group.unique()):
        d = res[res.group == g]
        ax.scatter(d.auroc_baseline, d.auroc_eye, s=40, color=GROUP_COLORS.get(g, "#666666"),
                   edgecolor="white", linewidth=1, label=GROUP_NAMES.get(g, str(g)), zorder=3)
    lo = min(res.auroc_baseline.min(), res.auroc_eye.min(), 0.3) - 0.02
    hi = max(res.auroc_baseline.max(), res.auroc_eye.max(), 0.7) + 0.02
    ax.plot([lo, hi], [lo, hi], color="#999999", linewidth=1, zorder=2)
    ax.axhline(0.5, color="#dddddd", linewidth=1, zorder=1)
    ax.axvline(0.5, color="#dddddd", linewidth=1, zorder=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("AUROC baseline (behaviour only)")
    ax.set_ylabel("AUROC baseline + eye features")
    ax.set_title("One dot per child; above the diagonal = eye features help", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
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

    base = leave_one_child_out(t, a.label, BASELINE, a.seed)
    eye = leave_one_child_out(t, a.label, BASELINE + EYE, a.seed)
    res = pd.DataFrame({"auroc_baseline": base, "auroc_eye": eye}).dropna()
    res.index.name = "sample_id"
    diagnosis = (t.groupby("sample_id").group.max() > 0).astype(int).rename("group")
    res = res.reset_index().merge(diagnosis.reset_index(), on="sample_id")
    res["difference"] = res.auroc_eye - res.auroc_baseline
    test = wilcoxon(res.auroc_eye, res.auroc_baseline)

    # coefficients of the eye model on all data (standardised features -> comparable sizes)
    full = make_model(a.seed).fit(t[BASELINE + EYE], t[a.label])
    coef = pd.Series(full[-1].coef_[0], index=BASELINE + EYE, name="coefficient").round(3)

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv(out / "auroc_per_child.csv", index=False)
    coef.to_csv(out / "coefficients.csv")
    plot(res, out / "auroc_per_child.png")

    summary = "\n".join([
        f"Input: {a.input}",
        f"Label: {a.label} (share of positive trials: {t[a.label].mean():.2f})",
        f"Trials used: {len(t)} of {n_all} (dropped: more than {a.max_missing:.0%} missing pupil data)",
        f"Children evaluated: {len(res)}",
        "",
        f"Mean AUROC per child, baseline:      {res.auroc_baseline.mean():.3f} (SD {res.auroc_baseline.std():.3f})",
        f"Mean AUROC per child, baseline+eye:  {res.auroc_eye.mean():.3f} (SD {res.auroc_eye.std():.3f})",
        f"Difference (eye - baseline):         {res.difference.mean():+.3f}, "
        f"better for {(res.difference > 0).sum()} of {len(res)} children",
        f"Wilcoxon signed-rank test:           p = {test.pvalue:.3f}",
        "",
        "Mean AUROC per diagnosis (baseline / baseline+eye):",
        *[f"  {GROUP_NAMES.get(g, g)}: {d.auroc_baseline.mean():.3f} / {d.auroc_eye.mean():.3f}"
          for g, d in res.groupby("group")],
        "",
        "Coefficients of the eye model (standardised):",
        coef.to_string(),
    ])
    (out / "summary.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
