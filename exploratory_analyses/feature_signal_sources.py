"""Where does the (weak) lapse signal come from: task, previous outcome or eye features?

Usage:
    python exploratory_analyses/feature_signal_sources.py --input <TRIAL_TABLE.tsv> \
        [--output <OUTPUT_DIR>]

Input:
    trial table from data_processing/version_1.py (lapse label in 'class')

What it reports (printed and written to signal_sources.txt):
    1. Basics: children, sessions, groups, block structure, missing values, lapse and
       error rates per group, load and distractor, whether all sessions share one
       trial order.
    2. Binomial tests: is "k of 50 children above 0.5" more than chance?
    3. Single features: every feature used as the score on its own, AUROC within each
       child, averaged (direction as is, so < 0.5 means the feature is lower before
       lapses). Wilcoxon test against 0.5 over children.
    4. Feature sets (task only, previous outcome only, task + previous outcome, eye
       only raw): out-of-fold predictions, 5-fold StratifiedGroupKFold by child, fixed
       hyperparameters (not tuned), pooled and per-child AUROC.
    5. Standardised logistic regression coefficients, all features, fitted on all data
       (mixes differences between and within children; descriptive only).
    6. Between children: Spearman correlation of each child's mean feature value with
       the child's lapse rate. Large values explain why the pooled AUROC is higher than
       the per-child AUROC.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EYE = ["pupil_mean", "pupil_slope", "missing_share", "blink_count", "gaze_sd_x", "gaze_sd_y",
       "prev_pupil_encoding", "prev_pupil_probe", "prev_missing_share", "prev_blink_count",
       "prev_gaze_sd_x"]
TASK = ["load", "distractor", "prev_load", "prev_distractor"]
OUTCOME = ["prev_error", "prev_rt"]
SEED = 42


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))


def make_rf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(300, max_depth=10, min_samples_leaf=5,
                                                n_jobs=-1, random_state=SEED))


def per_child_aucs(child, y, score):
    d = pd.DataFrame({"child": child.values, "y": y.values, "score": np.asarray(score)})
    return np.array([roc_auc_score(g.y, g.score) for _, g in d.groupby("child")
                     if g.y.nunique() == 2 and g.score.nunique() > 1])


def basics(t, out):
    error = (t.perform != 1).astype(int)        # wrong or no answer
    by_group = lambda s: s.groupby(t.group).mean().round(3).to_dict()
    lapse_child = t.groupby("sample_id")["class"].mean()
    out("== 1. Basics (group: 0 = control, 1 = ADHD off medication, 2 = ADHD on medication)")
    out(f"rows {len(t)}, children {t.sample_id.nunique()}, sessions {t.session.nunique()}")
    out(f"children with two sessions: {(t.groupby('sample_id').session.nunique() == 2).sum()}")
    out(f"sessions per group: {t.groupby('group').session.nunique().to_dict()}")
    out(f"lapse rate per group: {by_group(t['class'])}")
    out(f"single-trial error rate per group: {by_group(error)}")
    out(f"no-response rate per group: {by_group(t.no_response)}")
    out(f"lapse rate per child: min {lapse_child.min():.2f}, median {lapse_child.median():.2f}, "
        f"max {lapse_child.max():.2f}")
    starts = t.prev_load.isna().groupby(t.session).sum()
    out(f"block starts per session (prev_load empty) -> number of sessions: {starts.value_counts().to_dict()}")
    out(f"block start trials, first session: {t[(t.session == t.session.min()) & t.prev_load.isna()].trial.tolist()}")
    out(f"distinct load sequences over sessions: "
        f"{t.groupby('session').load.apply(tuple).nunique()} (1 = all sessions share one order)")
    out(f"missing share per feature: {t[EYE + OUTCOME].isna().mean().round(3).to_dict()}")
    out(f"error rate by load: {error.groupby(t.load).mean().round(3).to_dict()}, "
        f"lapse rate by load: {t.groupby('load')['class'].mean().round(3).to_dict()}")
    out(f"error rate by distractor: {error.groupby(t.distractor).mean().round(3).to_dict()}")
    out(f"error rate after an error {error[t.prev_error == 1].mean():.3f} vs. after a correct "
        f"answer {error[t.prev_error == 0].mean():.3f} (pooled over children)")


def binomial(out, n=50):
    out(f"\n== 2. Binomial test, k of {n} children above 0.5 (two-sided p)")
    for k in range(25, 41):
        out(f"  {k}: p = {binomtest(k, n, 0.5).pvalue:.4f}")


def single_features(t, out):
    out("\n== 3. Single features, AUROC within each child (mean over children)")
    rows = []
    for f in EYE + TASK + OUTCOME:
        ok = t[f].notna()
        a = per_child_aucs(t.sample_id[ok], t["class"][ok], t[f][ok])
        rows.append({"feature": f, "per_child_auc": a.mean(), "children_above_0.5": int((a > 0.5).sum()),
                     "children": len(a), "wilcoxon_p": wilcoxon(a - 0.5).pvalue})
    out(pd.DataFrame(rows).sort_values("per_child_auc").round(3).to_string(index=False))


def feature_sets(t, out):
    out("\n== 4. Feature sets: out-of-fold, 5-fold by child, fixed hyperparameters")
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for name, cols in [("task only", TASK), ("previous outcome only", OUTCOME),
                       ("task + previous outcome", TASK + OUTCOME), ("eye only (raw)", EYE)]:
        for model_name, make in [("LR", make_lr), ("RF", make_rf)]:
            p = cross_val_predict(make(), t[cols], t["class"], groups=t.sample_id, cv=cv,
                                  method="predict_proba")[:, 1]
            a = per_child_aucs(t.sample_id, t["class"], p)
            out(f"  {name:24s} {model_name}: pooled {roc_auc_score(t['class'], p):.3f}, "
                f"per child {a.mean():.3f}, above 0.5 for {(a > 0.5).sum()} of {len(a)}, "
                f"binomial p = {binomtest(int((a > 0.5).sum()), len(a), 0.5).pvalue:.4f}")


def coefficients(t, out):
    out("\n== 5. Standardised LR coefficients, all features, fitted on all data")
    X = t[EYE + TASK + OUTCOME]
    model = make_lr().fit(X, t["class"])
    out(pd.Series(model[-1].coef_[0], index=X.columns).sort_values().round(3).to_string())


def between_children(t, out):
    out("\n== 6. Between children: Spearman correlation of child mean with child lapse rate")
    means = t.groupby("sample_id")[EYE + OUTCOME + ["class"]].mean()
    out(means.corr(method="spearman")["class"].drop("class").sort_values().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="folder for signal_sources.txt")
    a = parser.parse_args()

    t = pd.read_csv(a.input, sep="\t")
    lines = []

    def out(text):
        print(text)
        lines.append(text)

    basics(t, out)
    binomial(out)
    single_features(t, out)
    feature_sets(t, out)
    coefficients(t, out)
    between_children(t, out)

    if a.output:
        a.output.mkdir(parents=True, exist_ok=True)
        (a.output / "signal_sources.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
