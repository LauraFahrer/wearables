"""Reaction-time (RT) based lapse labels: can eye features predict slow phases?

Usage:
    python exploratory_analyses/fit_rt_label.py --input <EXPORT_DIR> --output <OUTPUT_DIR>

Input (from preprocessing/export_to_files.m):
    trials.csv, meta.csv, raw/session_XX.parquet
    The eye features of all 160 trials per session are computed with session_features from
    version_1.py and cached in <OUTPUT_DIR>/features_all_trials.tsv (the trial table of
    version_1.py drops the last trials of every session, which the forward windows need).

Why (see rt_shuffle_test.py): after removing the practice effect, slow responses do not
cluster within 5 trials, but the residual RT has a small positive lag-1 autocorrelation
that disappears with a 21-trial moving median -> RT drifts slowly. The slow-phase labels
below target this scale.

Valid RT and residual (same as rt_shuffle_test.py)
    Valid RT: correct answer and RT >= 150 ms. Wrong and unanswered trials have no valid RT.
    Residual for the LABELS: RT minus a straight line fitted to RT over trial number,
    using the whole session (offline; only the label uses it).

Labels
    error        1 = wrong or no answer (single trial). Reference, as in fit_logreg.py.
    slow trial   1 = residual RT of this trial in the top --slow-share of the session.
                 Only trials with a valid RT (wrong / unanswered trials excluded).
    slow phase N 1 = mean residual RT of the current trial and the next N - 1 trials is in
                 the top --slow-share of the session's windows (N = 10 and 20).
                 A window needs at least --min-valid-share of its trials with a valid RT,
                 and N trials must follow within the session; other rows are excluded.

Features (nothing from the current trial's outcome or from later trials)
    baseline     load, prev_error, prev_rt, past_rt_resid
                 past_rt_resid = mean residual RT of the last N trials, where the trend line
                 is fitted on the earlier trials of the session only (at least 10 valid RTs).
    eye          eye 500 ms: pupil_mean, pupil_mean squared, pupil_slope, missing_share,
                             blink_count, gaze_sd_x (fixation before the current trial)
                 previous trial: prev_pupil_encoding, prev_pupil_probe, prev_missing_share,
                             prev_blink_count, prev_gaze_sd_x
                 last N trials: mean and slope of the pre-trial pupil size, mean and slope of
                             the probe response, mean encoding response, mean log gaze SD,
                             mean blink count, mean missing share (at least N/2 trials)
    baseline + eye
    N of the past-window features = N of the label (slow phase 10 -> 10, slow phase 20 -> 20);
    error and slow trial use N = 10.
    All continuous eye features are z-scored with the mean / SD of EARLIER trials of the same
    session only (running z-score, at least 10 earlier trials, clipped to +-5). The pupil in
    version_1.py is z-scored with the whole session, which uses later trials; a running
    z-score is unaffected by that (same result for any per-session linear rescaling), so no
    information from later trials reaches the features.
    Trials with more than 50% missing pupil data in the fixation window are dropped (as in
    fit_logreg.py).

Evaluation (as fit_logreg.py)
    Leave-one-child-out logistic regression (median imputation, standardisation,
    class_weight balanced). AUROC per held-out child; per group the AUROC is computed per
    session (a child with ADHD can have an off- and an on-medication session).

Output (in --output)
    summary.txt, auroc_per_child.csv, auroc_per_session.csv, rt_label.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # write the plot to a file, no window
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bin" / "data_processing"))
from version_1 import session_features     # same eye features as the trial table

MIN_RT = 150
MIN_HISTORY = 10
CLIP = 5
MIN_POSITIVE = 10
GROUPS = ["Ctrl", "off-ADHD", "on-ADHD"]
GROUP_NAMES = {"Ctrl": "Controls", "off-ADHD": "ADHD off medication", "on-ADHD": "ADHD on medication"}
GROUP_COLORS = {"Ctrl": "#257de0", "off-ADHD": "#f47230", "on-ADHD": "#00b894"}
MODELS = ["baseline", "eye", "baseline + eye"]

EYE_500 = ["pupil_mean", "pupil_mean_sq", "pupil_slope", "missing_share", "blink_count", "gaze_sd_x"]
EYE_PREV = ["prev_pupil_encoding", "prev_pupil_probe", "prev_missing_share", "prev_blink_count",
            "prev_gaze_sd_x"]
EYE_PAST = ["past_pupil_mean", "past_pupil_slope", "past_probe_mean", "past_probe_slope",
            "past_encoding_mean", "past_log_gaze_sd", "past_blink_mean", "past_missing_mean"]
BASELINE = ["load", "prev_error", "prev_rt", "past_rt_resid"]


# ---------------------------------------------------------------- data

def load_trials(export, cache):
    trials = pd.read_csv(f"{export}/trials.csv")
    trials.columns = trials.columns.str.lower()
    meta = pd.read_csv(f"{export}/meta.csv")[["session", "subject", "group"]]
    if cache.exists():
        feats = pd.read_csv(cache, sep="\t")
    else:
        print("computing eye features for all trials (takes ~2 minutes) ...")
        feats = pd.concat(session_features(pd.read_parquet(f"{export}/raw/session_{s:02d}.parquet"), s)
                          for s in sorted(trials.session.unique()))
        cache.parent.mkdir(parents=True, exist_ok=True)
        feats.to_csv(cache, sep="\t", index=False)
    t = trials.merge(feats, on=["session", "trial"]).merge(meta, on="session")
    assert (t.onset_code == t.load).all(), "trial alignment check failed"
    t = t.sort_values(["session", "trial"]).reset_index(drop=True)
    t["error"] = (t.perform != 1).astype(int)
    t["valid"] = (t.perform == 1) & (t.rtime >= MIN_RT)
    t["rt"] = t.rtime.where(t.valid)
    t["prev_error"] = t.groupby("session").error.shift(1)
    t["prev_rt"] = t.groupby("session").rtime.shift(1)
    return t


def session_residual(g):
    """RT minus the linear trend of the whole session (for labels only)."""
    ok = g.rt.notna()
    fit = np.polyfit(g.trial[ok], g.rt[ok], 1)
    return g.rt - np.polyval(fit, g.trial)


def past_rt_resid(g, n):
    """Mean residual RT of the last n trials; trend fitted on earlier trials only."""
    rt, trial = g.rt.values, g.trial.values
    out = np.full(len(g), np.nan)
    for i in range(len(g)):
        ok = ~np.isnan(rt[:i])
        if ok.sum() < MIN_HISTORY:
            continue
        fit = np.polyfit(trial[:i][ok], rt[:i][ok], 1)
        lo = max(0, i - n)
        r = rt[lo:i] - np.polyval(fit, trial[lo:i])
        if np.isfinite(r).sum() >= max(2, n // 4):
            out[i] = np.nanmean(r)
    return pd.Series(out, index=g.index)


def rolling_slope(x, n):
    """Slope (per trial) of a series over the last n values (at least n/2 non-missing)."""
    def slope(v):
        ok = ~np.isnan(v)
        return np.polyfit(np.arange(len(v))[ok], v[ok], 1)[0] if ok.sum() >= n // 2 else np.nan
    return x.rolling(n, min_periods=n // 2).apply(slope, raw=True)


def running_z(x):
    past = x.shift(1).expanding(min_periods=MIN_HISTORY)
    sd = past.std()
    return ((x - past.mean()) / sd.where(sd > 0)).clip(-CLIP, CLIP)


def build_features(t, n):
    """Feature table for past-window length n (only the current pre-trial window and earlier)."""
    f = t.copy()
    g = f.groupby("session", group_keys=False)
    f["past_rt_resid"] = g.apply(lambda s: past_rt_resid(s, n))

    def past_mean(col, shift):
        return g[col].transform(lambda x: x.shift(shift).rolling(n, min_periods=n // 2).mean())

    def past_slope(col, shift):
        return g[col].transform(lambda x: rolling_slope(x.shift(shift), n))

    # pre-trial features of trials t-n .. t-1 -> shift 1
    f["log_gaze_sd"] = np.log1p(f.gaze_sd_x)
    f["past_pupil_mean"] = past_mean("pupil_mean", 1)
    f["past_pupil_slope"] = past_slope("pupil_mean", 1)
    f["past_log_gaze_sd"] = past_mean("log_gaze_sd", 1)
    f["past_blink_mean"] = past_mean("blink_count", 1)
    f["past_missing_mean"] = past_mean("missing_share", 1)
    # prev_ features of trials t-n+1 .. t describe trials t-n .. t-1 -> shift 0
    f["past_probe_mean"] = past_mean("prev_pupil_probe", 0)
    f["past_probe_slope"] = past_slope("prev_pupil_probe", 0)
    f["past_encoding_mean"] = past_mean("prev_pupil_encoding", 0)

    for c in ["pupil_mean", "pupil_slope", "missing_share", "blink_count", "gaze_sd_x"] + EYE_PREV + EYE_PAST:
        f[c] = f.groupby("session")[c].transform(running_z)
    f["pupil_mean_sq"] = f.pupil_mean ** 2
    return f


def add_labels(t, share, windows, min_valid):
    t = t.copy()
    t["resid"] = t.groupby("session", group_keys=False).apply(session_residual)
    # slow trial: only trials with a valid RT
    cut = t.groupby("session").resid.transform(lambda r: r.quantile(1 - share))
    t["slow_trial"] = (t.resid > cut).astype(float).where(t.resid.notna())
    # slow phase N: mean residual of trials t .. t+N-1
    for n in windows:
        g = t.groupby("session").resid
        fwd_mean = g.transform(lambda r: r[::-1].rolling(n, min_periods=1).mean()[::-1])
        fwd_valid = g.transform(lambda r: r.notna()[::-1].rolling(n, min_periods=n).sum()[::-1])
        ok = fwd_valid >= np.ceil(min_valid * n)                # full window and enough valid RTs
        m = fwd_mean.where(ok)
        cut = m.groupby(t.session).transform(lambda v: v.quantile(1 - share))
        t[f"slow_phase_{n}"] = (m > cut).astype(float).where(m.notna())
    return t


# ---------------------------------------------------------------- model

def make_model(seed):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed))


def loco_predictions(d, label, features, seed):
    """Held-out predicted probabilities for every row (leave one child out)."""
    pred = pd.Series(np.nan, index=d.index)
    for train, test in LeaveOneGroupOut().split(d, groups=d.subject):
        tr, te = d.iloc[train], d.iloc[test]
        model = make_model(seed).fit(tr[features], tr[label])
        pred.iloc[test] = model.predict_proba(te[features])[:, 1]
    return pred


def auroc_by(d, label, pred, key):
    out = {}
    for k, g in d.groupby(key):
        if g[label].nunique() == 2:
            out[k] = roc_auc_score(g[label], pred[g.index])
    return pd.Series(out)


# ---------------------------------------------------------------- output

def plot(child, path):
    labels = list(dict.fromkeys(child.label))
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 5), sharey=True)
    rng = np.random.default_rng(0)
    for ax, lab in zip(axes, labels):
        d = child[child.label == lab]
        for i, m in enumerate(MODELS):
            v = d[d.model == m]
            for g, color in [("Ctrl", "#257de0"), ("ADHD", "#f47230")]:   # per child: diagnosis
                w = v[v.diagnosis == g]
                ax.scatter(i + rng.uniform(-0.15, 0.15, len(w)), w.auroc, s=18, color=color,
                           edgecolor="white", linewidth=0.8, zorder=3,
                           label={"Ctrl": "Controls", "ADHD": "ADHD"}[g] if (i == 0 and lab == labels[0]) else None)
            ax.hlines(v.auroc.mean(), i - 0.28, i + 0.28, color="#191919", linewidth=2, zorder=4)
            ax.text(i, v.auroc.max() + 0.02, f"{v.auroc.mean():.3f}", ha="center", fontsize=9)
        ax.axhline(0.5, color="#999999", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(MODELS)), [m.replace(" + ", "\n+ ") for m in MODELS])
        ax.set_title(lab, loc="left", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("AUROC per child (leave-one-child-out; line = mean)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with exported files")
    ap.add_argument("--output", required=True, help="folder for the results")
    ap.add_argument("--slow-share", type=float, default=0.2)
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--min-valid-share", type=float, default=0.5,
                    help="slow phase: minimum share of trials with a valid RT in the window")
    ap.add_argument("--max-missing", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.output)

    t = add_labels(load_trials(a.input, out / "features_all_trials.tsv"),
                   a.slow_share, a.windows, a.min_valid_share)
    # (label column, past-window length)
    designs = [("error", 10), ("slow_trial", 10)] + [(f"slow_phase_{n}", n) for n in a.windows]
    names = {"error": "error (single trial)", "slow_trial": "slow trial"}
    names.update({f"slow_phase_{n}": f"slow phase {n}" for n in a.windows})

    child_rows, sess_rows, info = [], [], []
    feats_cache = {}
    for label, n in designs:
        if n not in feats_cache:
            feats_cache[n] = build_features(t, n)
        f = feats_cache[n]
        d = f[f[label].notna() & (t.missing_share <= a.max_missing)].copy()   # raw missing share
        d[label] = d[label].astype(int)
        d = d.reset_index(drop=True)
        pos = d.groupby("subject")[label].sum()
        info.append(dict(label=names[label], past_n=n, rows=len(d), positive_share=d[label].mean(),
                         children_below=int((pos < MIN_POSITIVE).sum()), children=d.subject.nunique(),
                         rows_per_group={g: int((d.group == g).sum()) for g in GROUPS}))
        sets = {"baseline": BASELINE, "eye": EYE_500 + EYE_PREV + EYE_PAST,
                "baseline + eye": BASELINE + EYE_500 + EYE_PREV + EYE_PAST}
        for m, cols in sets.items():
            pred = loco_predictions(d, label, cols, a.seed)
            ca = auroc_by(d, label, pred, "subject")
            sa = auroc_by(d, label, pred, "session")
            child_rows += [dict(label=names[label], model=m, subject=k, auroc=v) for k, v in ca.items()]
            sess_rows += [dict(label=names[label], model=m, session=k, auroc=v) for k, v in sa.items()]
            print(f"{names[label]:22s} {m:16s} child {ca.mean():.3f}  session {sa.mean():.3f}")

    sess_group = t.groupby("session").group.first()
    child_group = t.groupby("subject").group.agg(lambda g: "Ctrl" if (g == "Ctrl").all() else "ADHD")
    child = pd.DataFrame(child_rows)
    child["diagnosis"] = child.subject.map(child_group)
    sess = pd.DataFrame(sess_rows)
    sess["group"] = sess.session.map(sess_group)

    out.mkdir(parents=True, exist_ok=True)
    child.round(4).to_csv(out / "auroc_per_child.csv", index=False)
    sess.round(4).to_csv(out / "auroc_per_session.csv", index=False)
    plot(child, out / "rt_label.png")

    labels = [names[l] for l, _ in designs]
    lines = [
        f"Input: {a.input}",
        f"Valid RT: correct answer and RT >= {MIN_RT} ms; slow = top {a.slow_share:.0%} within the session",
        "Label residual: RT minus linear trend over the whole session",
        f"Slow phase: forward windows of {a.windows} trials (current trial included), "
        f"at least {a.min_valid_share:.0%} valid RTs, full window inside the session",
        "Feature residual (past_rt_resid): trend fitted on earlier trials only",
        "Eye features: running z-score per session (earlier trials only), clipped to +-5",
        f"Trials dropped: more than {a.max_missing:.0%} missing pupil data in the fixation window",
        "",
        "Rows per label:",
    ]
    for i in info:
        lines.append(f"  {i['label']:22s} past N = {i['past_n']:2d}  rows {i['rows']:5d}  positive {i['positive_share']:.1%}  "
                     f"children with < {MIN_POSITIVE} positive rows: {i['children_below']} of {i['children']}  "
                     f"rows per group {i['rows_per_group']}")
    lines += ["", "Mean AUROC per child (leave-one-child-out), Wilcoxon vs. 0.5:"]
    for lab in labels:
        lines.append(f"  {lab}")
        for m in MODELS:
            v = child[(child.label == lab) & (child.model == m)].auroc
            lines.append(f"    {m:16s} {v.mean():.3f} (SD {v.std():.3f})  above 0.5 for {(v > 0.5).sum()} of {len(v)}, "
                         f"p = {wilcoxon(v - 0.5).pvalue:.4f}")
        w = child[child.label == lab].pivot(index="subject", columns="model", values="auroc").dropna()
        diff = w["baseline + eye"] - w["baseline"]
        lines.append(f"    baseline + eye vs. baseline: {diff.mean():+.3f}, better for {(diff > 0).sum()} of {len(diff)}, "
                     f"p = {wilcoxon(diff).pvalue:.4f}")
    lines += ["", "Mean AUROC per session, by group (same held-out predictions):"]
    for lab in labels:
        lines.append(f"  {lab}")
        for g in GROUPS:
            v = sess[(sess.label == lab) & (sess.group == g)]
            lines.append(f"    {GROUP_NAMES[g]:20s} " + ", ".join(
                f"{m} {v[v.model == m].auroc.mean():.3f}" for m in MODELS) + f"  (n = {v.session.nunique()})")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print()
    print(text)


if __name__ == "__main__":
    main()
