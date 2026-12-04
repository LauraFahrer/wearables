"""Do slow responses cluster in time? Shuffle test for a reaction-time (RT) based lapse label.

Usage:
    python exploratory_analyses/rt_shuffle_test.py --input <EXPORT_DIR> --output <OUTPUT_DIR> \
        [--slow-share 0.2] [--detrend linear|rolling] [--error-rt exclude|include]

Input (from preprocessing/export_to_files.m):
    trials.csv, meta.csv

Steps
    1. Valid RT: correct trials only (--error-rt exclude, default) with RT >= --min-rt ms
       (faster responses are anticipations). Wrong answers can be included with
       --error-rt include. Trials without an answer have no RT and are never valid.
    2. Practice effect: children get faster during the session. The trend is removed per
       session from the valid RTs:
         linear   straight line fitted to RT over trial number (default)
         rolling  centred moving median over --rolling-window trials (follows slower drifts,
                  but also removes some of the clustering it should detect -> conservative)
       Residual = RT - trend.
    3. Slow response: valid trial whose value is in the top --slow-share of its session
       (raw RT for "before detrending", residual for "after detrending").
       Trials without a valid RT are "not slow" (they cannot be judged).
    4. Clustering: same window rules as for errors (lapse_label from version_1.py), applied
       to the 0/1 "slow" sequence. The valid trials are shuffled among the valid positions
       within each session (--shuffles times); trials without a valid RT stay in place, so
       the chance level has the same gaps as the real data. Shuffling keeps each session's number of slow trials but removes
       any clustering. ratio = real / shuffled share of windows that meet the rule.
       Before vs. after detrending shows how much of the clustering is the practice effect.
    5. Lag-1 autocorrelation of the residual RT per session (pairs of neighbouring trials
       that both have a valid RT), compared with the same value after shuffling.
       > 0 means a slow trial tends to be followed by another slow trial.

Output (in --output)
    summary.txt               settings and results
    rule_comparison.csv       one row per rule x detrending x group: real, chance, ratio
    autocorrelation.csv       lag-1 autocorrelation per session, real and shuffled
    rt_shuffle.png            real vs. chance per rule (before/after detrending, per group),
                              autocorrelation per session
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin" / "data_processing"))
from version_1 import lapse_label          # same window rules as the error label

# (rule, number of trials, minimum slow trials)
RULES = [("count", 5, 2), ("count", 5, 3), ("count", 5, 4),
         ("consecutive", 5, 2), ("consecutive", 5, 3)]
GROUPS = ["Ctrl", "off-ADHD", "on-ADHD"]
GROUP_NAMES = {"all": "All", "Ctrl": "Controls", "off-ADHD": "ADHD off medication",
               "on-ADHD": "ADHD on medication"}
GROUP_COLORS = {"Ctrl": "#257de0", "off-ADHD": "#f47230", "on-ADHD": "#00b894"}
MIN_SLOW = 10


def rule_name(rule, n, k):
    return f"≥{k} slow in {n}" if rule == "count" else f"{k} slow in a row (in {n})"


def detrend(rt, trial, how, window):
    """Residual RT of one session (NaN where RT is not valid)."""
    ok = rt.notna()
    trend = pd.Series(np.nan, index=rt.index)
    if how == "linear":
        fit = np.polyfit(trial[ok], rt[ok], 1)
        trend[ok] = np.polyval(fit, trial[ok])
    else:
        trend[ok] = rt[ok].rolling(window, center=True, min_periods=window // 3).median()
    return rt - trend


def slow_flags(values, share):
    """1 = valid value in the top `share` of the session, 0 otherwise (incl. invalid)."""
    cut = values.quantile(1 - share)
    return (values > cut).astype(int).where(values.notna(), 0)


def shuffle_valid(values, valid, rng):
    """Shuffle the values of valid trials among the valid positions; invalid trials stay in place."""
    out = values.copy()
    out[valid] = rng.permutation(values[valid])
    return out


def window_share(seqs, n, k, rule):
    labels = np.concatenate([lapse_label(s, n, k, rule) for s in seqs])
    return np.nanmean(labels)


def lag1(x):
    """Lag-1 autocorrelation over neighbouring pairs that are both valid."""
    a, b = x[:-1], x[1:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 10 else np.nan


def plot(rules, ac, path):
    names = [rule_name(r, n, k) for r, n, k in RULES]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # top: all sessions, real vs. chance, before/after detrending
    for ax, det in zip(axes[0], ["before", "after"]):
        d = rules[(rules.detrending == det) & (rules.group == "all")].set_index("rule_label").loc[names]
        w = 0.35
        ax.bar(x - w / 2, d.real_share * 100, w - 0.03, color="#333333", label="real order", zorder=3)
        ax.bar(x + w / 2, d.chance_share * 100, w - 0.03, color="#bbbbbb", label="shuffled (chance)", zorder=3,
               yerr=[(d.chance_share - d.chance_low) * 100, (d.chance_high - d.chance_share) * 100], capsize=3)
        for xi, real, ratio in zip(x, d.real_share * 100, d.ratio):
            ax.text(xi - w / 2, real + 0.8, f"×{ratio:.2f}", ha="center", fontsize=9)
        ax.set_title(f"All sessions, {det} detrending (× = real / chance)", loc="left", fontsize=10)
        ax.set_ylabel("Windows meeting the rule (%)")
        ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=8)
        ax.legend(frameon=False)
    top = max(a.get_ylim()[1] for a in axes[0])
    for a in axes[0]:
        a.set_ylim(0, top * 1.08)

    # bottom left: ratio to chance per group, after detrending (filled) vs. before (outline)
    ax = axes[1, 0]
    w = 0.26
    for i, g in enumerate(GROUPS):
        for det, style in [("before", dict(fill=False, edgecolor=GROUP_COLORS[g], linewidth=1.5)),
                           ("after", dict(color=GROUP_COLORS[g], alpha=0.9))]:
            d = rules[(rules.detrending == det) & (rules.group == g)].set_index("rule_label").loc[names]
            ax.bar(x + (i - 1) * w, d.ratio, w - 0.04, zorder=3 if det == "after" else 4,
                   label=f"{GROUP_NAMES[g]}" if det == "after" else None, **style)
    ax.axhline(1, color="#333333", linestyle="--", linewidth=1)
    ax.set_ylim(0.8, None)
    ax.set_ylabel("real / chance")
    ax.set_title("Per group: filled = after detrending, outline = before", loc="left", fontsize=10)
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.legend(frameon=False, fontsize=8)

    # bottom right: lag-1 autocorrelation per session, real vs. shuffled
    ax = axes[1, 1]
    rng = np.random.default_rng(0)
    for i, g in enumerate(GROUPS):
        d = ac[ac.group == g]
        for j, (col, mark) in enumerate([("shuffled", "o"), ("real", "o")]):
            xs = i * 3 + j + rng.uniform(-0.15, 0.15, len(d))
            ax.scatter(xs, d[col], s=22, color=GROUP_COLORS[g] if col == "real" else "#bbbbbb",
                       edgecolor="white", zorder=3)
            ax.hlines(d[col].mean(), i * 3 + j - 0.3, i * 3 + j + 0.3, color="#191919", linewidth=2, zorder=4)
    ax.axhline(0, color="#999999", linestyle="--", linewidth=1)
    ax.set_xticks([i * 3 + j for i in range(3) for j in range(2)],
                  [f"{g}\n{c}" for g in GROUPS for c in ("shuffled", "real")],
                  fontsize=8)
    ax.set_ylabel("lag-1 autocorrelation of residual RT")
    ax.set_title("Per session (line = mean); shuffled = mean over shuffles", loc="left", fontsize=10)

    for a in axes.flat:
        a.grid(axis="y", color="#eeeeee", zorder=0)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with exported files")
    ap.add_argument("--output", required=True, help="folder for summary and plot")
    ap.add_argument("--slow-share", type=float, default=0.2, help="top share of a session that counts as slow")
    ap.add_argument("--detrend", choices=["linear", "rolling"], default="linear")
    ap.add_argument("--rolling-window", type=int, default=21, help="trials in the moving median (rolling)")
    ap.add_argument("--error-rt", choices=["exclude", "include"], default="exclude",
                    help="exclude: only correct trials have a valid RT; include: wrong answers too")
    ap.add_argument("--min-rt", type=float, default=150, help="faster responses = anticipation, not valid")
    ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    trials = pd.read_csv(f"{a.input}/trials.csv")
    meta = pd.read_csv(f"{a.input}/meta.csv")[["session", "subject", "group"]]
    t = trials.merge(meta, on="session").sort_values(["session", "Trial"]).reset_index(drop=True)

    answered = t.Perform.notna()
    correct = t.Perform == 1
    anticip = t.Rtime < a.min_rt
    valid = (correct if a.error_rt == "exclude" else answered) & ~anticip
    t["rt"] = t.Rtime.where(valid)
    t["resid"] = t.groupby("session", group_keys=False).apply(
        lambda g: detrend(g.rt, g.Trial, a.detrend, a.rolling_window))
    t["slow_before"] = t.groupby("session").rt.transform(lambda v: slow_flags(v, a.slow_share))
    t["slow_after"] = t.groupby("session").resid.transform(lambda v: slow_flags(v, a.slow_share))

    rng = np.random.default_rng(a.seed)
    sessions = {s: g for s, g in t.groupby("session")}
    sess_group = t.groupby("session").group.first()

    # window rules: real vs. shuffled, per detrending and group
    rows = []
    for det in ["before", "after"]:
        col = f"slow_{det}"
        seqs = {s: g[col].values for s, g in sessions.items()}
        valid_pos = {s: g.rt.notna().values for s, g in sessions.items()}
        # one set of shuffles, used for every rule and group
        shuffled = [{s: shuffle_valid(v, valid_pos[s], rng) for s, v in seqs.items()}
                    for _ in range(a.shuffles)]
        for rule, n, k in RULES:
            for grp in ["all"] + GROUPS:
                ids = [s for s in seqs if grp == "all" or sess_group[s] == grp]
                real = window_share([seqs[s] for s in ids], n, k, rule)
                chance = np.array([window_share([sh[s] for s in ids], n, k, rule) for sh in shuffled])
                rows.append(dict(detrending=det, rule=rule, n_trials=n, min_slow=k,
                                 rule_label=rule_name(rule, n, k), group=grp, sessions=len(ids),
                                 real_share=real, chance_share=chance.mean(),
                                 chance_low=np.percentile(chance, 2.5), chance_high=np.percentile(chance, 97.5),
                                 ratio=real / chance.mean(), p_shuffle=(np.sum(chance >= real) + 1) / (len(chance) + 1)))
    rules = pd.DataFrame(rows)

    # lag-1 autocorrelation of residual RT per session
    ac_rows = []
    for s, g in sessions.items():
        r = g.resid.values.astype(float)
        sh = [lag1(shuffle_valid(r, np.isfinite(r), rng)) for _ in range(a.shuffles)]
        ac_rows.append(dict(session=s, subject=g.subject.iloc[0], group=g.group.iloc[0],
                            valid_rt=int(np.isfinite(r).sum()), real=lag1(r), shuffled=np.nanmean(sh),
                            raw_real=lag1(g.rt.values.astype(float))))
    ac = pd.DataFrame(ac_rows)

    slow_per_child = t.groupby("subject").slow_after.sum()

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rules.round(4).to_csv(out / "rule_comparison.csv", index=False)
    ac.round(4).to_csv(out / "autocorrelation.csv", index=False)
    plot(rules, ac, out / "rt_shuffle.png")

    detrend_text = ("linear: straight line fitted to RT over trial number, per session"
                    if a.detrend == "linear" else
                    f"rolling: centred moving median over {a.rolling_window} trials, per session")
    error_text = ("only correct trials have a valid RT; wrong and unanswered trials count as 'not slow' "
                  "(cannot be judged) and stay in place when shuffling (only valid RTs are shuffled)" if a.error_rt == "exclude" else
                  "correct and wrong answers have a valid RT; unanswered trials count as 'not slow'")
    lines = [
        f"Input: {a.input}",
        f"Sessions: {t.session.nunique()}, children: {t.subject.nunique()}, trials: {len(t)}",
        f"Detrending: {detrend_text}",
        f"RT of wrong / unanswered trials: {error_text}",
        f"Anticipations: RT < {a.min_rt:.0f} ms not valid ({int((anticip & answered).sum())} trials)",
        f"Valid RTs: {int(t.rt.notna().sum())} of {len(t)} trials ({t.rt.notna().mean():.0%})",
        f"Slow response: top {a.slow_share:.0%} of valid trials within the session "
        f"(raw RT before detrending, residual after)",
        f"Shuffles: {a.shuffles} (valid trials shuffled among valid positions, within each session)",
        f"Children with fewer than {MIN_SLOW} slow trials (after detrending): "
        f"{int((slow_per_child < MIN_SLOW).sum())} of {len(slow_per_child)}",
        "",
        "Practice effect: mean RT change per 100 trials (linear fit, valid RTs): "
        + ", ".join(f"{GROUP_NAMES[g]} {v:+.0f} ms" for g, v in
                    t.dropna(subset=["rt"]).groupby("group").apply(
                        lambda d: np.mean([np.polyfit(x.Trial, x.rt, 1)[0] * 100
                                           for _, x in d.groupby("session")])).items()),
        "",
        "Window rules: share of windows meeting the rule, real vs. chance (95% range), ratio, p (shuffle)",
    ]
    for det in ["before", "after"]:
        lines.append(f"  {det} detrending")
        for _, r in rules[rules.detrending == det].iterrows():
            lines.append(f"    {r.rule_label:24s} {GROUP_NAMES[r.group]:20s} real {r.real_share:6.1%}  "
                         f"chance {r.chance_share:6.1%} [{r.chance_low:.1%}, {r.chance_high:.1%}]  "
                         f"×{r.ratio:.2f}  p = {r.p_shuffle:.3f}")
    lines += ["", "Lag-1 autocorrelation per session (mean over sessions), Wilcoxon real vs. shuffled:"]
    for grp in ["all"] + GROUPS:
        d = ac if grp == "all" else ac[ac.group == grp]
        d = d.dropna(subset=["real", "shuffled"])
        p = wilcoxon(d.real, d.shuffled).pvalue
        lines.append(f"  {GROUP_NAMES[grp]:20s} residual {d.real.mean():+.3f}  shuffled {d.shuffled.mean():+.3f}  "
                     f"raw RT {d.raw_real.mean():+.3f}  higher than shuffled in {(d.real > d.shuffled).sum()} "
                     f"of {len(d)} sessions, p = {p:.4f}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
