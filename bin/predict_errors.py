"""
Do the eyes give a warning before a child makes a mistake?
Uses the saccades in one trial to predict an error in the NEXT trial.

Run saccade_detection.py first, then (from the main project folder):
    python bin/predict_errors.py

Output (in analyses/error_prediction):
    trials.csv    one row per trial: error yes/no and the measures from the trial before
    results.csv   AUROC of each model, averaged over the children
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from saccade_detection import TRIAL_END, TRIAL_START, process_session

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

EXPORT_DIR = Path("data/pupil_adhd_data/export")
SACCADES_FILE = Path("analyses/saccades/saccades_per_session.csv")
OUTPUT_DIR = Path("analyses/error_prediction")

MIN_GOOD_MS = 2000      # a trial needs at least 2 s of usable gaze data
MAX_GAP_MS = 20000      # longer gap between two trials = break, so "before" means nothing

BEHAVIOUR = ["load", "trial", "prev_error", "prev_rt"]
EYES = ["prev_fixation_ms", "prev_saccade_rate"]
MODELS = {"behaviour": BEHAVIOUR, "eyes": EYES, "behaviour + eyes": BEHAVIOUR + EYES}


# ---------------------------------------------------------
# Step 1: measure the saccades in every single trial
# ---------------------------------------------------------

def measure_trials(session):
    """Return fixation time and saccade rate of each trial in one session."""
    path = EXPORT_DIR / "raw" / f"session_{session:02d}.parquet"
    raw, saccades, trial_starts, _ = process_session(path)
    good = raw.speed.notna().to_numpy()
    large = saccades[saccades.type == "large"]

    rows = []
    for number, start in enumerate(trial_starts, start=1):
        good_ms = good[max(start + TRIAL_START, 0) : start + TRIAL_END].sum()
        row = {"session": session, "trial": number, "start_ms": raw.time[start]}
        if good_ms >= MIN_GOOD_MS:
            in_trial = large[large.trial == number]
            row["saccade_rate"] = len(in_trial) / (good_ms / 1000)
            # time between two large saccades, only without a blink in between
            fixations = [next_start - end
                         for end, next_start in zip(in_trial.end[:-1], in_trial.start[1:])
                         if good[end:next_start].all()]
            if fixations:
                row["fixation_ms"] = np.mean(fixations)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Step 2: combine each trial with the measures from the trial before
# ---------------------------------------------------------

def build_table(per_session):
    """One row per trial. All eye measures come from the previous trial."""
    eyes = pd.concat([measure_trials(session) for session in per_session.session])
    trials = pd.read_csv(EXPORT_DIR / "trials.csv")
    trials.columns = trials.columns.str.lower()
    table = trials.merge(eyes, on=["session", "trial"])
    table = table.merge(per_session[["session", "subject", "group", "quality_ok"]], on="session")
    table["error"] = (table.perform != 1).astype(int)      # wrong or no answer

    # move the values of each trial to the trial after it
    by_session = table.groupby("session")
    table["prev_error"] = by_session.error.shift(1)
    table["prev_rt"] = by_session.rtime.shift(1)
    table["prev_fixation_ms"] = by_session.fixation_ms.shift(1)
    table["prev_saccade_rate"] = by_session.saccade_rate.shift(1)

    # remove the first trial of a session, trials after a break, and trials without eye data
    gap = by_session.start_ms.diff()
    return table[(gap < MAX_GAP_MS) & table.prev_saccade_rate.notna()].copy()


def compare_with_own_average(table):
    """Express reaction time and eye measures relative to the child's own average."""
    table = table.copy()
    for name in ["prev_rt"] + EYES:
        by_session = table.groupby("session")[name]
        table[name] = (table[name] - by_session.transform("mean")) / by_session.transform("std")
        table[name] = table[name].fillna(0)      # missing = average
    return table


# ---------------------------------------------------------
# Step 3: simple comparison, before errors vs. before correct answers
# ---------------------------------------------------------

def compare_before_errors(table):
    """Compare the measures before errors with those before correct answers, within each child."""
    for name in EYES:
        means = table.groupby(["subject", "error"])[name].mean().unstack().dropna()
        p = wilcoxon(means[1], means[0]).pvalue
        print(f"  {name:18s} before correct {means[0].mean():7.2f}   "
              f"before error {means[1].mean():7.2f}   p = {p:.3f}")


# ---------------------------------------------------------
# Step 4: prediction
# ---------------------------------------------------------

def auroc_per_child(table, features):
    """Train on all other children, test on the one left out. Return one AUROC per child."""
    model = make_pipeline(StandardScaler(), LogisticRegression())
    probability = cross_val_predict(model, table[features], table.error, groups=table.subject,
                                    cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
    data = table.assign(probability=probability)

    # AUROC within each session, then the average if a child has two sessions
    scores = [{"subject": subject, "auroc": roc_auc_score(d.error, d.probability)}
              for (subject, _), d in data.groupby(["subject", "session"]) if d.error.nunique() == 2]
    return pd.DataFrame(scores).groupby("subject").auroc.mean()


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    table = build_table(pd.read_csv(SACCADES_FILE))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["session", "subject", "group", "quality_ok", "error"] + BEHAVIOUR + EYES
    table[columns].round(3).to_csv(OUTPUT_DIR / "trials.csv", index=False)

    results = []
    for selection, data in {"good quality": table[table.quality_ok], "all sessions": table}.items():
        print(f"\n{selection}: {data.subject.nunique()} children, {len(data)} trials, "
              f"{data.error.mean():.0%} errors")
        compare_before_errors(data)

        scores = {name: auroc_per_child(compare_with_own_average(data), features)
                  for name, features in MODELS.items()}
        for name, auroc in scores.items():
            p = wilcoxon(auroc - 0.5).pvalue
            print(f"  {name:18s} AUROC {auroc.mean():.3f}   (p compared with guessing = {p:.3f})")
            results.append({"sessions": selection, "model": name, "auroc": auroc.mean(),
                            "sd_between_children": auroc.std(), "p_vs_guessing": p})
        gain = scores["behaviour + eyes"] - scores["behaviour"]
        print(f"  Gain from adding the eyes: {gain.mean():+.3f}   (p = {wilcoxon(gain).pvalue:.3f})")

    pd.DataFrame(results).round(3).to_csv(OUTPUT_DIR / "results.csv", index=False)


if __name__ == "__main__":
    main()
