"""Build the trial table (features + labels) from the exported dataset.

Usage:
    python bin/data_processing/version_1.py --input <EXPORT_DIR> --output <OUTPUT_DIR> \
        [--lapse-trials 5] [--lapse-min-errors 3] [--lapse-rule count|consecutive]

Input (from preprocessing/export_to_files.m):
    trials.csv, meta.csv, raw/session_XX.parquet

Output:
    trial_table.tsv   one row per trial, tab-separated (as expected by the downstream workflows):
                      67 sessions x 160 trials, minus the last lapse-trials - 1 trials of
                      each session, which have no complete label

Label (class)
    Looks at the next --lapse-trials trials (the current trial and the ones after it).
    A trial counts as an error if it was answered wrongly or not at all.
    --lapse-rule count        class = 1 if at least --lapse-min-errors of these trials
                              are errors (anywhere in the stretch). Default.
    --lapse-rule consecutive  class = 1 if at least --lapse-min-errors errors occur
                              in a row within these trials.
    Default: at least 3 errors in the next 5 trials (count).
    The eye features come from before the current trial, so the model predicts
    an upcoming stretch of errors. Stretches can cross the break between two blocks.

Columns of trial_table.tsv
    Identifiers (do not use as model features)
        class        label: 1 = attention lapse (see "Label" above), 0 = no lapse
        sample_id    child ID; the on- and off-medication sessions of a child share it
        trial        trial number within the session (1-160)
        session      session number (1-67); a child can have two sessions
        group        0 = control, 1 = ADHD off medication, 2 = ADHD on medication
    Outcome of the current trial (do not use as model features, the label is derived from them)
        perform      1 = correct, 0 = wrong, empty = no answer given
        rtime        reaction time in ms, empty = no answer given
        no_response  1 = no answer given
    Task (known before the trial starts)
        load         memory load: 1 = one dot per array (3 positions), 2 = two dots (6 positions)
        distractor   distractor type: 3 = neutral image, 4 = empty grid, 5 = task-related, 6 = emotional image
    Eye features (only data recorded before the trial starts)
        pupil_mean     mean pupil size in the 500 ms fixation before the trial (z-scored within session)
        pupil_slope    linear trend of pupil size in the same window (z per second)
        missing_share  share of samples without pupil data in the same window (blinks, tracking loss)
        blink_count    number of gaps in the pupil signal >= 50 ms in the 1500 ms before the trial
        gaze_sd_x      standard deviation of horizontal gaze position in the fixation window (pixels)
        gaze_sd_y      standard deviation of vertical gaze position in the fixation window (pixels)
    Previous trial (behaviour-only baseline)
        prev_error   1 = previous trial was wrong or unanswered
        prev_rt      reaction time of the previous trial in ms
    Eye features of the whole previous trial (still before the current trial starts)
        Pupil responses are relative to the pupil size before that trial (its pupil_mean),
        so they measure the reaction to the task, not the general level.
        prev_pupil_encoding  mean pupil response while the three memory arrays were shown
        prev_pupil_probe     largest pupil response 0.5-2 s after the probe appeared
                             (the question "was a dot here?"; cf. Wainstein et al. 2017)
        prev_missing_share   share of samples without pupil data during the previous trial
        prev_blink_count     number of gaps in the pupil signal >= 50 ms during the previous trial
        prev_gaze_sd_x       standard deviation of horizontal gaze while the arrays were shown
        prev_load            memory load of the previous trial (controls for task difficulty)
        prev_distractor      distractor type of the previous trial (the images differ in
                             brightness, which changes the pupil independently of attention)
        All prev_ features are empty for the first trial of a session and for the first trial
        after a break between blocks (more than 20 s since the previous trial started).

Missing values in the eye features occur when the whole pre-trial window was a blink
or tracking loss. gaze_sd_y is missing more often (~10% of trials) because vertical gaze
was not recorded reliably in some sessions (already the case in the original dataset).
"""
import argparse
import numpy as np
import pandas as pd

FIX_MS = 500     # fixation period directly before the first memory array
PRE_MS = 1500    # whole gap between previous trial and first memory array (~1533 ms)
BLINK_MIN_MS = 50
PROBE_WINDOW_MS = (500, 2000)  # window after probe onset for the pupil response
MAX_GAP_MS = 20000             # longer gap between two trial starts = break between blocks

GROUP_CODES = {"Ctrl": 0, "off-ADHD": 1, "on-ADHD": 2}

EYE_FEATURES = ["pupil_mean", "pupil_slope", "missing_share", "blink_count",
                "gaze_sd_x", "gaze_sd_y"]
PREV_TRIAL_EYE_FEATURES = ["prev_pupil_encoding", "prev_pupil_probe", "prev_missing_share",
                           "prev_blink_count", "prev_gaze_sd_x"]


def zero_runs(mask):
    """Lengths of consecutive True runs in a boolean array."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def lapse_label(errors, n, k, rule):
    """Label for each trial of one session, based on the next n trials (current one included).

    errors: 0/1 array, one value per trial in order.
    rule 'count': 1 if at least k of the n trials are errors.
    rule 'consecutive': 1 if there is a run of at least k errors in a row within the n trials.
    The last n - 1 trials get NaN because fewer than n trials follow.
    """
    errors = np.asarray(errors, dtype=int)
    labels = np.full(len(errors), np.nan)
    if len(errors) < n:
        return labels
    if rule == "count":
        # number of errors in each stretch of n trials
        labels[:len(errors) - n + 1] = np.convolve(errors, np.ones(n, dtype=int), "valid") >= k
    else:
        # run[j] = True if trials j .. j+k-1 are all errors
        run = np.convolve(errors, np.ones(k, dtype=int), "valid") == k
        # a stretch i .. i+n-1 contains such a run if one starts at i .. i+n-k
        windows = np.lib.stride_tricks.sliding_window_view(run, n - k + 1)
        labels[:len(errors) - n + 1] = windows.any(axis=1)
    return labels


def session_features(raw, session):
    """Eye features for each of the 160 trials of one session."""
    raw = raw[raw.time.notna()].reset_index(drop=True)
    pupil = raw.diameter.where(raw.diameter > 0)              # 0 = blink / tracking loss
    raw["pupil_z"] = (pupil - pupil.mean()) / pupil.std()     # normalise within session

    mem = raw.index[raw.event.isin([1, 2])]
    onsets = mem[::3]                                         # first of three memory arrays = trial start
    assert len(onsets) == 160, f"session {session}: {len(onsets)} trial onsets"

    events = raw.index[raw.event > 0]
    rows = []
    for k, i in enumerate(onsets):
        fix = raw.iloc[max(i - FIX_MS, 0):i]                  # fixation window
        pre = raw.iloc[max(i - PRE_MS, 0):i]                  # whole pre-trial gap
        valid = fix.pupil_z.notna()
        y = fix.pupil_z[valid].values
        runs = zero_runs(pre.pupil_z.isna().values)
        baseline = y.mean() if len(y) else np.nan

        # this trial itself: from the first memory array until the fixation of the next trial
        end = onsets[k + 1] - FIX_MS if k + 1 < len(onsets) else min(i + 8000, len(raw))
        trial_events = events[(events >= i) & (events < end)]
        codes = raw.event[trial_events]
        distractor = trial_events[codes.isin([3, 4, 5, 6]).values]
        probe = trial_events[(codes == 7).values]
        whole = raw.iloc[i:end]
        encoding = raw.iloc[i:distractor[0]] if len(distractor) else whole.iloc[:0]
        probe_win = (raw.iloc[probe[0] + PROBE_WINDOW_MS[0]:probe[0] + PROBE_WINDOW_MS[1]]
                     if len(probe) else whole.iloc[:0])

        rows.append(dict(
            session=session,
            trial=k + 1,
            onset_code=int(raw.event[i]),
            onset_time=raw.time[i],
            pupil_mean=baseline,
            pupil_slope=np.polyfit(np.arange(len(y)), y, 1)[0] * 1000 if len(y) > 50 else np.nan,  # z per second
            missing_share=1 - valid.mean(),
            blink_count=int((runs >= BLINK_MIN_MS).sum()),
            gaze_sd_x=fix.x[valid].std(),
            gaze_sd_y=fix.y[valid].std(),
            # features of this trial, used as prev_ features for the next trial
            own_pupil_encoding=(encoding.pupil_z.mean() - baseline
                                if encoding.pupil_z.notna().mean() > 0.5 else np.nan),
            own_pupil_probe=(probe_win.pupil_z.max() - baseline
                             if len(probe_win) and probe_win.pupil_z.notna().mean() > 0.5 else np.nan),
            own_missing_share=whole.pupil_z.isna().mean(),
            own_blink_count=int((zero_runs(whole.pupil_z.isna().values) >= BLINK_MIN_MS).sum()),
            own_gaze_sd_x=encoding.x[encoding.pupil_z.notna()].std(),
        ))
    f = pd.DataFrame(rows)

    # shift to the next trial; empty after a break between blocks
    after_break = f.onset_time.diff().isna() | (f.onset_time.diff() > MAX_GAP_MS)
    for name in PREV_TRIAL_EYE_FEATURES:
        f[name] = f["own_" + name[len("prev_"):]].shift(1).mask(after_break)
    f["after_break"] = after_break
    return f.drop(columns=[c for c in f.columns if c.startswith("own_")] + ["onset_time"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with exported files")
    ap.add_argument("--output", required=True, help="folder for the output tables")
    ap.add_argument("--lapse-trials", type=int, default=5,
                    help="number of trials (current + following) that are checked for errors")
    ap.add_argument("--lapse-min-errors", type=int, default=3,
                    help="minimum number of errors among these trials to count as a lapse")
    ap.add_argument("--lapse-rule", choices=["count", "consecutive"], default="count",
                    help="count: errors anywhere in the stretch; consecutive: errors in a row")
    a = ap.parse_args()
    if not 1 <= a.lapse_min_errors <= a.lapse_trials:
        ap.error("--lapse-min-errors must be between 1 and --lapse-trials")

    trials = pd.read_csv(f"{a.input}/trials.csv")
    trials.columns = trials.columns.str.lower()
    meta = pd.read_csv(f"{a.input}/meta.csv")[["session", "subject", "group"]]

    feats = pd.concat(
        session_features(pd.read_parquet(f"{a.input}/raw/session_{s:02d}.parquet"), s)
        for s in sorted(trials.session.unique()))

    t = trials.merge(feats, on=["session", "trial"]).merge(meta, on="session")
    assert (t.onset_code == t.load).all(), "trial alignment check failed"
    t = t.drop(columns=["onset_code", "corrresponse"])
    t = t.rename(columns={"subject": "sample_id"})
    t["group"] = t.group.map(GROUP_CODES)

    t = t.sort_values(["session", "trial"]).reset_index(drop=True)

    # outcome of each single trial
    t["no_response"] = t.perform.isna().astype(int)
    error = (t.perform != 1).astype(int)                      # 1 = wrong or no response
    t["perform"] = t.perform.astype("Int64")                  # integer, empty = no answer

    # behaviour-only baseline features (previous trial)
    t["prev_error"] = error.groupby(t.session).shift(1)
    t["prev_rt"] = t.groupby("session").rtime.shift(1)
    t["prev_load"] = t.groupby("session").load.shift(1).mask(t.after_break)
    t["prev_distractor"] = t.groupby("session").distractor.shift(1).mask(t.after_break)

    # label: look at the current trial and the following ones (within the session)
    n, k = a.lapse_trials, a.lapse_min_errors
    lapse = error.groupby(t.session).transform(lambda e: lapse_label(e.values, n, k, a.lapse_rule))
    t = t[lapse.notna()].copy()                               # last n - 1 trials have no complete label
    t["class"] = lapse[lapse.notna()].astype(int)

    # column order: label and identifiers first, then the rest
    t = t[["class", "sample_id", "trial", "session", "group",
           "perform", "rtime", "no_response", "load", "distractor"]
          + EYE_FEATURES + ["prev_error", "prev_rt"]
          + PREV_TRIAL_EYE_FEATURES + ["prev_load", "prev_distractor"]]

    t.to_csv(f"{a.output}/trial_table.tsv", sep="\t", index=False)
    print(f"trial_table: {t.shape}")


if __name__ == "__main__":
    main()
