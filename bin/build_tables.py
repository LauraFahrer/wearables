"""Build trial- and window-level tables (features + labels) from the exported dataset.

Usage:
    python build_tables.py --input <EXPORT_DIR> --output <OUTPUT_DIR> [--window-size 10]

Input (from preprocessing/export_to_files.m):
    trials.csv, meta.csv, raw/session_XX.parquet

Output:
    trial_table.csv   one row per trial (67 sessions x 160 trials = 10,720 rows)
    window_table.csv  one row per window of --window-size trials

Columns of trial_table.csv
    Identifiers (do not use as model features)
        class        label: 1 = wrong answer or no answer, 0 = correct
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
    Other
        window       window number within the session (links to window_table.csv)

Columns of window_table.csv
        class        1 = more errors in this window than in the session's median window
        sample_id, session, group, window   as above
        n_errors     number of wrong or unanswered trials in the window
        share_hard   share of trials in the window with load 2 (the harder condition)
        eye features and previous-trial features of the window's first trial (see above)

Missing values in the eye features occur when the whole pre-trial window was a blink
or tracking loss. In the window table they are more frequent because every second window
starts at the beginning of a block, right after the break and recalibration.
"""
import argparse
import numpy as np
import pandas as pd

FIX_MS = 500     # fixation period directly before the first memory array
PRE_MS = 1500    # whole gap between previous trial and first memory array (~1533 ms)
BLINK_MIN_MS = 50

GROUP_CODES = {"Ctrl": 0, "off-ADHD": 1, "on-ADHD": 2}

EYE_FEATURES = ["pupil_mean", "pupil_slope", "missing_share", "blink_count",
                "gaze_sd_x", "gaze_sd_y"]


def zero_runs(mask):
    """Lengths of consecutive True runs in a boolean array."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def session_features(raw, session):
    """Eye features for each of the 160 trials of one session."""
    raw = raw[raw.time.notna()].reset_index(drop=True)
    pupil = raw.diameter.where(raw.diameter > 0)              # 0 = blink / tracking loss
    raw["pupil_z"] = (pupil - pupil.mean()) / pupil.std()     # normalise within session

    mem = raw.index[raw.event.isin([1, 2])]
    onsets = mem[::3]                                         # first of three memory arrays = trial start
    assert len(onsets) == 160, f"session {session}: {len(onsets)} trial onsets"

    rows = []
    for k, i in enumerate(onsets):
        fix = raw.iloc[max(i - FIX_MS, 0):i]                  # fixation window
        pre = raw.iloc[max(i - PRE_MS, 0):i]                  # whole pre-trial gap
        valid = fix.pupil_z.notna()
        y = fix.pupil_z[valid].values
        runs = zero_runs(pre.pupil_z.isna().values)
        rows.append(dict(
            session=session,
            trial=k + 1,
            onset_code=int(raw.event[i]),
            pupil_mean=y.mean() if len(y) else np.nan,
            pupil_slope=np.polyfit(np.arange(len(y)), y, 1)[0] * 1000 if len(y) > 50 else np.nan,  # z per second
            missing_share=1 - valid.mean(),
            blink_count=int((runs >= BLINK_MIN_MS).sum()),
            gaze_sd_x=fix.x[valid].std(),
            gaze_sd_y=fix.y[valid].std(),
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with exported files")
    ap.add_argument("--output", required=True, help="folder for the output tables")
    ap.add_argument("--window-size", type=int, default=10)
    a = ap.parse_args()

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

    # trial-level labels
    t["no_response"] = t.perform.isna().astype(int)
    t["class"] = (t.perform != 1).astype(int)                 # wrong or no response
    t["perform"] = t.perform.astype("Int64")                  # integer, empty = no answer
    t["prev_error"] = t.groupby("session")["class"].shift(1)  # behaviour-only baseline feature
    t["prev_rt"] = t.groupby("session").rtime.shift(1)

    # window-level labels: windows never cross 20-trial blocks if size divides 20
    n = a.window_size
    t["window"] = (t.trial - 1) // n
    w = (t.groupby(["session", "window"])
          .agg(sample_id=("sample_id", "first"), group=("group", "first"),
               n_errors=("class", "sum"), share_hard=("load", lambda x: (x == 2).mean()))
          .reset_index())
    # lapse window = more errors than this session's median window (relative to the child)
    w["class"] = (w.n_errors > w.groupby("session").n_errors.transform("median")).astype(int)
    # features of the window = pre-trial features of its first trial
    first = t[(t.trial - 1) % n == 0][["session", "window"] + EYE_FEATURES + ["prev_error", "prev_rt"]]
    w = w.merge(first, on=["session", "window"])

    # column order: label and identifiers first, then the rest
    t = t[["class", "sample_id", "trial", "session", "group",
           "perform", "rtime", "no_response", "load", "distractor"]
          + EYE_FEATURES + ["prev_error", "prev_rt", "window"]]
    w = w[["class", "sample_id", "window", "session", "group", "n_errors", "share_hard"]
          + EYE_FEATURES + ["prev_error", "prev_rt"]]

    t.to_csv(f"{a.output}/trial_table.csv", index=False)
    w.to_csv(f"{a.output}/window_table.csv", index=False)
    print(f"trial_table: {t.shape}, window_table: {w.shape}")


if __name__ == "__main__":
    main()
