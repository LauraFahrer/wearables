
"""
Build trial- and window-level datasets from exported eye-tracking data.

Usage:
    python build_tables.py --input <export_dir> --output <out_dir>
    python build_tables.py --input <export_dir> --output <out_dir> --window-size 10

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
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

FIX_MS = 500
PRE_MS = 1500
BLINK_MIN_MS = 50

FEATURE_COLUMNS = [
    "pupil_mean",
    "pupil_slope",
    "missing_share",
    "blink_count",
    "gaze_sd_x",
    "gaze_sd_y",
]


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def zero_runs(mask):
    """Return lengths of consecutive True runs."""

    diff = np.diff(np.r_[0, mask.astype(int), 0])

    return (
        np.where(diff == -1)[0]
        - np.where(diff == 1)[0]
    )


# ---------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------

def extract_session_features(raw, session):
    """
    Extract eye-tracking features for every trial in a session.

    Features are calculated from the fixation period directly
    before the first memory array.
    """

    raw = raw[raw.time.notna()].copy().reset_index(drop=True)

    # Normalize pupil diameter within session
    pupil = raw.diameter.where(raw.diameter > 0)

    raw["pupil_z"] = (
        (pupil - pupil.mean()) / pupil.std()
    )

    # Identify first memory-array onset of each trial
    memory_indices = raw.index[
        raw.event.isin([1, 2])
    ]

    onsets = memory_indices[::3]

    assert len(onsets) == 160, (
        f"Session {session}: expected 160 trials, "
        f"found {len(onsets)}"
    )

    features = []

    for trial, onset in enumerate(onsets, start=1):

        # Relevant time periods
        fixation = raw.iloc[
            max(onset - FIX_MS, 0):onset
        ]

        pre_trial = raw.iloc[
            max(onset - PRE_MS, 0):onset
        ]

        # Valid pupil measurements
        valid = fixation.pupil_z.notna()

        pupil_values = fixation.pupil_z[valid].values

        # Blink detection
        missing_runs = zero_runs(
            pre_trial.pupil_z.isna().values
        )

        features.append({

            "session": session,
            "Trial": trial,

            "onset_code": int(raw.event[onset]),

            "pupil_mean": (
                pupil_values.mean()
                if len(pupil_values) else np.nan
            ),

            "pupil_slope": (
                np.polyfit(
                    np.arange(len(pupil_values)),
                    pupil_values,
                    1
                )[0] * 1000
                if len(pupil_values) > 50 else np.nan
            ),

            "missing_share": 1 - valid.mean(),

            "blink_count": int(
                (missing_runs >= BLINK_MIN_MS).sum()
            ),

            "gaze_sd_x": fixation.x[valid].std(),

            "gaze_sd_y": fixation.y[valid].std(),
        })

    return pd.DataFrame(features)


def extract_all_features(input_dir, sessions):
    """Extract features for all sessions."""

    session_features = []

    for session in sorted(sessions):

        raw_path = (
            input_dir / "raw" / f"session_{session:02d}.parquet"
        )

        raw = pd.read_parquet(raw_path)

        features = extract_session_features(
            raw,
            session
        )

        session_features.append(features)

    return pd.concat(
        session_features,
        ignore_index=True
    )


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------

def load_data(input_dir):
    """Load trials and subject metadata."""

    trials = pd.read_csv(input_dir / "trials.csv")

    metadata = pd.read_csv(
        input_dir / "meta.csv"
    )[["session", "subject", "group"]]

    return trials, metadata

# ---------------------------------------------------------
# Layout
# ---------------------------------------------------------

def finalize_table(data):
    """Standardize column names, order and data types."""

    # Convert all column names to lowercase
    data.columns = data.columns.str.lower()

    # Convert selected columns to integer
    for column in ["perform", "prev_error"]:
        if column in data.columns:
            data[column] = data[column].astype("Int64")

    # Define column order
    first_columns = [
        "class",
        "sample_id",
        "trial",
        "session",
    ]

    # Keep only columns that actually exist
    first_columns = [
        column
        for column in first_columns
        if column in data.columns
    ]

    remaining_columns = [
        column
        for column in data.columns
        if column not in first_columns
    ]

    return data[first_columns + remaining_columns]


# ---------------------------------------------------------
# Trial-level dataset
# ---------------------------------------------------------

def build_trial_table(trials, metadata, features):
    """Build one row per trial with group as target label."""

    data = (
        trials
        .merge(features, on=["session", "Trial"])
        .merge(metadata, on="session")
    )

    # Verify trial alignment
    assert (data.onset_code == data.Load).all(), (
        "Trial alignment check failed."
    )

    data = data.drop(columns="onset_code")

    # Previous-trial features
    data["prev_error"] = (
        (data.Perform != 1)
        .astype(int)
        .where(data.Perform.notna())
        .groupby(data.session)
        .shift(1)
    )

    data["prev_rt"] = (
        data.groupby("session").Rtime.shift(1)
    )

    # Group is the target label
    GROUP_MAPPING = {
        "off-ADHD": 0,
        "on-ADHD": 1,
        "Ctrl": 2,
    }
    
    data["class"] = data["group"].map(GROUP_MAPPING)

    if data["class"].isna().any():
        raise ValueError("Unknown group label found.")

    data["class"] = data["class"].astype(int)

    data = data.drop(columns="group").rename(
        columns={"subject": "sample_id"}
    )

    return finalize_table(data)


# ---------------------------------------------------------
# Window-level dataset
# ---------------------------------------------------------

def build_window_table(trial_table, window_size):
    """
    Build one row per window.

    Numeric features are aggregated across all trials
    within the respective window.
    """

    data = trial_table.copy()

    data["window"] = (
        (data.trial - 1) // window_size
    )

    grouping = ["session", "window"]

    # Aggregate features
    aggregation = {

        "sample_id": "first",
        "class": "first",

        **{
            feature: "mean"
            for feature in FEATURE_COLUMNS
        },

        "prev_error": "mean",
        "prev_rt": "mean",

        "load": lambda x: (x == 2).mean(),
    }

    windows = (
        data
        .groupby(grouping)
        .agg(aggregation)
        .reset_index()
    )

    windows = windows.rename(
        columns={
            "load": "share_hard"
        }
    )

    # Verify that each session has only one group
    assert (
        windows.groupby("session")["class"].nunique() == 1
    ).all(), "Inconsistent group labels within session."

    return finalize_table(windows)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Build trial- and window-level datasets."
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Directory containing exported data."
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Directory for output tables."
    )

    parser.add_argument(
        "--window-size",
        type=int,
        default=10,
        help="Number of trials per window (default: 10)."
    )

    args = parser.parse_args()

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load data
    trials, metadata = load_data(args.input)

    # Extract features
    features = extract_all_features(
        args.input,
        trials.session.unique()
    )

    # Build datasets
    trial_table = build_trial_table(
        trials,
        metadata,
        features
    )

    window_table = build_window_table(
        trial_table,
        args.window_size
    )

    # Save datasets
    trial_table.to_csv(
        args.output / "trial_table.csv",
        index=False
    )

    window_table.to_csv(
        args.output / "window_table.csv",
        index=False
    )

    print(f"Trial table:  {trial_table.shape}")
    print(f"Window table: {window_table.shape}")


if __name__ == "__main__":
    main()
