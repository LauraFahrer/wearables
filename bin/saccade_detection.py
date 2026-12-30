"""
Detect saccades in the raw gaze data and count them per session.

Usage (from the main project folder):
    python bin/saccade_detection.py                    all sessions, saves the tables
    python bin/saccade_detection.py --plot 60 24       only show session 60, trial 24

Output:
    saccades.csv             one row per saccade
    saccades_per_session.csv one row per session, with these measures:
        good_share       share of trial time with usable gaze data
        speed_limit      speed limit of this session (high = noisy recording)
        large_rate       large saccades per second
        micro_rate       microsaccades per second, only while no dots or images are shown
        fixation_ms      median time between two large saccades in the same trial
        quality_ok       False = too much missing data or too noisy
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

BLINK_PAD = 100         # ms removed before and after each blink

DISTANCE_CM = 60        # eye to screen, from the dataset paper
SCREEN_WIDTH_PX = 1920  # from the dataset paper
SCREEN_WIDTH_CM = 53.1  # ASSUMPTION: 24-inch screen, not given in the paper
SMOOTH_MS = 11          # length of the moving average

SPEED_FACTOR = 5        # a saccade must be this many times faster than the typical speed
MIN_DURATION = 8        # ms, anything shorter is treated as noise
MAX_PAUSE = 20          # ms, fast stretches closer together than this count as one saccade

LARGE_DEG = 1.0         # from this size on, a saccade is "large"
MICRO_DEG = 0.3         # smaller than this cannot be measured reliably
TRIAL_START = -500      # ms, relative to the first dot array
TRIAL_END = 5400

# times without dots or images (ms): fixation cross and the pause after each dot array
QUIET_TIMES = [(-500, 0), (750, 1300), (2050, 2600), (3350, 3900)]

# quality limits (our choice)
MIN_GOOD_SHARE = 0.7
MAX_SPEED_LIMIT = 40


# ---------------------------------------------------------
# Step 1: load one session
# ---------------------------------------------------------

def load_session(path):
    """Load the raw data and find the start of each trial."""
    raw = pd.read_parquet(path)
    raw = raw[raw.time.notna()].reset_index(drop=True)

    # event codes 1 and 2 mark a dot array; each trial has 3,
    # so every third one is the start of a trial
    array_rows = raw.index[raw.event.isin([1, 2])]
    trial_starts = array_rows[::3]
    return raw, trial_starts


# ---------------------------------------------------------
# Step 2: remove blinks
# ---------------------------------------------------------

def remove_blinks(raw):
    """Leave gaze empty during blinks and 100 ms before and after."""
    lost = ~(raw.diameter > 0) | raw.x.isna() | raw.y.isna()
    window = 2 * BLINK_PAD + 1
    near_blink = lost.rolling(window, center=True, min_periods=1).max() == 1

    raw["x_clean"] = raw.x.where(~near_blink)
    raw["y_clean"] = raw.y.where(~near_blink)
    return raw


# ---------------------------------------------------------
# Step 3: convert pixels to degrees and compute speed
# ---------------------------------------------------------

def compute_speed(raw):
    """Add gaze position in degrees and speed in degrees per second."""
    cm_per_degree = DISTANCE_CM * np.tan(np.radians(1))
    px_per_degree = cm_per_degree * SCREEN_WIDTH_PX / SCREEN_WIDTH_CM

    # the moving average reduces noise
    raw["x_deg"] = (raw.x_clean / px_per_degree).rolling(SMOOTH_MS, center=True).mean()
    raw["y_deg"] = (raw.y_clean / px_per_degree).rolling(SMOOTH_MS, center=True).mean()

    seconds = raw.time.diff() / 1000
    speed_x = raw.x_deg.diff() / seconds
    speed_y = raw.y_deg.diff() / seconds
    raw["speed"] = np.sqrt(speed_x**2 + speed_y**2)
    return raw


# ---------------------------------------------------------
# Step 4: mark fast stretches as saccades
# ---------------------------------------------------------

def find_saccades(raw):
    """Return the first and last row of each saccade, and the speed limit."""
    speed_limit = SPEED_FACTOR * raw.speed.median()
    fast_rows = raw.index[raw.speed > speed_limit].to_series()

    # a new saccade starts when the pause since the last fast sample is long enough
    saccade_number = (fast_rows.diff() > MAX_PAUSE).cumsum()
    saccades = fast_rows.groupby(saccade_number).agg(start="min", end="max")
    saccades["duration"] = saccades.end - saccades.start + 1
    saccades = saccades[saccades.duration >= MIN_DURATION]

    # remove saccades that are cut off by a blink, because their size is unknown
    speed = raw.speed.to_numpy()
    before = speed[(saccades.start - 1).clip(lower=0)]
    after = speed[(saccades.end + 1).clip(upper=len(raw) - 1)]
    complete = ~np.isnan(before) & ~np.isnan(after)
    return saccades[complete].reset_index(drop=True), speed_limit


# ---------------------------------------------------------
# Step 5: measure size, split large and micro, count
# ---------------------------------------------------------

def is_quiet(time_in_trial):
    """True while neither dots nor images are shown."""
    quiet = np.zeros(len(time_in_trial), dtype=bool)
    for begin, end in QUIET_TIMES:
        quiet |= (time_in_trial >= begin) & (time_in_trial < end)
    return quiet


def measure_saccades(raw, saccades, trial_starts):
    """Add size, trial, time in the trial and type to each saccade."""
    x, y = raw.x_deg.to_numpy(), raw.y_deg.to_numpy()

    # size = straight distance between start and end point (Pythagoras)
    saccades["size_deg"] = np.sqrt(
        (x[saccades.end] - x[saccades.start]) ** 2
        + (y[saccades.end] - y[saccades.start]) ** 2
    )

    # find the trial each saccade belongs to; drop saccades between trials
    starts = np.asarray(trial_starts)
    trial = np.searchsorted(starts + TRIAL_START, saccades.start, side="right")
    saccades["trial"] = trial
    saccades = saccades[saccades.trial > 0].copy()
    saccades["time_in_trial"] = saccades.start - starts[saccades.trial - 1]
    saccades = saccades[saccades.time_in_trial < TRIAL_END].copy()

    # split by size, and count small ones only in the quiet times
    large = saccades.size_deg >= LARGE_DEG
    small = (saccades.size_deg >= MICRO_DEG) & ~large
    quiet = is_quiet(saccades.time_in_trial.to_numpy())
    saccades["type"] = "other"
    saccades.loc[large, "type"] = "large"
    saccades.loc[small & quiet, "type"] = "micro"
    return saccades


def summarise_session(raw, saccades, trial_starts, speed_limit):
    """Compute the measures for one session."""
    # count the seconds with usable data
    good = raw.speed.notna().to_numpy()
    good_ms, quiet_ms = 0, 0
    time_in_trial = np.arange(TRIAL_START, TRIAL_END)
    quiet = is_quiet(time_in_trial)
    for start in trial_starts:
        rows = start + time_in_trial
        inside = (rows >= 0) & (rows < len(raw))
        good_ms += good[rows[inside]].sum()
        quiet_ms += good[rows[inside & quiet]].sum()

    # time from the end of one large saccade to the start of the next one
    # in the same trial, only if there is no blink in between
    large = saccades[saccades.type == "large"]
    fixations = []
    for _, group in large.groupby("trial"):
        for end, next_start in zip(group.end[:-1], group.start[1:]):
            if good[end:next_start].all():
                fixations.append(next_start - end)

    good_share = good_ms / (len(trial_starts) * len(time_in_trial))
    return {
        "good_share": good_share,
        "speed_limit": speed_limit,
        "large_rate": len(large) / (good_ms / 1000),
        "micro_rate": (saccades.type == "micro").sum() / (quiet_ms / 1000),
        "fixation_ms": np.median(fixations),
        "quality_ok": good_share >= MIN_GOOD_SHARE and speed_limit <= MAX_SPEED_LIMIT,
    }


# ---------------------------------------------------------
# Plot one trial
# ---------------------------------------------------------

def plot_trial(raw, saccades, trial_starts, speed_limit, trial_number):
    """Show gaze position and speed of one trial, with saccades shaded."""
    start = trial_starts[trial_number - 1]
    trial = raw.iloc[max(start + TRIAL_START, 0) : start + TRIAL_END]
    time = trial.index - start

    fig, (ax_position, ax_speed) = plt.subplots(2, 1, sharex=True, figsize=(9, 7))
    ax_position.plot(time, trial.x_clean, label="x (horizontal)")
    ax_position.plot(time, trial.y_clean, label="y (vertical)")
    ax_position.set_ylabel("Gaze position (pixels)")
    ax_speed.plot(time, trial.speed, color="black")
    ax_speed.axhline(speed_limit, color="black", linestyle="--", label="speed limit")
    ax_speed.set_ylabel("Speed (degrees per second)")
    ax_speed.set_xlabel("Time from first dot array (ms)")

    colours = {"large": "red", "micro": "green", "other": "grey"}
    in_trial = saccades[saccades.trial == trial_number]
    for row in in_trial.itertuples():
        for ax in (ax_position, ax_speed):
            ax.axvspan(row.time_in_trial, row.time_in_trial + row.duration,
                       color=colours[row.type], alpha=0.3)
    for name, colour in colours.items():
        ax_position.axvspan(np.nan, np.nan, color=colour, alpha=0.3, label=name)
    ax_position.legend()
    ax_speed.legend()

    print(in_trial[["time_in_trial", "duration", "size_deg", "type"]].round(2).to_string(index=False))
    plt.show()


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def process_session(path):
    """Run steps 1 to 5 for one session."""
    raw, trial_starts = load_session(path)
    raw = compute_speed(remove_blinks(raw))
    if raw.speed.notna().sum() == 0:
        return None     # no usable gaze, for example no vertical position
    saccades, speed_limit = find_saccades(raw)
    saccades = measure_saccades(raw, saccades, trial_starts)
    return raw, saccades, trial_starts, speed_limit


def main():
    parser = argparse.ArgumentParser(description="Detect saccades in the raw gaze data.")
    parser.add_argument("--input", type=Path, default=Path("data/pupil_adhd_data/export"))
    parser.add_argument("--output", type=Path, default=Path("analyses/saccades"))
    parser.add_argument("--plot", nargs=2, type=int, metavar=("SESSION", "TRIAL"))
    args = parser.parse_args()

    if args.plot:
        session, trial = args.plot
        result = process_session(args.input / "raw" / f"session_{session:02d}.parquet")
        if result is None:
            print("This session has no usable gaze data.")
        else:
            plot_trial(*result, trial)
        return

    meta = pd.read_csv(args.input / "meta.csv")[["session", "subject", "group", "age"]]
    all_saccades, rows = [], []
    for session in meta.session:
        result = process_session(args.input / "raw" / f"session_{session:02d}.parquet")
        if result is None:
            print(f"Session {session}: skipped, no usable gaze data")
            continue
        raw, saccades, trial_starts, speed_limit = result
        saccades.insert(0, "session", session)
        all_saccades.append(saccades.drop(columns=["start", "end"]))
        rows.append({"session": session,
                     **summarise_session(raw, saccades, trial_starts, speed_limit)})

    args.output.mkdir(parents=True, exist_ok=True)
    per_session = meta.merge(pd.DataFrame(rows), on="session")
    per_session.round(3).to_csv(args.output / "saccades_per_session.csv", index=False)
    pd.concat(all_saccades).round(3).to_csv(args.output / "saccades.csv", index=False)

    good = per_session[per_session.quality_ok]
    print(f"\nMedian per group ({len(good)} sessions with good quality):")
    print(good.groupby("group")[["large_rate", "micro_rate", "fixation_ms"]].median().round(2))


if __name__ == "__main__":
    main()
