"""
Can we tell children with ADHD (off medication) from controls?
Compares simple classifiers that use behaviour, fixation time, or both.

Run saccade_detection.py first, then (from the main project folder):
    python bin/classify_groups.py

Output:
    analyses/group_classifier/results.csv   AUROC of each classifier with its 95% range
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

TRIALS_FILE = Path("data/pupil_adhd_data/export/trials.csv")
SACCADES_FILE = Path("analyses/saccades/saccades_per_session.csv")
OUTPUT_DIR = Path("analyses/group_classifier")

FEATURE_SETS = {
    "age only (check)": ["age"],
    "behaviour": ["error_rate", "rt_sd"],
    "fixation time": ["fixation_ms"],
    "behaviour + fixation time": ["error_rate", "rt_sd", "fixation_ms"],
}
FOLDS = 5        # the children are split into 5 parts
REPEATS = 50     # the split is random, so we repeat it and take the average
BOOTSTRAPS = 2000


# ---------------------------------------------------------
# Step 1: build one table with one row per child
# ---------------------------------------------------------

def load_table():
    """Combine behaviour and saccade measures, without the on-medication sessions."""
    trials = pd.read_csv(TRIALS_FILE)
    trials["error"] = trials.Perform != 1      # wrong or no answer
    behaviour = trials.groupby("session").agg(
        error_rate=("error", "mean"),
        rt_sd=("Rtime", "std"),                # how much the reaction time varies
    ).reset_index()

    table = pd.read_csv(SACCADES_FILE).merge(behaviour, on="session")
    table = table[table.group != "on-ADHD"].reset_index(drop=True)
    table["adhd"] = (table.group == "off-ADHD").astype(int)

    # every child may appear only once, otherwise it could be in training and test data
    assert table.subject.is_unique
    return table


# ---------------------------------------------------------
# Step 2: train and test the classifier
# ---------------------------------------------------------

def predict(table, features):
    """Return the predicted ADHD probability of each child, one row per repeat."""
    # put all features on the same scale, then fit a logistic regression
    model = make_pipeline(StandardScaler(), LogisticRegression())
    predictions = []
    for repeat in range(REPEATS):
        # train on 4 parts, test on the 5th, until each child was tested once
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=repeat)
        probability = cross_val_predict(model, table[features], table.adhd,
                                        cv=folds, method="predict_proba")[:, 1]
        predictions.append(probability)
    return np.array(predictions)


# ---------------------------------------------------------
# Step 3: measure how good it is
# ---------------------------------------------------------

def auroc_with_range(predictions, is_adhd):
    """
    AUROC: take one child with ADHD and one control. How often does the child
    with ADHD get the higher probability? 0.5 = guessing, 1.0 = always.
    """
    adhd = predictions[:, is_adhd]
    control = predictions[:, ~is_adhd]

    # compare every child with ADHD to every control, averaged over the repeats
    higher = adhd[:, :, None] > control[:, None, :]
    equal = adhd[:, :, None] == control[:, None, :]
    wins = (higher + 0.5 * equal).mean(axis=0)

    # 95% range: draw the children again at random and see how much the AUROC changes
    rng = np.random.default_rng(0)
    values = []
    for _ in range(BOOTSTRAPS):
        rows = rng.integers(0, wins.shape[0], wins.shape[0])
        columns = rng.integers(0, wins.shape[1], wins.shape[1])
        values.append(wins[rows][:, columns].mean())
    low, high = np.percentile(values, [2.5, 97.5])
    return wins.mean(), low, high


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    table = load_table()
    selections = {"good quality": table[table.quality_ok], "all sessions": table}

    rows = []
    for selection, data in selections.items():
        is_adhd = (data.adhd == 1).to_numpy()
        print(f"\n{selection}: {is_adhd.sum()} ADHD off medication, {(~is_adhd).sum()} controls")
        for name, features in FEATURE_SETS.items():
            auroc, low, high = auroc_with_range(predict(data, features), is_adhd)
            print(f"  {name:27s} AUROC {auroc:.2f}  (95% range {low:.2f} to {high:.2f})")
            rows.append({"sessions": selection, "features": name,
                         "auroc": auroc, "low": low, "high": high})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(OUTPUT_DIR / "results.csv", index=False)


if __name__ == "__main__":
    main()
