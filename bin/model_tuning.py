#!/usr/bin/env python3

"""
Model tuning (config driven)

The script itself is model independent. Everything that is specific to a
model (estimator, hyperparameter grid, preprocessing, CV folds, scoring) is
read from a YAML config file (see config/model_tuning/*.yaml). To tune a new
model, add a new config file - this script does not need to be changed.
Several configs can be passed at once to tune multiple models in one run.

Steps (per model config):
    1. Load the training data (TSV)
    2. Separate target, sample id, (optional) group and excluded columns from features
    3. Build a pipeline: imputation -> scaling -> estimator
    4. Hyperparameter search (GridSearchCV) with cross-validation
       (StratifiedGroupKFold if a group column is given, to prevent leakage
       between measurements of the same participant; otherwise StratifiedKFold)
    5. Write the outputs required by the evaluation workflow

Outputs (per model, <name> from the config):
    - <name>_best_params.json    best hyperparameter values (without pipeline prefix)
    - <name>_config.yaml         model configuration (type, columns, preprocessing)
    - <name>_cv_results.csv      all tested parameter combinations and their CV scores
    - <name>_tuning_report.json  summary of the tuning run (best score, CV setup, ...)
    - <name>_tuning_config.yaml  copy of the tuning config that was used
Output (once per run):
    - model_comparison.csv       best CV score of every tuned model
"""

import argparse
import importlib
import json
import logging
import os
import shutil
import warnings
from pathlib import Path

# scikit-learn >= 1.8 deprecates the 'penalty' argument of LogisticRegression
# in favour of 'l1_ratio'. We keep 'penalty' because the evaluation workflow
# expects it in the JSON file. Set via env var as well so parallel worker
# processes inherit the filter.
_PENALTY_FILTER = "ignore::FutureWarning,ignore:Inconsistent values:UserWarning"
os.environ["PYTHONWARNINGS"] = _PENALTY_FILTER
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Inconsistent values", category=UserWarning)

import pandas as pd
import yaml

from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


STEP_NAME = "model"

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "none": None,
}

IMPUTATION_STRATEGIES = ["mean", "median", "most_frequent"]

DEFAULT_PREPROCESSING = {"scaling": "standard", "imputation": "median"}
DEFAULT_CV = {"folds": 5, "scoring": "balanced_accuracy"}


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# --------------------------------------------------
# Config
# --------------------------------------------------

def load_tuning_config(config_file, args):
    """
    Read a tuning config and apply CLI overrides (if given).
    Returns a dict with resolved settings.
    """

    with open(config_file, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    for key in ["name", "estimator", "param_grid"]:
        if key not in config:
            raise ValueError(f"'{key}' is missing in tuning config {config_file}.")

    preprocessing = {**DEFAULT_PREPROCESSING, **(config.get("preprocessing") or {})}
    cross_validation = {**DEFAULT_CV, **(config.get("cross_validation") or {})}

    # CLI arguments override the config (useful for quick experiments)
    if args.scaling:
        preprocessing["scaling"] = args.scaling
    if args.imputation:
        preprocessing["imputation"] = args.imputation
    if args.cv_folds:
        cross_validation["folds"] = args.cv_folds
    if args.scoring:
        cross_validation["scoring"] = args.scoring

    if preprocessing["scaling"] not in SCALERS:
        raise ValueError(
            f"Unsupported scaling '{preprocessing['scaling']}' in {config_file}. "
            f"Choose from {list(SCALERS)}."
        )
    if preprocessing["imputation"] not in IMPUTATION_STRATEGIES:
        raise ValueError(
            f"Unsupported imputation '{preprocessing['imputation']}' in {config_file}. "
            f"Choose from {IMPUTATION_STRATEGIES}."
        )

    return {
        "file": Path(config_file),
        "name": config["name"],
        "estimator": config["estimator"],
        "estimator_params": config.get("estimator_params") or {},
        "preprocessing": preprocessing,
        "cross_validation": cross_validation,
        "param_grid": as_grid_list(config["param_grid"]),
        "param_grid_multiclass": as_grid_list(config.get("param_grid_multiclass")),
        "n_jobs": config.get("n_jobs", -1),
    }


def as_grid_list(grid):
    # Allow a single dict or a list of dicts in the config
    if grid is None:
        return None
    return grid if isinstance(grid, list) else [grid]


def import_estimator(path):
    # "sklearn.linear_model.LogisticRegression" -> class
    module_name, _, class_name = path.rpartition(".")
    if not module_name:
        raise ValueError(f"Estimator must be a full import path, got '{path}'.")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


# --------------------------------------------------
# Data
# --------------------------------------------------

def load_data(input_file, target_column, sample_id_column, group_column, exclude_columns):

    data = pd.read_csv(input_file, sep="\t")

    if data.empty:
        raise ValueError("The training dataset is empty.")

    for column in [target_column, sample_id_column, group_column, *exclude_columns]:
        if column and column not in data.columns:
            raise ValueError(f"Column '{column}' not found in dataset.")

    data = data.dropna(subset=[target_column])

    y = data[target_column]
    groups = data[group_column] if group_column else None

    excluded = {c for c in [target_column, sample_id_column, group_column, *exclude_columns] if c}
    X = data.drop(columns=list(excluded))

    # Estimators need numeric input -> keep numeric features only
    non_numeric = X.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        logger.warning(f"Dropping non-numeric feature columns: {non_numeric}")
        X = X.drop(columns=non_numeric)

    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns left after filtering.")

    if y.nunique() < 2:
        raise ValueError("The target column needs at least two classes.")

    return X, y, groups


# --------------------------------------------------
# Tuning
# --------------------------------------------------

def build_pipeline(tuning, seed):

    estimator_class = import_estimator(tuning["estimator"])
    estimator = estimator_class(**tuning["estimator_params"])

    # Set seed for reproducibility if the estimator supports it
    if "random_state" in estimator.get_params() and "random_state" not in tuning["estimator_params"]:
        estimator.set_params(random_state=seed)

    steps = [("imputer", SimpleImputer(strategy=tuning["preprocessing"]["imputation"]))]

    scaler = SCALERS[tuning["preprocessing"]["scaling"]]
    if scaler is not None:
        steps.append(("scaler", scaler()))

    steps.append((STEP_NAME, estimator))

    return Pipeline(steps)


def build_cv(y, groups, cv_folds, seed):

    # Folds cannot exceed the size of the smallest class
    n_splits = min(cv_folds, y.value_counts().min())

    if groups is not None:
        n_splits = min(n_splits, groups.nunique())

    if n_splits < 2:
        raise ValueError("Not enough samples per class/group for cross-validation.")

    if n_splits < cv_folds:
        logger.warning(f"Reducing number of CV folds from {cv_folds} to {n_splits}.")

    if groups is not None:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed), n_splits

    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), n_splits


def prefix_grid(grid):
    # GridSearchCV on a pipeline needs the step name as prefix: "model__C"
    return [
        {f"{STEP_NAME}__{key}": values for key, values in block.items()}
        for block in grid
    ]


def strip_prefix(params):
    prefix = f"{STEP_NAME}__"
    return {key.removeprefix(prefix): value for key, value in params.items()}


def tune_model(tuning, X, y, groups, seed):

    pipeline = build_pipeline(tuning, seed)
    cv, n_splits = build_cv(y, groups, tuning["cross_validation"]["folds"], seed)

    param_grid = tuning["param_grid"]
    if y.nunique() > 2 and tuning["param_grid_multiclass"]:
        param_grid = tuning["param_grid_multiclass"]

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=prefix_grid(param_grid),
        scoring=tuning["cross_validation"]["scoring"],
        cv=cv,
        n_jobs=tuning["n_jobs"],
        refit=True,
        error_score="raise",
    )
    search.fit(X, y, groups=groups)

    return search, n_splits


# --------------------------------------------------
# Outputs
# --------------------------------------------------

def write_outputs(search, tuning, args, n_splits, n_features, output_dir):

    name = tuning["name"]

    # 1. Best parameters (JSON) -> read by the evaluation workflow
    best_params = strip_prefix(search.best_params_)
    with open(output_dir / f"{name}_best_params.json", "w", encoding="utf-8") as file:
        json.dump(best_params, file, indent=4)

    # 2. Model configuration (YAML) -> read by the evaluation workflow
    config = {
        "model": {
            "type": name,
            "estimator": tuning["estimator"],
            "estimator_params": tuning["estimator_params"],
            "target_column": args.target_column,
            "sample_id_column": args.sample_id_column,
            "group_column": args.group_column,
            "exclude_columns": args.exclude_columns,
            "features": {
                "selection": "all",
            },
            "preprocessing": tuning["preprocessing"],
        }
    }
    with open(output_dir / f"{name}_config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    # 3. All CV results (CSV)
    cv_results = pd.DataFrame(search.cv_results_)
    cv_results.columns = [c.replace(f"param_{STEP_NAME}__", "param_") for c in cv_results.columns]
    cv_results = cv_results.sort_values("rank_test_score")
    cv_results.to_csv(output_dir / f"{name}_cv_results.csv", index=False)

    # 4. Summary report (JSON)
    report = {
        "model": name,
        "estimator": tuning["estimator"],
        "tuning_config": str(tuning["file"]),
        "input_file": str(args.input_file),
        "scoring": tuning["cross_validation"]["scoring"],
        "best_cv_score": float(search.best_score_),
        "best_params": best_params,
        "cv_folds": int(n_splits),
        "cv_strategy": "StratifiedGroupKFold" if args.group_column else "StratifiedKFold",
        "group_column": args.group_column,
        "preprocessing": tuning["preprocessing"],
        "n_features": int(n_features),
        "n_candidates": int(len(cv_results)),
        "seed": args.seed,
    }
    with open(output_dir / f"{name}_tuning_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # 5. Copy of the used tuning config (documentation / reproducibility)
    shutil.copyfile(tuning["file"], output_dir / f"{name}_tuning_config.yaml")

    return report


# --------------------------------------------------
# Main
# --------------------------------------------------

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Tune one or more models with cross-validated grid search (config driven)."
    )

    parser.add_argument("input_file", type=Path)
    parser.add_argument(
        "--config", nargs="+", required=True, type=Path,
        help="One or more tuning config files (YAML), e.g. config/model_tuning/*.yaml",
    )
    parser.add_argument("--target-column", default="class")
    parser.add_argument("--sample-id-column", default="sample_id")
    parser.add_argument(
        "--group-column", default=None,
        help="Column used to group CV folds (e.g. participant id) to prevent leakage.",
    )
    parser.add_argument(
        "--exclude-columns", nargs="*", default=[],
        help="Additional columns that are not used as features.",
    )
    # Optional overrides; if not given, the values from the config are used
    parser.add_argument("--scaling", choices=list(SCALERS.keys()), default=None)
    parser.add_argument("--imputation", choices=IMPUTATION_STRATEGIES, default=None)
    parser.add_argument("--cv-folds", type=int, default=None)
    parser.add_argument("--scoring", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("."))

    args = parser.parse_args()

    # Empty strings are treated as "not set"
    args.group_column = args.group_column or None
    args.sample_id_column = args.sample_id_column or None
    args.exclude_columns = [c for c in args.exclude_columns if c]

    return args


def main():

    args = parse_arguments()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read all configs first, so a broken config fails before any tuning starts
    tunings = [load_tuning_config(config_file, args) for config_file in args.config]

    names = [tuning["name"] for tuning in tunings]
    if len(names) != len(set(names)):
        raise ValueError(f"Model names in the configs must be unique, got {names}.")

    X, y, groups = load_data(
        args.input_file,
        args.target_column,
        args.sample_id_column,
        args.group_column,
        args.exclude_columns,
    )
    logger.info(f"Samples: {len(X)}, features: {X.shape[1]}, classes: {y.nunique()}")

    reports = []
    for tuning in tunings:
        logger.info(f"Tuning {tuning['name']} ({tuning['estimator']}) ...")

        search, n_splits = tune_model(tuning, X, y, groups, args.seed)
        report = write_outputs(search, tuning, args, n_splits, X.shape[1], output_dir)
        reports.append(report)

        logger.info(f"Best {report['scoring']}: {report['best_cv_score']:.4f}")
        logger.info(f"Best parameters: {report['best_params']}")

    # Overview over all tuned models
    comparison = pd.DataFrame(
        [
            {
                "model": r["model"],
                "scoring": r["scoring"],
                "best_cv_score": r["best_cv_score"],
                "cv_folds": r["cv_folds"],
                "n_candidates": r["n_candidates"],
                "best_params": json.dumps(r["best_params"]),
            }
            for r in reports
        ]
    ).sort_values("best_cv_score", ascending=False)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)

    logger.info(f"Model comparison written to {output_dir / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
