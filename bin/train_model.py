
import argparse
import json
import os
from pathlib import Path
from datetime import datetime

import joblib
import pandas as pd
import yaml

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
}

SCALER_REGISTRY = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "none": None,
}


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train a final machine learning model."
    )

    parser.add_argument(
        "--train_data",
        required=True,
        help="Path to the training dataset (TSV)."
    )

    parser.add_argument(
        "--model_params",
        required=True,
        help="Path to the best model parameters (JSON)."
    )

    parser.add_argument(
        "--model_config",
        required=True,
        help="Path to the model configuration (YAML)."
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Directory for saving predictions and the trained model."
    )

    return parser.parse_args()


def load_inputs(args):

    train_data = pd.read_csv(
        args.train_data,
        sep="\t"
    )

    with open(args.model_params, "r") as file:
        model_params = json.load(file)

    with open(args.model_config, "r") as file:
        model_config = yaml.safe_load(file)

    return train_data, model_params, model_config


def prepare_data(train_data, model_config):

    config = model_config["model"]

    target_column = config["target_column"]
    sample_id_column = config["sample_id_column"]
    group_column = config.get("group_column")

    # Check required columns
    required_columns = [target_column]
    required_columns.extend(
        column for column in (sample_id_column, group_column) if column
    )

    missing_columns = [
        col for col in required_columns
        if col not in train_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Separate target and features
    y_train = train_data[target_column]

    if config.get("features", {}).get("selection", "all") == "all":
        feature_columns = [
            col for col in train_data.columns
            if col not in required_columns
        ]
    else:
        feature_columns = config["features"]["columns"]

        missing_features = [
            col for col in feature_columns
            if col not in train_data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing feature columns: {missing_features}"
            )

    X_train = train_data[feature_columns]

    # Check feature data types
    non_numeric = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if non_numeric:
        raise ValueError(
            f"Non-numeric features found: {non_numeric}"
        )

    if X_train.empty:
        raise ValueError("No features available for training.")

    if y_train.isna().any():
        raise ValueError("Target contains missing values.")

    if y_train.nunique() < 2:
        raise ValueError(
            "Training requires at least two target classes."
        )

    return X_train, y_train, feature_columns


def build_model(model_params, model_config):

    config = model_config["model"]

    model_type = config["type"]

    # Retrieve model class
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model type: {model_type}"
        )

    model_class = MODEL_REGISTRY[model_type]

    # Configure preprocessing
    preprocessing = config.get("preprocessing", {})

    imputation_strategy = preprocessing.get(
        "imputation",
        "median"
    )

    imputer = SimpleImputer(
        strategy=imputation_strategy
    )

    scaling = preprocessing.get("scaling", "standard")
    if scaling not in SCALER_REGISTRY:
        raise ValueError(
            f"Unsupported scaling method: {scaling}"
        )
    scaler_class = SCALER_REGISTRY[scaling]
    scaler = scaler_class() if scaler_class is not None else "passthrough"

    # Create model
    model = model_class(**model_params)

    # Create pipeline
    pipeline = Pipeline([
        ("imputer", imputer),
        ("scaler", scaler),
        ("classifier", model)
    ])

    return pipeline


def main():

    args = parse_arguments()

    # Load input files
    train_data, model_params, model_config = load_inputs(args)

    print("Preparing training data...")

    X_train, y_train, feature_columns = prepare_data(
        train_data,
        model_config
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Target classes: {sorted(y_train.unique().tolist())}")

    print("Building model...")

    model = build_model(
        model_params,
        model_config
    )

    print("Training final model...")

    model.fit(X_train, y_train)

    # Define output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define output paths
    model_path = output_dir / "trained_model.joblib"
    predictions_path = output_dir / "predictions.tsv"

    # Save trained model
    joblib.dump(
        model,
        model_path
    )

    print(f"Trained model saved to: {model_path}")

if __name__ == "__main__":
    main()