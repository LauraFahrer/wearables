
import argparse
import joblib

import pandas as pd
from pathlib import Path


def perform_predictions(test_data, model, output):

    # Load test dataset
    test_df = pd.read_csv(
        test_data,
        sep="\t"
    )

    if test_df.empty:
        raise ValueError("The test dataset is empty.")

    # Extract sample IDs and true labels
    sample_ids = test_df["sample_id"]
    y_true = test_df["class"]

    # Extract features
    feature_columns = [
        column for column in test_df.columns
        if column not in ["sample_id", "class"]
    ]

    X_test = test_df[feature_columns]

    # Perform predictions
    y_pred = model.predict(X_test)

    # Calculate prediction probabilities if supported
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)

        results = pd.DataFrame({
            "sample_id": sample_ids,
            "true_class": y_true,
            "predicted_class": y_pred
        })

        for i, class_label in enumerate(model.classes_):
            results[f"probability_class_{class_label}"] = (
                probabilities[:, i]
            )

    else:
        results = pd.DataFrame({
            "sample_id": sample_ids,
            "true_class": y_true,
            "predicted_class": y_pred
        })

    # Define output directory
    output_dir = Path(output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define output file
    output_path = output_dir / "predictions.tsv"

    # Save predictions
    results.to_csv(
        output_path,
        sep="\t",
        index=False
    )

    print(f"Test samples: {len(X_test)}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Predictions saved to: {output_path}")


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Perform predictions using a trained machine learning model."
    )

    parser.add_argument(
        "--test_data",
        required=True,
        type=Path,
        help="Path to the test dataset (TSV)."
    )

    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to the trained model (joblib)."
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Directory for saving predictions."
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    # Load trained model
    model = joblib.load(args.model)

    print("Performing predictions...")

    perform_predictions(
        test_data=args.test_data,
        model=model,
        output=args.output
    )


if __name__ == "__main__":
    main()