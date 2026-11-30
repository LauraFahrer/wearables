
#!/usr/bin/env python3

"""
Data Quality and Integrity Analysis

Checks:
    1. Missing values
    2. NaN / infinite values
    3. Duplicated entries
    4. Outliers
    5. Data types
    6. Unique values and constant features

Outputs:
    - quality_report.json
    - missing_values.csv
    - duplicated_rows.csv
    - outliers.csv
    - feature_summary.csv
    - Figures (PNG)

Results are displayed in the console and figures are shown
in separate windows.
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Dataset loading
# --------------------------------------------------

def load_dataset(file_path: Path) -> pd.DataFrame:

    logger.info("Loading dataset: %s", file_path)

    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(file_path)

    elif suffix in [".tsv", ".txt"]:
        df = pd.read_csv(file_path, sep="\t")

    elif suffix == ".parquet":
        df = pd.read_parquet(file_path)

    elif suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {suffix}"
        )

    logger.info(
        "Dataset loaded: %d rows, %d columns",
        df.shape[0],
        df.shape[1],
    )

    return df


# --------------------------------------------------
# Console output
# --------------------------------------------------

def print_table(title: str, table: pd.DataFrame):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    if table.empty:
        print("No issues detected.")
    else:
        print(table.to_string(index=False))


# --------------------------------------------------
# Missing values and infinite values
# --------------------------------------------------

def analyze_missing_values(df: pd.DataFrame, output_dir: Path):

    logger.info("Analyzing missing and infinite values...")

    missing = df.isna().sum()

    missing_summary = pd.DataFrame({
        "feature": missing.index,
        "missing_count": missing.values,
        "missing_percentage": (
            missing.values / len(df) * 100
        ).round(2),
    })

    missing_summary = missing_summary[
        missing_summary["missing_count"] > 0
    ].sort_values(
        "missing_count",
        ascending=False,
    )

    missing_summary.to_csv(
        output_dir / "missing_values.csv",
        index=False,
    )

    # Detect infinite values in numerical columns
    numeric_df = df.select_dtypes(include=np.number)

    infinite = pd.Series(dtype=int)

    if not numeric_df.empty:

        infinite = pd.Series(
            np.isinf(numeric_df).sum(),
            index=numeric_df.columns,
        )

    infinite_summary = infinite[
        infinite > 0
    ].reset_index()

    infinite_summary.columns = [
        "feature",
        "infinite_count",
    ]

    print_table("MISSING VALUES", missing_summary)
    print_table("INFINITE VALUES", infinite_summary)

    summary = {
        "total_missing_values": int(missing.sum()),
        "columns_with_missing_values": int(
            (missing > 0).sum()
        ),
        "missing_values_per_column": {
            str(k): int(v)
            for k, v in missing.items()
        },
        "infinite_values_per_column": {
            str(row["feature"]): int(row["infinite_count"])
            for _, row in infinite_summary.iterrows()
        },
    }

    return summary, missing_summary, infinite_summary


# --------------------------------------------------
# Duplicates
# --------------------------------------------------

def analyze_duplicates(df: pd.DataFrame, output_dir: Path):

    logger.info("Analyzing duplicated entries...")

    duplicate_mask = df.duplicated(keep="first")

    duplicates = df[duplicate_mask]

    duplicates.to_csv(
        output_dir / "duplicated_rows.csv",
        index=False,
    )

    duplicate_summary = pd.DataFrame({
        "metric": [
            "Total duplicated rows",
            "Duplicate percentage",
        ],
        "value": [
            int(duplicate_mask.sum()),
            round(
                duplicate_mask.sum() / len(df) * 100,
                2,
            ) if len(df) > 0 else 0,
        ],
    })

    print_table("DUPLICATED ENTRIES", duplicate_summary)

    summary = {
        "total_duplicated_rows": int(duplicate_mask.sum()),
        "duplicate_percentage": round(
            duplicate_mask.sum() / len(df) * 100,
            2,
        ) if len(df) > 0 else 0,
    }

    return summary, duplicates


# --------------------------------------------------
# Outliers
# --------------------------------------------------

def analyze_outliers(df: pd.DataFrame, output_dir: Path):

    logger.info("Detecting numerical outliers...")

    numeric_df = df.select_dtypes(include=np.number)

    outlier_records = []

    for column in numeric_df.columns:

        values = numeric_df[column].replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (
            (numeric_df[column] < lower_bound)
            | (numeric_df[column] > upper_bound)
        )

        outlier_indices = numeric_df.index[
            outlier_mask.fillna(False)
        ]

        for index in outlier_indices:

            outlier_records.append({
                "row_index": int(index),
                "feature": column,
                "value": float(numeric_df.loc[index, column]),
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
            })

    outliers = pd.DataFrame(
        outlier_records,
        columns=[
            "row_index",
            "feature",
            "value",
            "lower_bound",
            "upper_bound",
        ],
    )

    outliers.to_csv(
        output_dir / "outliers.csv",
        index=False,
    )

    if not outliers.empty:

        outlier_summary = (
            outliers.groupby("feature")
            .size()
            .reset_index(name="outlier_count")
            .sort_values("outlier_count", ascending=False)
        )

    else:

        outlier_summary = pd.DataFrame(
            columns=["feature", "outlier_count"]
        )

    print_table("OUTLIERS (IQR METHOD)", outlier_summary)

    summary = {
        "total_outliers": int(len(outliers)),
        "outliers_per_feature": {
            str(k): int(v)
            for k, v in outliers.groupby("feature").size().items()
        } if not outliers.empty else {},
        "detection_method": "IQR (1.5 * IQR)",
    }

    return summary, outliers


# --------------------------------------------------
# Data types
# --------------------------------------------------

def analyze_data_types(df: pd.DataFrame):

    logger.info("Analyzing data types...")

    dtype_summary = pd.DataFrame({
        "feature": df.columns,
        "data_type": df.dtypes.astype(str).values,
    })

    print_table("DATA TYPES", dtype_summary)

    summary = {
        "data_types": {
            str(column): str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "numeric_columns": int(
            len(df.select_dtypes(include=np.number).columns)
        ),
        "categorical_columns": int(
            len(df.select_dtypes(include=["object", "category"]).columns)
        ),
        "datetime_columns": int(
            len(df.select_dtypes(include=["datetime"]).columns)
        ),
    }

    return summary


# --------------------------------------------------
# Unique values and constant features
# --------------------------------------------------

def analyze_unique_values(df: pd.DataFrame, output_dir: Path):

    logger.info("Analyzing unique values and constant features...")

    unique_counts = df.nunique(dropna=False)

    feature_summary = pd.DataFrame({
        "feature": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "unique_values": unique_counts.values,
        "is_constant": (unique_counts <= 1).values,
    })

    feature_summary.to_csv(
        output_dir / "feature_summary.csv",
        index=False,
    )

    print_table("UNIQUE VALUES AND CONSTANT FEATURES", feature_summary)

    constant_features = unique_counts[
        unique_counts <= 1
    ].index.tolist()

    summary = {
        "unique_values_per_feature": {
            str(k): int(v)
            for k, v in unique_counts.items()
        },
        "constant_features": [
            str(feature)
            for feature in constant_features
        ],
        "total_constant_features": len(constant_features),
    }

    return summary, feature_summary


# --------------------------------------------------
# Visualizations
# --------------------------------------------------

def create_visualizations(
    df: pd.DataFrame,
    missing_summary: pd.DataFrame,
    outliers: pd.DataFrame,
    output_dir: Path,
):

    logger.info("Creating visualizations...")

    # 1. Missing values
    if not missing_summary.empty:

        plt.figure(figsize=(10, 5))

        plt.bar(
            missing_summary["feature"],
            missing_summary["missing_percentage"],
        )

        plt.xlabel("Features")
        plt.ylabel("Missing values (%)")
        plt.title("Missing Values per Feature")

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        plt.savefig(
            output_dir / "missing_values.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.show()
        plt.close()

    # 2. Outliers
    numeric_df = df.select_dtypes(include=np.number)
    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if not numeric_df.empty:

        plt.figure(figsize=(12, 6))

        numeric_df.boxplot(
            rot=45,
            grid=False,
        )

        plt.title("Distribution and Outliers of Numerical Features")
        plt.ylabel("Value")
        plt.tight_layout()

        plt.savefig(
            output_dir / "outliers_boxplot.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.show()
        plt.close()

    logger.info("Visualizations completed.")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Data Quality and Integrity Analysis"
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to input dataset.",
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Directory for analysis results.",
    )

    args = parser.parse_args()

    data_file = args.input
    output_dir = args.output

    if not data_file.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {data_file}"
        )

    # Create output directory
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger.info("Starting quality analysis...")

    df = load_dataset(data_file)

    if df.empty:
        raise ValueError(
            "Dataset contains no rows."
        )

    # Run analyses
    missing_results, missing_summary, infinite_summary = (
        analyze_missing_values(df, output_dir)
    )

    duplicate_results, duplicates = analyze_duplicates(
        df,
        output_dir,
    )

    outlier_results, outliers = analyze_outliers(
        df,
        output_dir,
    )

    dtype_results = analyze_data_types(df)

    unique_results, feature_summary = analyze_unique_values(
        df,
        output_dir,
    )

    # Create visualizations
    create_visualizations(
        df,
        missing_summary,
        outliers,
        output_dir,
    )

    # Collect report
    report = {
        "dataset": data_file.name,
        "dataset_shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
        "missing_values": missing_results,
        "duplicates": duplicate_results,
        "outliers": outlier_results,
        "data_types": dtype_results,
        "unique_values": unique_results,
    }

    # Save JSON report
    report_file = output_dir / "quality_report.json"

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Quality analysis completed successfully.")
    logger.info("Results saved to: %s", output_dir)


if __name__ == "__main__":
    try:
        main()

    except Exception:
        logger.exception("Quality analysis failed.")
        raise