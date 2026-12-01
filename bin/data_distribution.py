
#!/usr/bin/env python3

"""
Data Distribution Analysis

Checks:
    1. Class distributions
    2. Positive-to-negative (P/N) class ratio
    3. Number of participants
    4. Number of entries per participant
    5. Class distribution per participant

Outputs:
    - class_distribution.csv
    - participant_distribution.csv
    - participant_class_distribution.csv
    - distribution_report.json
    - class_distribution.png
    - participant_distribution.png
    - participant_class_distribution.png
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime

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
        print("No data available.")
    else:
        print(table.to_string(index=False))


# --------------------------------------------------
# 1. Class distributions
# --------------------------------------------------

def analyze_class_distribution(
    df: pd.DataFrame,
    class_column: str,
    output_dir: Path,
):

    logger.info("Analyzing class distributions...")

    class_counts = df[class_column].value_counts(
        dropna=False
    )

    class_percentages = (
        df[class_column]
        .value_counts(normalize=True, dropna=False)
        * 100
    ).round(2)

    distribution = pd.DataFrame({
        "class": class_counts.index.astype(str),
        "count": class_counts.values,
        "percentage": class_percentages.values,
    })

    distribution.to_csv(
        output_dir / "class_distribution.csv",
        index=False,
    )

    print_table("CLASS DISTRIBUTION", distribution)

    summary = {
        "class_column": class_column,
        "total_classes": int(
            df[class_column].nunique(dropna=False)
        ),
        "class_counts": {
            str(k): int(v)
            for k, v in class_counts.items()
        },
        "class_percentages": {
            str(k): float(v)
            for k, v in class_percentages.items()
        },
    }

    return summary, distribution


# --------------------------------------------------
# 2. Positive-to-negative class ratio
# --------------------------------------------------

def analyze_class_ratio(
    df: pd.DataFrame,
    class_column: str,
    positive_label: str,
    negative_label: str,
):

    logger.info("Calculating positive-to-negative ratio...")

    positive_count = int(
        (df[class_column].astype(str) == positive_label).sum()
    )

    negative_count = int(
        (df[class_column].astype(str) == negative_label).sum()
    )

    if negative_count == 0:
        ratio = None
    else:
        ratio = round(
            positive_count / negative_count,
            4,
        )

    summary = {
        "positive_label": positive_label,
        "negative_label": negative_label,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_negative_ratio": ratio,
        "ratio_interpretation": (
            f"{positive_count}:{negative_count}"
        ),
    }

    ratio_table = pd.DataFrame({
        "metric": [
            "Positive samples",
            "Negative samples",
            "Positive-to-negative ratio",
        ],
        "value": [
            positive_count,
            negative_count,
            ratio if ratio is not None else "Undefined",
        ],
    })

    print_table("POSITIVE-TO-NEGATIVE RATIO", ratio_table)

    return summary


# --------------------------------------------------
# 3. Participants and entries per participant
# --------------------------------------------------

def analyze_participants(
    df: pd.DataFrame,
    participant_column: str,
    output_dir: Path,
):

    logger.info("Analyzing participant distribution...")

    participant_counts = (
        df[participant_column]
        .value_counts(dropna=False)
        .rename_axis("participant")
        .reset_index(name="entries")
    )

    participant_counts.to_csv(
        output_dir / "participant_distribution.csv",
        index=False,
    )

    print_table(
        "ENTRIES PER PARTICIPANT",
        participant_counts,
    )

    valid_participants = df[
        participant_column
    ].dropna()

    entries_per_participant = valid_participants.value_counts()

    if not entries_per_participant.empty:

        entries_summary = {
            "mean": float(entries_per_participant.mean()),
            "median": float(entries_per_participant.median()),
            "min": int(entries_per_participant.min()),
            "max": int(entries_per_participant.max()),
        }

    else:
        entries_summary = {}

    summary = {
        "participant_column": participant_column,
        "total_participants": int(
            valid_participants.nunique()
        ),
        "missing_participant_ids": int(
            df[participant_column].isna().sum()
        ),
        "total_entries": int(len(df)),
        "entries_per_participant": {
            str(k): int(v)
            for k, v in entries_per_participant.items()
        },
        "entries_summary": entries_summary,
    }

    overview_table = pd.DataFrame({
        "metric": [
            "Total participants",
            "Missing participant IDs",
            "Total entries",
            "Mean entries per participant",
            "Median entries per participant",
            "Minimum entries per participant",
            "Maximum entries per participant",
        ],
        "value": [
            summary["total_participants"],
            summary["missing_participant_ids"],
            summary["total_entries"],
            entries_summary.get("mean"),
            entries_summary.get("median"),
            entries_summary.get("min"),
            entries_summary.get("max"),
        ],
    })

    print_table("PARTICIPANT OVERVIEW", overview_table)

    return summary, participant_counts


# --------------------------------------------------
# 4. Class distribution per participant
# --------------------------------------------------

def analyze_participant_classes(
    df: pd.DataFrame,
    participant_column: str,
    class_column: str,
    output_dir: Path,
):

    logger.info(
        "Analyzing class distributions per participant..."
    )

    grouped = (
        df.groupby(
            [participant_column, class_column],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
    )

    # Calculate percentages within each participant
    grouped["percentage"] = (
        grouped["count"]
        / grouped.groupby(
            participant_column,
            dropna=False,
        )["count"].transform("sum")
        * 100
    ).round(2)

    grouped.to_csv(
        output_dir / "participant_class_distribution.csv",
        index=False,
    )

    print_table(
        "CLASS DISTRIBUTION PER PARTICIPANT",
        grouped,
    )

    summary = {
        "class_distribution_per_participant": [
            {
                "participant": str(row[participant_column]),
                "class": str(row[class_column]),
                "count": int(row["count"]),
                "percentage": float(row["percentage"]),
            }
            for _, row in grouped.iterrows()
        ],
    }

    return summary, grouped


# --------------------------------------------------
# 5. Visualizations
# --------------------------------------------------

def create_visualizations(
    class_distribution: pd.DataFrame,
    participant_distribution: pd.DataFrame,
    participant_classes: pd.DataFrame,
    participant_column: str,
    output_dir: Path,
):

    logger.info("Creating visualizations...")

    # 1. Class distribution
    plt.figure(figsize=(8, 5))

    plt.bar(
        class_distribution["class"],
        class_distribution["count"],
    )

    plt.xlabel("Class")
    plt.ylabel("Number of entries")
    plt.title("Class Distribution")

    plt.tight_layout()

    plt.savefig(
        output_dir / "class_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close()

    # 2. Entries per participant
    valid_participants = participant_distribution[
        participant_distribution["participant"].notna()
    ].copy()

    if not valid_participants.empty:

        plt.figure(figsize=(12, 6))

        plt.bar(
            valid_participants["participant"].astype(str),
            valid_participants["entries"],
        )

        plt.xlabel("Participant")
        plt.ylabel("Number of entries")
        plt.title("Entries per Participant")

        plt.xticks(rotation=90)
        plt.tight_layout()

        plt.savefig(
            output_dir / "participant_distribution.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.show()
        plt.close()

    # 3. Class distribution per participant
    if not participant_classes.empty:

        pivot = participant_classes.pivot_table(
            index=participant_column,
            columns="class",
            values="percentage",
            aggfunc="sum",
            fill_value=0,
        )

        ax = pivot.plot(
            kind="bar",
            stacked=True,
            figsize=(12, 6),
        )

        ax.set_xlabel("Participant")
        ax.set_ylabel("Class distribution (%)")
        ax.set_title("Class Distribution per Participant")

        plt.xticks(rotation=90)
        plt.legend(title="Class")
        plt.tight_layout()

        plt.savefig(
            output_dir / "participant_class_distribution.png",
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
        description="Data Distribution Analysis"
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

    parser.add_argument(
        "--class-column",
        required=True,
        help="Column containing class labels.",
    )

    parser.add_argument(
        "--participant-column",
        required=True,
        help="Column containing participant IDs.",
    )

    parser.add_argument(
        "--positive-label",
        default="positive",
        help="Label representing the positive class.",
    )

    parser.add_argument(
        "--negative-label",
        default="negative",
        help="Label representing the negative class.",
    )

    args = parser.parse_args()

    data_file = args.input
    output_dir = args.output

    if not data_file.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {data_file}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        df = load_dataset(data_file)

        if df.empty:
            raise ValueError(
                "Dataset contains no rows."
            )

        # Validate required columns
        required_columns = [
            args.class_column,
            args.participant_column,
        ]

        for column in required_columns:
            if column not in df.columns:
                raise ValueError(
                    f"Required column '{column}' not found in dataset."
                )

        logger.info("Starting distribution analysis...")

        # Run analyses
        class_results, class_distribution = (
            analyze_class_distribution(
                df,
                args.class_column,
                output_dir,
            )
        )

        ratio_results = analyze_class_ratio(
            df,
            args.class_column,
            args.positive_label,
            args.negative_label,
        )

        participant_results, participant_distribution = (
            analyze_participants(
                df,
                args.participant_column,
                output_dir,
            )
        )

        participant_class_results, participant_classes = (
            analyze_participant_classes(
                df,
                args.participant_column,
                args.class_column,
                output_dir,
            )
        )

        # Create visualizations
        create_visualizations(
            class_distribution,
            participant_distribution,
            participant_classes,
            args.participant_column,
            output_dir,
        )

        # Collect report
        report = {
            "dataset": data_file.name,
            "dataset_shape": {
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
            },
            "class_distribution": class_results,
            "class_ratio": ratio_results,
            "participants": participant_results,
            "participant_classes": participant_class_results,
        }

        # Save JSON report
        report_file = output_dir / "distribution_report.json"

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

        logger.info(
            "Distribution analysis completed successfully."
        )

        logger.info(
            "Results saved to: %s",
            output_dir,
        )

    except Exception:
        logger.exception(
            "Distribution analysis failed."
        )
        raise


if __name__ == "__main__":
    main()