
import argparse
import csv
import sys
from pathlib import Path

import yaml

from checksum_function import calculate_sha256


def validate_checksum(data_file, dataset_id, yaml_file):
    """Compare the dataset checksum with the stored checksum."""

    actual_hash = calculate_sha256(data_file)

    # Load datasets.yaml
    with open(yaml_file, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict) or "datasets" not in data:
        raise ValueError(
            "Invalid YAML structure: 'datasets' section not found."
        )

    # Check whether dataset ID exists
    if dataset_id not in data["datasets"]:
        raise KeyError(
            f"Dataset ID '{dataset_id}' not found in {yaml_file}."
        )

    dataset = data["datasets"][dataset_id]

    expected_hash = dataset.get("checksum")

    if not expected_hash:
        raise ValueError(
            f"No checksum found for dataset '{dataset_id}'."
        )

    # Compare checksums
    if actual_hash.lower() != expected_hash.lower():
        raise ValueError(
            "Checksum validation failed! "
            f"Expected: {expected_hash}, "
            f"Actual: {actual_hash}"
        )

    return actual_hash


def validate_tsv(data_file):
    """Validate basic TSV structure."""

    with open(
        data_file,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.reader(file, delimiter="\t")
        headers = next(reader, None)

        if not headers:
            raise ValueError("TSV file is empty.")

        if any(not header.strip() for header in headers):
            raise ValueError("TSV contains empty column names.")

        if len(headers) != len(set(headers)):
            raise ValueError("TSV contains duplicate column names.")

        row_count = 0

        for line_number, row in enumerate(reader, start=2):

            if len(row) != len(headers):
                raise ValueError(
                    f"Invalid number of columns in line {line_number}: "
                    f"expected {len(headers)}, got {len(row)}."
                )

            row_count += 1

        if row_count == 0:
            raise ValueError("TSV contains no data rows.")

    return row_count


def main():

    parser = argparse.ArgumentParser(
        description="Validate dataset integrity and TSV format."
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the dataset."
    )

    parser.add_argument(
        "--dataset-id",
        required=True,
        help="Dataset identifier in datasets.yaml."
    )

    parser.add_argument(
        "--datasets-yaml",
        type=Path,
        default=Path("data/datasets.yml"),
        help="Path to the datasets YAML file."
    )

    args = parser.parse_args()

    data_file = args.input
    yaml_file = args.datasets_yaml

    if not data_file.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {data_file}"
        )

    if not yaml_file.is_file():
        raise FileNotFoundError(
            f"Datasets YAML file not found: {yaml_file}"
        )

    print("Starting input validation...")

    # 1. Check file integrity
    validate_checksum(
        data_file,
        args.dataset_id,
        yaml_file
    )

    print("Checksum validation successful.")

    # 2. Validate TSV structure
    row_count = validate_tsv(data_file)

    print("TSV validation successful.")
    print("Input validation completed successfully.")
    print(f"Rows: {row_count}")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)