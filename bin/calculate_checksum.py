
import argparse
from pathlib import Path

import yaml

from checksum_function import calculate_sha256


def main():

    parser = argparse.ArgumentParser(
        description="Calculate SHA-256 checksum and update datasets.yaml."
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the downloaded dataset."
    )

    parser.add_argument(
        "--dataset-id",
        required=True,
        help="Dataset identifier."
    )

    parser.add_argument(
        "--datasets-yaml",
        type=Path,
        default=Path("data/datasets.yml"),
        help="Path to the datasets YAML file."
    )

    args = parser.parse_args()

    input_file = args.input
    yaml_file = args.datasets_yaml

    # Check input files
    if not input_file.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {input_file}"
        )

    if not yaml_file.is_file():
        raise FileNotFoundError(
            f"Datasets YAML file not found: {yaml_file}"
        )

    # Calculate checksum
    checksum = calculate_sha256(input_file)

    # Load datasets.yaml
    with open(yaml_file, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict) or "datasets" not in data:
        raise ValueError(
            "Invalid YAML structure: 'datasets' section not found."
        )

    # Check whether dataset ID exists
    if args.dataset_id not in data["datasets"]:
        raise KeyError(
            f"Dataset ID '{args.dataset_id}' not found in {yaml_file}."
        )

    dataset = data["datasets"][args.dataset_id]

    # Check whether filename matches
    if dataset["filename"] != input_file.name:
        raise ValueError(
            f"Filename mismatch for dataset '{args.dataset_id}': "
            f"expected '{dataset['filename']}', "
            f"got '{input_file.name}'."
        )

    # Update checksum
    dataset["checksum"] = checksum

    # Save updated datasets.yaml
    with open(yaml_file, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            data,
            file,
            sort_keys=False,
            allow_unicode=True
        )

    print(f"Checksum successfully calculated: {checksum}")
    print(f"Updated dataset: {args.dataset_id}")
    print(f"Updated YAML file: {yaml_file}")


if __name__ == "__main__":
    main()