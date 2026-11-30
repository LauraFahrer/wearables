
import argparse
import csv
import random
import yaml

from pathlib import Path


def split_data(
    input_file,
    dataset_id,
    test_size=0.2,
    seed=42,
    output=None
):

    rng = random.Random(seed)

    # Read dataset
    with open(input_file, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not rows:
        raise ValueError("The input dataset is empty.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    # Automatically detect group column
    group_column = "group" if "group" in fieldnames else None

    # Split data
    if group_column:
        groups = {}

        for index, row in enumerate(rows):
            group = row[group_column]
            groups.setdefault(group, []).append(index)

        if len(groups) < 2:
            raise ValueError(
                "At least two different groups are required."
            )

        group_names = list(groups.keys())
        rng.shuffle(group_names)

        target_test_rows = round(len(rows) * test_size)

        test_groups = set()
        current_test_rows = 0

        for group in group_names:
            current_distance = abs(
                current_test_rows - target_test_rows
            )
            new_distance = abs(
                current_test_rows + len(groups[group])
                - target_test_rows
            )

            if new_distance < current_distance:
                test_groups.add(group)
                current_test_rows += len(groups[group])

        test_indices = {
            index
            for group in test_groups
            for index in groups[group]
        }

    else:
        indices = list(range(len(rows)))
        rng.shuffle(indices)

        n_test = round(len(rows) * test_size)
        test_indices = set(indices[:n_test])

    # Keep original row order within each split
    train_rows = [
        row for i, row in enumerate(rows)
        if i not in test_indices
    ]

    test_rows = [
        row for i, row in enumerate(rows)
        if i in test_indices
    ]

    # Define output directory
    output_dir = Path(output) if output else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define output paths
    train_path = output_dir / "train_data.tsv"
    test_path = output_dir / "test_data.tsv"

    # Write output files
    for file_path, data in [
        (train_path, train_rows),
        (test_path, test_rows),
    ]:
        with open(
            file_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                delimiter="\t"
            )
            writer.writeheader()
            writer.writerows(data)

    # Update datasets.yml
    datasets_file = Path("data/datasets.yml")

    with open(datasets_file, "r", encoding="utf-8") as file:
        datasets_config = yaml.safe_load(file)

    datasets = datasets_config.setdefault("datasets", {})

    datasets[f"{dataset_id}_train"] = {
        "filename": train_path.name,
        "checksum": ""
    }

    datasets[f"{dataset_id}_test"] = {
        "filename": test_path.name,
        "checksum": ""
    }

    with open(datasets_file, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            datasets_config,
            file,
            sort_keys=False,
            allow_unicode=True
        )

    print(f"Total samples: {len(rows)}")
    print(f"Training samples: {len(train_rows)}")
    print(f"Test samples: {len(test_rows)}")
    print(f"Random seed: {seed}")
    print(f"Group column: {group_column or 'None'}")
    print(f"Output directories: {output_dir}")
    print(f"Updated dataset registry: {datasets_file}")

    return train_path, test_path


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Split a TSV dataset into training and test data."
    )

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset-id", type=str, required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    train_path, test_path = split_data(
        input_file=args.input,
        dataset_id=args.dataset_id,
        test_size=args.test_size,
        seed=args.seed,
        output=args.output
    )