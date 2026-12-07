import argparse
import subprocess
import sys

from pathlib import Path
from datetime import datetime


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
BIN_DIR = PROJECT_DIR / "bin"


def run_step(script, arguments):
    """
    Execute a Python processing script.
    Stop the workflow if the process fails.
    """

    script_path = BIN_DIR / script

    command = [
        sys.executable,
        str(script_path),
        *map(str, arguments)
    ]

    print(f"\nRunning {script}...")

    subprocess.run(
        command,
        check=True,
        cwd=PROJECT_DIR
    )

    print(f"Finished {script}.")


def create_output_dir(workflow):

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    wd = Path.cwd()
    base_dir = wd / "analyses"
    output_dir = base_dir / workflow / timestamp

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return output_dir


# --------------------------------------------------
# Processes
# --------------------------------------------------

def calculate_checksum(data_file, dataset_id):

    run_step(
        "calculate_checksum.py",
        [
            "--input", data_file,
            "--dataset-id", dataset_id
        ]
    )

def validate_input(data_file, dataset_id):
    run_step(
        "input_validation.py",
        [
            "--input", data_file,
            "--dataset-id", dataset_id
        ]
    )

def eda_quality_integrity(data_file, output):
    run_step(
        "quality_integrity.py",

        [
            "--input", data_file,
            "--output", output
        ]
    )

def eda_data_distribution(data_file, output, class_column, participant_column):
    run_step(
        "data_distribution.py",

        [
            "--input", data_file,
            "--output", output,
            "--class-column", class_column,
            "--participant-column", participant_column,
        ]
    )

def eda_feature_analysis(data_file, class_type, excl_columns, corr_threshold, output):
    run_step(
        "feature_analysis.py",

        [
            "--input", data_file,
            "--class-type", class_type,
            "--exclude-columns", *excl_columns,
            "--correlation_threshold", corr_threshold,
            "--output", output
        ]
    )

def eda_pca(data_file, excl_columns, n_components, output):
    run_step(
        "pca.py",

        [
            "--input", data_file,
            "--exclude-columns", *excl_columns,
            "--n-components", n_components,
            "--output", output
        ]
    )

def process_data(script, input_dir, output, lapse_trials=None, lapse_min_errors=None, lapse_rule=None):
    arguments = ["--input", input_dir, "--output", output]

    # Optional label parameters, only passed if set (otherwise the script defaults apply)
    if lapse_trials is not None:
        arguments += ["--lapse-trials", lapse_trials]
    if lapse_min_errors is not None:
        arguments += ["--lapse-min-errors", lapse_min_errors]
    if lapse_rule is not None:
        arguments += ["--lapse-rule", lapse_rule]

    run_step(script, arguments)

def splitting_data(data_file, dataset_id, test_size, seed, output):
    run_step(
        "splitting_data.py",

        [
            "--input", data_file,
            "--dataset-id", dataset_id,
            "--test-size", test_size,
            "--seed", seed,
            "--output", output
        ]
    )

    # Determine output paths
    output_dir = Path(output) if output else Path.cwd()

    train_data = output_dir / "train_data.tsv"
    test_data = output_dir / "test_data.tsv"

    return train_data, test_data

def train_model(train_data, model_params, model_config, output):
    run_step(
        "train_model.py",
        [
            "--train_data", train_data,
            "--model_params", model_params,
            "--model_config", model_config,
            "--output", output
        ]
    )

def perform_predictions(test_data, model, predictions):
    run_step(
        "perform_predictions.py",
        [
            "--test_data", test_data,
            "--model", model,
            "--output", predictions
        ]
    )

def evaluate_model():
    run_step(
        "evaluate_model.py",

        [
            # TODO: CLI arguments
        ]
    )

# --------------------------------------------------
# Workflows
# --------------------------------------------------

def compute_checksum(args):
    # python main.py --workflow compute_checksum --data <PATH_TO_DATASET> --data-id <DATASET_ID>

    calculate_checksum(args.data, args.data_id)


def run_eda(args):
    # python main.py --workflow eda --data <PATH_TO_DATASET> --data-id <DATASET_ID> --output <OUTPUT_DIR>

    output_eda = create_output_dir("eda")

    validate_input(args.data, args.data_id)
    eda_quality_integrity(args.data, output_eda)
    eda_data_distribution(args.data, output_eda, args.class_column, args.participant_column)
    eda_feature_analysis(args.data, args.class_type, args.excl_columns, args.corr_threshold, output_eda)
    eda_pca(args.data, args.excl_columns, args.n_components, output_eda)


def data_processing(args):
    # python main.py --workflow data_processing --input-dir <EXPORT_DIR> --processing-script <SCRIPT_IN_BIN> \
    #   --lapse-trials <optional: N_TRIALS> --lapse-min-errors <optional: MIN_ERRORS> \
    #   --lapse-rule <optional: count | consecutive>
    # Every processing script must accept --input and --output.

    output_processing = create_output_dir("data_processing")
    process_data(args.processing_script, args.input_dir, output_processing,
                 args.lapse_trials, args.lapse_min_errors, args.lapse_rule)


def dataset_splitting(args):
    # python main.py --workflow dataset_splitting --data <PATH_TO_DATASET> --data-id <DATASET_ID> --test-size <optional: TEST_SIZE> --seed <optional: SEED> --output <OUTPUT_DIR>

    validate_input(args.data, args.data_id)
    data_train, data_test = splitting_data(args.data, args.data_id, args.test_size, args.seed, args.output)
    data_id_train = args.data_id + "_train"
    data_id_test = args.data_id + "_test"
    calculate_checksum(data_train, data_id_train)
    calculate_checksum(data_test, data_id_test)


def model_tuning(args):
    # python main.py --workflow model_tuning --data <PATH_TO_TRAIN_DATA> --data-id <DATASET_ID> \
    #   --tuning-config <CONFIG_1.yaml> [<CONFIG_2.yaml> ...] \
    #   --group-column <optional: CV_GROUP_COLUMN, e.g. sample_id> \
    #   --tuning-exclude-columns <optional: COLUMNS_NOT_USED_AS_FEATURES> \
    #   --normalize-by <optional: z-score features within this column, e.g. sample_id> \
    #   --normalize-columns <optional: only z-score these features, default all> \
    #   --output-tuning <optional: OUTPUT_DIR, default analyses/model_tuning/<timestamp>>
    #
    # Model-specific settings (estimator, param grid, preprocessing, CV folds, scoring)
    # are defined in config/model_tuning/*.yaml -> add a new config to tune a new model.
    # --scaling, --imputation, --cv-folds and --scoring override the config values if set.

    validate_input(args.data, args.data_id)

    if args.output_tuning:
        output_tuning = Path(args.output_tuning)
    else:
        output_tuning = create_output_dir("model_tuning")

    arguments = [
        args.data,
        "--config", *args.tuning_config,
        "--target-column", args.class_column,
        "--sample-id-column", args.participant_column,
        "--group-column", args.group_column or "",
        "--seed", args.seed,
        "--output-dir", output_tuning,
    ]

    if args.tuning_exclude_columns:
        arguments += ["--exclude-columns", *args.tuning_exclude_columns]

    # Optional overrides of the config values
    for option, value in [
        ("--scaling", args.scaling),
        ("--imputation", args.imputation),
        ("--cv-folds", args.cv_folds),
        ("--scoring", args.scoring),
        ("--normalize-by", args.normalize_by),
    ]:
        if value is not None:
            arguments += [option, value]

    if args.normalize_columns:
        arguments += ["--normalize-columns", *args.normalize_columns]

    run_step("model_tuning.py", arguments)

    print(f"Tuning outputs saved to: {output_tuning}")


def model_evaluation(args):
    # python main.py --workflow model_evaluation \
    #   --data-train <PATH_TO_TRAIN_DATA> --data-id-train <TRAIN_DATA_ID> \
    #   --data-test <PATH_TO_TEST_DATA> --data-id-test >TEST_DATA_ID> \
    #   --model-params <PATH_TO_PARAMS_FILE> --model-config <PATH_TO_CONFIG_FILE> --output-model <PATH_TO_MODEL_OUTPUT_DIR> \
    #   --predictions <PREDICTIONS_OUTPUT_DIR>

    output_model = create_output_dir("model_evaluation")

    validate_input(args.data_train, args.data_id_train)
    train_model(args.data_train, args.model_params, args.model_config, output_model)
    validate_input(args.data_test, args.data_id_test)
    perform_predictions(args.data_test, args.model, output_model)
    # TODO: implement and integrate model evaluation
    evaluate_model()


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Wearables data processing pipeline."
    )

    parser.add_argument(
        "--workflow",
        required=True,
        choices=[
            "compute_checksum",
            "run_eda",
            "data_processing",
            "dataset_splitting",
            "model_tuning",
            "model_evaluation"
        ]
    )

    # Workflow parameters
    parser.add_argument("--data", default="demo_data/demo_dataset.tsv")
    parser.add_argument("--data-id", default="demo")
    parser.add_argument("--output", default="demo_data/splitted_data")
    parser.add_argument("--output-eda", default="analyses/eda")
    parser.add_argument("--class-column", default="class")
    parser.add_argument("--participant-column", default="sample_id")
    parser.add_argument("--class-type", default="classification")
    parser.add_argument("--excl-columns", nargs="*", default=[])
    parser.add_argument("--corr-threshold", default=0.90)
    parser.add_argument("--n-components", default=3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-train", default="demo_data/splitted_data/train_data.tsv")
    parser.add_argument("--data-id-train", default="demo_train")
    parser.add_argument("--data-test", default="demo_data/splitted_data/test_data.tsv")
    parser.add_argument("--data-id-test", default="demo_test")
    parser.add_argument("--model-params", default="analyses/model_tuning/demo/logistic_regression_best_params.json")
    parser.add_argument("--model-config", default="analyses/model_tuning/demo/logistic_regression_config.yaml")
    # Model tuning parameters (model-specific settings are in the config files)
    parser.add_argument("--tuning-config", nargs="+", default=["config/model_tuning/logistic_regression.yaml"])
    parser.add_argument("--tuning-exclude-columns", nargs="*", default=[])
    parser.add_argument("--output-tuning", default=None)
    parser.add_argument("--group-column")
    parser.add_argument("--scaling", choices=["standard", "minmax", "robust", "none"], default=None)
    parser.add_argument("--imputation", choices=["mean", "median", "most_frequent"], default=None)
    parser.add_argument("--cv-folds", type=int, default=None)
    parser.add_argument("--scoring", default=None)
    parser.add_argument("--normalize-by", default=None)
    parser.add_argument("--normalize-columns", nargs="*", default=[])
    parser.add_argument("--output-model", default="analyses/model_evaluation")
    parser.add_argument("--model", default="analyses/model_evaluation/demo/trained_model.joblib")
    parser.add_argument("--predictions", default="analyses/model_evaluation/demo/predictions.tsv")
    parser.add_argument("--processing-script", default="data_processing/version_1.py")
    parser.add_argument("--input-dir", default="data/pupil_adhd_data/export")
    parser.add_argument("--lapse-trials", type=int, default=None)
    parser.add_argument("--lapse-min-errors", type=int, default=None)
    parser.add_argument("--lapse-rule", choices=["count", "consecutive"], default=None)

    args = parser.parse_args()

    # Workflow selection
    workflows = {
        "compute_checksum": compute_checksum,
        "run_eda": run_eda,
        "data_processing": data_processing,
        "dataset_splitting": dataset_splitting,
        "model_tuning": model_tuning,
        "model_evaluation": model_evaluation
    }

    workflows[args.workflow](args)


if __name__ == "__main__":
    main()