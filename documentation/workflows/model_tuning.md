# Model Tuning

## Type

Workflow

## Description

The model tuning workflow validates a training dataset and searches logistic-regression
hyperparameters using cross-validation. Set `--group-column` when rows from the same
participant must stay together during validation.

## Quick Start

```powershell
python main.py --workflow model_tuning --data <TRAIN_DATA.tsv> --data-id <DATASET_ID>
```

The dataset ID must be registered with a checksum in `data/datasets.yml`. By default,
the tuning results are written to `analyses/model_tuning/demo`; use `--output-tuning`
to choose another directory.

## Parameters

| Parameter | Default | Purpose |
| --- | --- | --- |
| `--class-column` | `class` | Target column |
| `--participant-column` | `sample_id` | Sample ID column excluded from features |
| `--group-column` | | Optional group column for stratified group cross-validation |
| `--scaling` | `standard` | Scaler: `standard`, `minmax`, `robust`, or `none` |
| `--imputation` | `median` | Missing-value strategy |
| `--cv-folds` | `5` | Maximum number of cross-validation folds |
| `--scoring` | `balanced_accuracy` | Scikit-learn scoring metric |
| `--output-tuning` | `analyses/model_tuning/demo` | Directory for tuning outputs |

The output directory contains the best-parameter JSON and model-config YAML consumed
by `train_model.py`, plus cross-validation results and a tuning report.
