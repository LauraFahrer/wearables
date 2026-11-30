# TRAIN_MODEL

## Type

Process

## Upstream Processes

- input_validation

## Downstream Processes

- input_validation
- perform_predictions
- evaluate_model

## Input

- training dataset (tsv file)
- best obtained model parameters (json file)
- further model configurations (yaml file)

## Output

- trained_model.joblib

## Description

The process train_model trains the final machine learning model using the complete training dataset, the best hyperparameters obtained during the model tuning workflow and further model configurations. The fitted model is saved as a serialized .joblib file for subsequent predictions on the independent test set in this workflow.