"""Pooled vs. per-child AUROC of the models from a model tuning run.

Usage:
    python exploratory_analyses/per_child_auroc.py --input <TRIAL_TABLE.tsv> \
        --tuning-dir <MODEL_TUNING_OUTPUT_DIR> [--output <OUTPUT_DIR>]

Input:
    trial table (.tsv) that was used for tuning, and the output folder of
    bin/model_tuning.py (<model>_config.yaml, <model>_best_params.json,
    <model>_tuning_report.json for every tuned model)

What it does:
    Rebuilds every tuned model with its best parameters and the same settings as
    the tuning run (excluded columns, per-child normalisation, preprocessing, CV
    folds, seed), predicts every row out of fold (the child is never in the
    training folds), and scores the predictions in two ways:
      pooled     one AUROC over all rows of all children. Also rewards telling
                 children with many lapses from children with few apart.
      per child  AUROC within each child, then the mean over children. Only
                 rewards predicting *when* a lapse happens within a child.
    A large gap between the two means the model mostly separates children.

Output:
    per_child_auroc.csv  AUROC of every model for every child
    summary.txt          pooled AUROC and mean per-child AUROC per model
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

# reuse data loading, normalisation and pipeline of the tuning step
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import model_tuning as mt  # noqa: E402


def load_model(tuning_dir, name):
    with open(tuning_dir / f"{name}_config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)["model"]
    with open(tuning_dir / f"{name}_best_params.json", encoding="utf-8") as f:
        best_params = json.load(f)
    with open(tuning_dir / f"{name}_tuning_report.json", encoding="utf-8") as f:
        report = json.load(f)
    return config, best_params, report


def out_of_fold(config, best_params, report, input_file):
    preprocessing = config["preprocessing"]
    X, y, groups = mt.load_data(
        input_file, config["target_column"], config["sample_id_column"],
        config["group_column"], config["exclude_columns"], preprocessing.get("normalize_by"),
        preprocessing.get("normalize_columns"),
    )
    if groups is None:
        raise ValueError("The tuning run had no group column: per-child AUROC needs one.")

    tuning = {
        "estimator": config["estimator"],
        "estimator_params": {**config.get("estimator_params", {}), **best_params},
        "preprocessing": preprocessing,
    }
    pipeline = mt.build_pipeline(tuning, report["seed"])
    cv = StratifiedGroupKFold(n_splits=report["cv_folds"], shuffle=True, random_state=report["seed"])
    proba = cross_val_predict(pipeline, X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    return pd.DataFrame({"child": groups.values, "y": y.values, "proba": proba})


def per_child(pred):
    return pd.Series({
        child: roc_auc_score(g.y, g.proba)
        for child, g in pred.groupby("child") if g.y.nunique() == 2
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tuning-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="default: the tuning dir")
    a = parser.parse_args()
    output = a.output or a.tuning_dir
    output.mkdir(parents=True, exist_ok=True)

    names = sorted(p.name.removesuffix("_config.yaml") for p in a.tuning_dir.glob("*_config.yaml")
                   if not p.name.endswith("_tuning_config.yaml"))
    if not names:
        raise ValueError(f"No tuned models found in {a.tuning_dir}.")

    lines = [f"Input: {a.input}", f"Tuning run: {a.tuning_dir}", ""]
    per_child_table = {}
    for name in names:
        config, best_params, report = load_model(a.tuning_dir, name)
        pred = out_of_fold(config, best_params, report, a.input)
        aucs = per_child(pred)
        per_child_table[name] = aucs
        n_children = pred.child.nunique()
        lines.append(
            f"{name:22s} pooled {roc_auc_score(pred.y, pred.proba):.3f} | "
            f"per child mean {aucs.mean():.3f} (SD {aucs.std():.3f}, "
            f"above 0.5 for {(aucs > 0.5).sum()} of {len(aucs)} children; "
            f"{n_children - len(aucs)} of {n_children} children left out: only one class)"
        )
        lines.append(f"{'':22s} normalize_by: {config['preprocessing'].get('normalize_by')}, "
                     f"normalize_columns: {config['preprocessing'].get('normalize_columns') or 'all'}")
        lines.append(f"{'':22s} best params: {best_params}")

    pd.DataFrame(per_child_table).rename_axis("child").to_csv(output / "per_child_auroc.csv")
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
