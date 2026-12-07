"""Plot pooled vs. per-child AUROC for several model tuning runs side by side.

Usage:
    python exploratory_analyses/plot_per_child_auroc.py \
        --run <TUNING_DIR_1> "<label 1>" --run <TUNING_DIR_2> "<label 2>" ... \
        --output <OUTPUT_DIR>

    Use "\\n" in a label for a line break on the x-axis.

Input:
    tuning output folders on which per_child_auroc.py has already been run, i.e.
    each one contains per_child_auroc.csv and summary.txt

Output:
    pooled_vs_per_child_auroc.png  one column of dots per run and model: every dot is
                                   the AUROC of one child, the black line the mean over
                                   children, the diamond the pooled AUROC
    pooled_vs_per_child_auroc.csv  the same numbers as a table (pooled, per-child mean
                                   and SD, children above 0.5, children evaluated)
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # write plots to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = [  # (column in per_child_auroc.csv, name, color)
    ("logistic_regression", "Logistic regression", "#257de0"),
    ("random_forest", "Random forest", "#f47230"),
]
GROUP_STEP = 1.5    # distance between runs on the x-axis
MODEL_STEP = 0.4    # distance between the two models of one run


def read_run(tuning_dir):
    per_child = pd.read_csv(tuning_dir / "per_child_auroc.csv")
    summary = (tuning_dir / "summary.txt").read_text(encoding="utf-8")
    pooled = {
        m: float(re.search(rf"{m}\s+pooled ([\d.]+)", summary).group(1))
        for m, _, _ in MODELS if m in per_child.columns
    }
    return per_child, pooled


def plot(runs, output):
    fig, ax = plt.subplots(figsize=(max(12, 4.2 * len(runs)), 6.2), dpi=150)  # wider for more runs
    rng = np.random.default_rng(0)
    rows = []
    n_children = set()

    for i, (tuning_dir, label) in enumerate(runs):
        per_child, pooled = read_run(tuning_dir)
        for j, (model, name, color) in enumerate(MODELS):
            if model not in pooled:
                continue
            x = GROUP_STEP * i + (j - 0.5) * MODEL_STEP
            # labels outside the dots: left of the first model, right of the second
            tx, ha = (x - 0.15, "right") if j == 0 else (x + 0.15, "left")
            aucs = per_child[model].dropna()
            n_children.add(len(aucs))

            ax.scatter(x + rng.uniform(-0.09, 0.09, len(aucs)), aucs, s=22, color=color, alpha=0.55,
                       edgecolor="white", linewidth=0.8, zorder=3,
                       label=f"{name}: AUROC of one child" if i == 0 else None)
            ax.hlines(aucs.mean(), x - 0.14, x + 0.14, color="#191919", linewidth=2.2, zorder=4)
            ax.scatter(x, pooled[model], marker="D", s=60, facecolor="white", edgecolor="#191919",
                       linewidth=1.6, zorder=5,
                       label="Pooled AUROC (all children together)" if i == 0 and j == 0 else None)

            # move the two labels apart if the values are close
            offset = 0.018 if abs(pooled[model] - aucs.mean()) < 0.03 else 0
            box = dict(facecolor="white", edgecolor="none", pad=1)
            ax.text(tx, aucs.mean() - offset, f"mean {aucs.mean():.3f}", va="center", ha=ha,
                    fontsize=8.5, color="#191919", bbox=box, zorder=6)
            ax.text(tx, pooled[model] + offset, f"pooled {pooled[model]:.3f}", va="center", ha=ha,
                    fontsize=8.5, color="#5c5c5c", bbox=box, zorder=6)

            rows.append({
                "setting": label.replace("\n", " "), "model": name, "pooled": pooled[model],
                "per_child_mean": aucs.mean(), "per_child_sd": aucs.std(),
                "children_above_0.5": int((aucs > 0.5).sum()), "children_evaluated": len(aucs),
            })

    ax.axhline(0.5, color="#9c9c9c", linestyle="--", linewidth=1, zorder=1)
    ax.text(GROUP_STEP / 2, 0.495, "chance (0.5)", va="top", ha="center", fontsize=8, color="#5c5c5c")
    ax.set_xticks([GROUP_STEP * i for i in range(len(runs))], [label for _, label in runs])
    ax.set_xlim(-0.95, GROUP_STEP * (len(runs) - 1) + 0.95)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0, 0.9)
    children = f"{n_children.pop()} children" if len(n_children) == 1 else "children"
    fig.suptitle("Lapse prediction: pooled AUROC looks better than the per-child AUROC "
                 f"(black line = mean over {children})", x=0.01, ha="left", fontsize=10.5)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.04), fontsize=8.5, ncol=3)
    fig.tight_layout()

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "pooled_vs_per_child_auroc.png")
    table = pd.DataFrame(rows)
    table.to_csv(output / "pooled_vs_per_child_auroc.csv", index=False)
    print(table.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("TUNING_DIR", "LABEL"),
                        help="tuning output folder and its label on the x-axis (repeat for every run)")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    runs = [(Path(d), label.replace("\\n", "\n")) for d, label in a.run]
    plot(runs, a.output)


if __name__ == "__main__":
    main()
