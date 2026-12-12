"""Turn the task results of a run into the AI-course result tables and figures."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import CONSISTENCY_THRESHOLD, STABILITY_DIR, TOP_N_GENES
from src.run_store import load_task_results
from src.stability import (
    across_iteration_jaccard,
    between_model_jaccard,
    consistency_summary,
    consistent_genes,
    performance_summary,
    selection_frequency,
    top_gene_sets,
)


def plot_jaccard(between, across, path):
    labels = list(between["comparison"]) + list(across["comparison"])
    means = list(between["jaccard_mean"]) + list(across["jaccard_mean"])
    stds = list(between["jaccard_std"]) + list(across["jaccard_std"])
    colors = ["tab:blue"] * len(between) + ["tab:orange"] * len(across)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(labels)), means, yerr=stds, color=colors, capsize=4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Jaccard similarity")
    ax.set_title("Between-model (blue) and across-iteration (orange) similarity of top genes")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_selection_frequency(frequencies, path, top=15):
    fig, axes = plt.subplots(1, len(frequencies), figsize=(5 * len(frequencies), 6), sharex=True, squeeze=False)
    for ax, (model, table) in zip(axes[0], frequencies.items()):
        head = table.head(top).iloc[::-1]
        ax.barh(head["gene"], head["frequency"])
        ax.set_title(model)
        ax.set_xlabel("Fraction of iterations in top genes")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--top-n", type=int, default=TOP_N_GENES)
    parser.add_argument("--threshold", type=float, default=CONSISTENCY_THRESHOLD)
    args = parser.parse_args()

    results = load_task_results(args.run_id)
    output = STABILITY_DIR / args.run_id
    output.mkdir(parents=True, exist_ok=True)

    sets = top_gene_sets(results, args.top_n)
    frequencies = {model: selection_frequency(by_iteration) for model, by_iteration in sets.items()}

    performance = performance_summary(results)
    between = between_model_jaccard(sets)
    across = across_iteration_jaccard(sets)
    consistent = consistent_genes(frequencies, args.threshold)
    long_frequency = pd.concat([t.assign(model=m) for m, t in frequencies.items()])

    performance.to_csv(output / "performance_summary.csv", index=False)
    long_frequency.to_csv(output / "selection_frequency.csv", index=False)
    between.to_csv(output / "jaccard_between_models.csv", index=False)
    across.to_csv(output / "jaccard_across_iterations.csv", index=False)
    consistent.to_csv(output / "consistent_genes.csv", index=False)
    consistency_summary(consistent).to_csv(output / "consistency_thresholds.csv", index=False)
    plot_jaccard(between, across, output / "jaccard_similarity.png")
    plot_selection_frequency(frequencies, output / "selection_frequency.png")

    print(f"Iterations analysed: {len(next(iter(sets.values())))}")
    print("\nPerformance (mean over iterations):")
    print(performance.filter(regex="model|balanced_accuracy_mean|recall_mean|pr_auc_mean").round(3).to_string(index=False))
    print("\nBetween-model Jaccard:\n", between.round(3).to_string(index=False))
    print("\nAcross-iteration Jaccard:\n", across.round(3).to_string(index=False))
    print(f"\nConsistent genes (top-{args.top_n} in >= {args.threshold:.0%} of iterations, all models): "
          f"{int(consistent['consistent'].sum())}")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
