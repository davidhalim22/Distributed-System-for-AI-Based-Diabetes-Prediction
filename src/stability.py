"""Explanation-stability analysis (AI course): selection frequency and Jaccard similarity."""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from src.config import MODEL_NAMES

SUMMARY_COLUMNS = ["comparison", "n_pairs", "jaccard_mean", "jaccard_std"]


def jaccard(a, b):
    """Jaccard similarity |A ∩ B| / |A ∪ B| of two gene collections."""
    a, b = set(a), set(b)
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def top_gene_sets(results, top_n):
    """Return {model: {iteration: [top-N genes]}} using genes with SHAP importance > 0."""
    sets = {}
    for result in results:
        ranked = sorted(
            ((gene, value) for gene, value in result["shap_importance"].items() if value > 0),
            key=lambda item: (-item[1], item[0]),        # ties broken alphabetically
        )
        sets.setdefault(result["model"], {})[result["iteration"]] = [g for g, _ in ranked[:top_n]]
    return {m: sets[m] for m in MODEL_NAMES if m in sets}


def performance_summary(results):
    """Mean and standard deviation of every metric, per model."""
    rows = [{"model": r["model"], **r["metrics"]} for r in results]
    frame = pd.DataFrame(rows)
    summary = frame.groupby("model").agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    order = [m for m in MODEL_NAMES if m in summary.index]
    return summary.loc[order].reset_index()


def selection_frequency(sets_by_iteration):
    """How often each gene appears in the top-N across iterations (one model)."""
    n_iterations = len(sets_by_iteration)
    counts = Counter(gene for genes in sets_by_iteration.values() for gene in genes)
    table = pd.DataFrame(
        [(gene, count, count / n_iterations) for gene, count in counts.items()],
        columns=["gene", "times_selected", "frequency"],
    )
    return table.sort_values(["times_selected", "gene"], ascending=[False, True]).reset_index(drop=True)


def _summarise(name, scores):
    return {
        "comparison": name,
        "n_pairs": len(scores),
        "jaccard_mean": float(np.mean(scores)),
        "jaccard_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else float("nan"),
    }


def between_model_jaccard(sets):
    """Jaccard between two models' top-N sets on the SAME iteration (paired splits)."""
    rows = []
    for model_a, model_b in combinations(sets, 2):
        shared = sorted(set(sets[model_a]) & set(sets[model_b]))
        scores = [jaccard(sets[model_a][i], sets[model_b][i]) for i in shared]
        rows.append(_summarise(f"{model_a} vs {model_b}", scores))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def across_iteration_jaccard(sets):
    """Jaccard between every pair of iterations, for one model at a time.

    Pairs share training samples, so they are not independent: treat the
    standard deviation as descriptive.
    """
    rows = []
    for model, by_iteration in sets.items():
        scores = [jaccard(by_iteration[i], by_iteration[j]) for i, j in combinations(sorted(by_iteration), 2)]
        rows.append(_summarise(model, scores))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def consistent_genes(frequencies, threshold):
    """Genes ranked by how consistently ALL models place them in their top-N."""
    wide = pd.concat({m: t.set_index("gene")["frequency"] for m, t in frequencies.items()}, axis=1).fillna(0.0)
    wide["min_frequency"] = wide.min(axis=1)
    wide["mean_frequency"] = wide[list(frequencies)].mean(axis=1)
    wide["consistent"] = wide["min_frequency"] >= threshold
    wide = wide.sort_values(["consistent", "min_frequency", "mean_frequency"], ascending=False)
    return wide.rename_axis("gene").reset_index()


def consistency_summary(genes, thresholds=(0.3, 0.5, 0.7)):
    """Apply inclusive cutoffs to the lowest selection frequency across models."""
    rows = []
    for threshold in thresholds:
        selected = genes.loc[genes["min_frequency"] >= threshold, "gene"]
        rows.append({"threshold": threshold, "n_genes": len(selected), "genes": ", ".join(selected)})
    return pd.DataFrame(rows)
