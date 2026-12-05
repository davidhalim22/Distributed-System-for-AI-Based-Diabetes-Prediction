"""Statistical comparison of the three models (Research Methodology course).

Every iteration gives all models the same train/test split, so the scores are
paired. Repeated random splits overlap, so the p-values are optimistic: report
them as descriptive evidence, not as proof.
"""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import MODEL_NAMES, STABILITY_DIR
from src.run_store import load_task_results

METRICS = ("balanced_accuracy", "recall", "f1", "roc_auc", "pr_auc")
N_BOOTSTRAP = 10_000
SEED = 42


def scores_by_model(results, metric):
    """DataFrame: one row per iteration, one column per model."""
    rows = [{"iteration": r["iteration"], "model": r["model"], "score": r["metrics"][metric]} for r in results]
    wide = pd.DataFrame(rows).pivot(index="iteration", columns="model", values="score")
    return wide[[m for m in MODEL_NAMES if m in wide.columns]].dropna()


def bootstrap_ci(values, rng):
    """95% percentile bootstrap confidence interval of the mean."""
    resamples = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True).mean(axis=1)
    return np.percentile(resamples, [2.5, 97.5])


def holm_adjust(p_values):
    """Holm-Bonferroni correction."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    result = np.empty(len(p))
    result[order] = np.clip(adjusted, 0, 1)
    return result


def paired_wilcoxon(a, b):
    try:
        return float(stats.wilcoxon(a, b).pvalue)
    except ValueError:                        # all paired differences are zero
        return 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    results = load_task_results(args.run_id)
    rng = np.random.default_rng(SEED)
    interval_rows, test_rows = [], []

    for metric in METRICS:
        scores = scores_by_model(results, metric)

        for model in scores.columns:
            low, high = bootstrap_ci(scores[model].to_numpy(), rng)
            interval_rows.append({"metric": metric, "model": model, "n_iterations": len(scores),
                                  "mean": scores[model].mean(), "ci_low": low, "ci_high": high})

        friedman_p = float(stats.friedmanchisquare(*[scores[m] for m in scores.columns]).pvalue)
        pairs = list(combinations(scores.columns, 2))
        raw = [paired_wilcoxon(scores[a], scores[b]) for a, b in pairs]
        for (a, b), p, p_adj in zip(pairs, raw, holm_adjust(raw)):
            test_rows.append({"metric": metric, "comparison": f"{a} vs {b}", "friedman_p": friedman_p,
                              "mean_difference": (scores[a] - scores[b]).mean(),
                              "wilcoxon_p": p, "wilcoxon_p_holm": p_adj})

    output = STABILITY_DIR / args.run_id
    output.mkdir(parents=True, exist_ok=True)
    intervals, tests = pd.DataFrame(interval_rows), pd.DataFrame(test_rows)
    intervals.to_csv(output / "confidence_intervals.csv", index=False)
    tests.to_csv(output / "model_tests.csv", index=False)

    print(intervals.round(3).to_string(index=False))
    print()
    print(tests.round(4).to_string(index=False))
    print(f"\nSaved to {output}")


if __name__ == "__main__":
    main()