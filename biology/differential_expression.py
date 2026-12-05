"""Differential expression, diabetic vs non-diabetic (Computational Biology course).

Welch's t-test per gene with Benjamini-Hochberg correction. The expression
values are already RMA-normalised log2 values, so the difference of the group
means is the log2 fold change. Do not normalise again.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.config import BIOLOGY_DIR
from src.gene_labels import single_symbol
from src.preprocessing import load_dataset, prepare_features_target

FDR_THRESHOLD = 0.05


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    result = np.empty(len(p))
    result[order] = np.clip(adjusted, 0, 1)
    return result


def differential_expression(X, y):
    diabetic = X[y == 1]
    control = X[y == 0]

    t_statistic, p_value = stats.ttest_ind(diabetic.to_numpy(), control.to_numpy(), equal_var=False, axis=0)
    p_value = np.nan_to_num(p_value, nan=1.0)        # genes with no variance in either group

    table = pd.DataFrame({
        "feature": X.columns,
        "gene_symbol": [single_symbol(c) or "" for c in X.columns],
        "mean_diabetic": diabetic.mean().to_numpy(),
        "mean_non_diabetic": control.mean().to_numpy(),
    })
    table["log2_fold_change"] = table["mean_diabetic"] - table["mean_non_diabetic"]
    table["t_statistic"] = t_statistic
    table["p_value"] = p_value
    table["adj_p_value"] = benjamini_hochberg(p_value)
    return table.sort_values("p_value").reset_index(drop=True)


def main():
    X, y = prepare_features_target(load_dataset())
    table = differential_expression(X, y)

    BIOLOGY_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(BIOLOGY_DIR / "differential_expression.csv", index=False)

    significant = int((table["adj_p_value"] < FDR_THRESHOLD).sum())
    print(f"Genes tested: {len(table)} | significant at FDR < {FDR_THRESHOLD}: {significant}")
    print(table.head(10)[["feature", "log2_fold_change", "p_value", "adj_p_value"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()