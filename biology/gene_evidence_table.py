"""Join SHAP and expression results to the literature review by exact feature label."""

import argparse
from pathlib import Path

import pandas as pd

from src.config import BIOLOGY_DIR, STABILITY_DIR
from src.gene_labels import symbols_in

MANUAL_COLUMNS = ["biological_function", "diabetes_relevance", "supporting_reference_doi", "evidence_level", "notes"]
LITERATURE_PATH = Path(__file__).with_name("gene_literature.csv")


def load_literature():
    reviews = pd.read_csv(LITERATURE_PATH, dtype=str, keep_default_na=False).set_index("gene")
    if not reviews.index.is_unique:
        raise ValueError("Expected one literature review per gene.")
    return reviews


def save_literature(table):
    """Keep reviews of genes outside the current run or display limit."""
    reviews = load_literature()
    edits = table.set_index("gene")[MANUAL_COLUMNS].fillna("")
    updated = pd.concat([edits, reviews.loc[~reviews.index.isin(edits.index)]], verify_integrity=True)
    updated.to_csv(LITERATURE_PATH, lineterminator="\n")


def build_evidence(consistent, expression):
    stats = expression.set_index("feature")[["log2_fold_change", "p_value", "adj_p_value"]]
    table = consistent.join(stats, on="gene", validate="one_to_one")
    if table["adj_p_value"].isna().any():
        raise ValueError("Missing expression results. Check that the stability run and expression data match.")
    table.insert(1, "n_genes_in_label", [len(symbols_in(g)) for g in table["gene"]])
    table = table.join(load_literature()[MANUAL_COLUMNS], on="gene", validate="one_to_one")
    table[MANUAL_COLUMNS] = table[MANUAL_COLUMNS].fillna("")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--limit", type=int, default=30, help="number of genes to include")
    args = parser.parse_args()

    # Copy the recorded statistics verbatim without re-rounding small p-values.
    consistent = pd.read_csv(STABILITY_DIR / args.run_id / "consistent_genes.csv",
                             nrows=args.limit, dtype=str, keep_default_na=False)
    expression = pd.read_csv(BIOLOGY_DIR / "differential_expression.csv", dtype=str)
    table = build_evidence(consistent, expression)

    output = BIOLOGY_DIR / "gene_evidence_table.csv"
    table.to_csv(output, index=False)
    print(f"Saved {len(table)} genes to {output}")
    print(f"Complete literature rows: {table[MANUAL_COLUMNS].ne('').all(axis=1).sum()}/{len(table)}")


if __name__ == "__main__":
    main()
