"""Gene evidence table for the literature check (Computational Biology + AI).

Joins the SHAP-consistency results with the differential-expression results
and leaves empty columns for the group to fill in from papers. Biological
functions are deliberately NOT generated automatically.
"""

import argparse

import pandas as pd

from src.config import BIOLOGY_DIR, STABILITY_DIR
from src.gene_labels import symbols_in

MANUAL_COLUMNS = ["biological_function", "diabetes_relevance", "supporting_reference_doi", "evidence_level", "notes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--limit", type=int, default=30, help="number of genes to include")
    args = parser.parse_args()

    consistent = pd.read_csv(STABILITY_DIR / args.run_id / "consistent_genes.csv").head(args.limit)
    expression = pd.read_csv(BIOLOGY_DIR / "differential_expression.csv")
    expression = expression[["feature", "log2_fold_change", "p_value", "adj_p_value"]]

    table = consistent.merge(expression, left_on="gene", right_on="feature", how="left").drop(columns="feature")
    table.insert(1, "n_genes_in_label", [len(symbols_in(g)) for g in table["gene"]])
    for column in MANUAL_COLUMNS:
        table[column] = ""

    output = BIOLOGY_DIR / "gene_evidence_table.csv"
    table.to_csv(output, index=False)
    print(f"Saved {len(table)} genes to {output}")
    print("Fill the empty columns manually from published papers (cite the DOI).")


if __name__ == "__main__":
    main()