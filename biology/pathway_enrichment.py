"""Pathway enrichment with g:Profiler (Computational Biology course). Needs internet access."""

import argparse

import pandas as pd
from gprofiler import GProfiler

from src.config import BIOLOGY_DIR, DATASET_PATH, ID_COLUMN, STABILITY_DIR, TARGET_COLUMN
from src.gene_labels import single_symbol

SOURCES = ["GO:BP", "KEGG", "REAC"]
MIN_QUERY_GENES = 5
FDR_THRESHOLD = 0.05


def background_symbols():
    """Every gene in the dataset that maps to exactly one symbol."""
    columns = pd.read_csv(DATASET_PATH, nrows=0).columns
    genes = [c for c in columns if c not in (ID_COLUMN, TARGET_COLUMN)]
    return sorted({symbol for symbol in map(single_symbol, genes) if symbol})


def query_from_expression(top_n):
    table = pd.read_csv(BIOLOGY_DIR / "differential_expression.csv").dropna(subset=["gene_symbol"])
    significant = table[table["adj_p_value"] < FDR_THRESHOLD]
    if len(significant) >= MIN_QUERY_GENES:
        return list(significant["gene_symbol"].unique()), f"genes with FDR < {FDR_THRESHOLD}"
    return (list(table.head(top_n)["gene_symbol"].unique()),
            f"EXPLORATORY: top {top_n} genes by p-value, not significant after FDR correction")


def query_from_shap(run_id):
    table = pd.read_csv(STABILITY_DIR / run_id / "consistent_genes.csv")
    symbols = [single_symbol(gene) for gene in table.loc[table["consistent"], "gene"]]
    return [s for s in symbols if s], "genes consistently ranked by SHAP"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["expression", "shap"], default="expression")
    parser.add_argument("--run-id", help="required for --source shap")
    parser.add_argument("--top-n", type=int, default=100, help="fallback size for --source expression")
    args = parser.parse_args()

    if args.source == "shap":
        if not args.run_id:
            raise SystemExit("--run-id is required with --source shap")
        query, note = query_from_shap(args.run_id)
    else:
        query, note = query_from_expression(args.top_n)

    if len(query) < 2:
        raise SystemExit("Not enough genes with an unambiguous symbol for enrichment.")

    result = GProfiler(return_dataframe=True).profile(
        organism="hsapiens",
        query=query,
        sources=SOURCES,
        background=background_symbols(),          # only genes that were measured
        domain_scope="custom",
        user_threshold=0.05,
        significance_threshold_method="g_SCS",
    )

    BIOLOGY_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(BIOLOGY_DIR / f"pathway_enrichment_{args.source}.csv", index=False)
    (BIOLOGY_DIR / f"pathway_enrichment_{args.source}_notes.txt").write_text(
        f"Selection: {note}\nQuery genes: {len(query)}\n", encoding="utf-8")

    print(f"Selection: {note} | query genes: {len(query)} | enriched terms: {len(result)}")


if __name__ == "__main__":
    main()