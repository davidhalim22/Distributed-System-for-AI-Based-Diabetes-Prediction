"""Computational Biology: differential expression, pathways and the gene evidence table."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app import services, ui
from biology.gene_evidence_table import MANUAL_COLUMNS

ui.page_setup("Computational Biology: Genes and Pathways", "Computational Biology")

expression_tab, pathway_tab, evidence_tab = st.tabs(["Differential expression", "Pathways", "Gene evidence table"])

with expression_tab:
    table = services.load_expression()
    if table is None:
        st.info("No differential-expression results yet. Run `python run_all.py biology`.")
    else:
        left, right = st.columns(2)
        fdr = left.slider("FDR threshold", min_value=0.01, max_value=0.25, value=0.05, step=0.01)
        min_fold_change = right.slider("Minimum |log2 fold change|", min_value=0.0, max_value=2.0, value=0.0, step=0.1)

        significant = (table["adj_p_value"] < fdr) & (table["log2_fold_change"].abs() >= min_fold_change)
        table = table.assign(result=significant.map({True: "significant", False: "not significant"}))

        tested, passing = st.columns(2)
        tested.metric("Genes tested", len(table))
        passing.metric("Significant", int(significant.sum()))
        if not significant.any():
            st.caption("No genes pass the selected thresholds.")

        st.scatter_chart(table, x="log2_fold_change", y="neg_log10_p", color="result")

        query = st.text_input("Find a gene", value="")
        shown = table[table["feature"].str.contains(query, case=False, regex=False)] if query else table
        st.dataframe(shown[["feature", "log2_fold_change", "p_value", "adj_p_value", "result"]].head(200),
                     hide_index=True)

with pathway_tab:
    found = services.load_pathways()
    if not found:
        st.info("No pathway results yet. They need internet access: `python run_all.py biology`.")
    else:
        source = st.selectbox("Gene list", list(found))
        st.caption(found[source]["notes"])
        result = found[source]["table"]
        if result is None or result.empty:
            st.info("No enriched pathways were found for this gene list.")
        else:
            wanted = ["source", "name", "p_value", "term_size", "query_size", "intersection_size"]
            st.dataframe(result[[c for c in wanted if c in result]], hide_index=True)

with evidence_tab:
    evidence = services.load_evidence()
    if evidence is None:
        st.info("No evidence table yet. Run `python run_all.py biology` after the `ai` stage.")
    else:
        st.write("The table combines SHAP frequency and differential expression with a literature review. "
                 "The DOI may document gene function alone when no diabetes evidence was found.")
        st.caption("Direct evidence concerns human pancreatic tissue or islets in type 2 diabetes. "
                   "Indirect evidence includes other tissues, related RNA forms and experimental models. "
                   "Saving updates the literature notes for these genes across runs.")
        edited = st.data_editor(
            evidence,
            hide_index=True,
            disabled=[c for c in evidence.columns if c not in MANUAL_COLUMNS],
            column_config={"evidence_level": st.column_config.SelectboxColumn(
                "Evidence level", options=services.EVIDENCE_LEVELS)},
            key="evidence_editor",
        )
        if st.button("Save evidence table"):
            services.save_evidence(edited)
            st.success("Saved to results/biology/gene_evidence_table.csv")
        st.download_button("Download as CSV", data=edited.to_csv(index=False),
                           file_name="gene_evidence_table.csv", mime="text/csv")
