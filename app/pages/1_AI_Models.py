"""AI course: model performance, SHAP gene importance and explanation stability."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import streamlit as st

from app import services, ui
from src.stability import consistency_summary

ui.page_setup("AI: Models, SHAP and Stability", "Artificial Intelligence, Research Methodology")

runs = services.analysed_runs()
ui.require(runs, "No analysed run yet. Open **Run Experiments** and start the `ai` stage.")

run_id = st.selectbox("Experiment run", runs)
info = services.run_summary(run_id)
if info:
    st.caption(f"{info['completed_tasks']} tasks completed in {info['wall_time_seconds']:.1f} s "
               f"({info['mode']} run, tag '{info['tag']}').")
analysis = services.load_analysis(run_id)

performance_tab, genes_tab, stability_tab, stats_tab = st.tabs(
    ["Performance", "Important genes", "Stability", "Statistics"])

with performance_tab:
    intervals = analysis["intervals"]
    if intervals is not None:
        metric = st.selectbox("Metric", list(intervals["metric"].unique()))
        data = intervals[intervals["metric"] == metric]
        bars = alt.Chart(data).mark_bar().encode(
            x=alt.X("model:N", sort=None, title=None), y=alt.Y("mean:Q", title=metric))
        whiskers = alt.Chart(data).mark_rule(color="black").encode(
            x=alt.X("model:N", sort=None), y="ci_low:Q", y2="ci_high:Q")
        st.altair_chart(bars + whiskers)
        st.caption("Bars: mean over all iterations. Whiskers: 95% bootstrap confidence interval.")
    if analysis["performance"] is not None:
        st.dataframe(analysis["performance"].round(3), hide_index=True)

with genes_tab:
    frequency = analysis["frequency"]
    if frequency is None:
        st.info("No selection-frequency table for this run.")
    else:
        model = st.selectbox("Model", list(frequency["model"].unique()))
        top_n = st.slider("Genes shown", min_value=5, max_value=30, value=15)
        data = frequency[frequency["model"] == model].head(top_n)
        st.altair_chart(alt.Chart(data).mark_bar().encode(
            x=alt.X("frequency:Q", title="Fraction of iterations in the top genes", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("gene:N", sort="-x", title=None)))
        st.dataframe(data, hide_index=True)
        st.caption("SHAP describes how the model uses a gene. It does not show that the gene causes diabetes.")

with stability_tab:
    st.markdown("Jaccard similarity = shared genes / all genes in the two top lists "
                "(1 = identical lists, 0 = no overlap).")
    left, right = st.columns(2)
    with left:
        st.subheader("Between models (same split)")
        if analysis["between"] is not None:
            st.bar_chart(analysis["between"].set_index("comparison")["jaccard_mean"])
            st.dataframe(analysis["between"].round(3), hide_index=True)
    with right:
        st.subheader("Across iterations (same model)")
        if analysis["across"] is not None:
            st.bar_chart(analysis["across"].set_index("comparison")["jaccard_mean"])
            st.dataframe(analysis["across"].round(3), hide_index=True)
    if analysis["consistent"] is not None:
        st.subheader("Consistent genes")
        st.caption("A gene must reach the threshold in every model. The cutoffs include ties.")
        summary = consistency_summary(analysis["consistent"])
        summary["threshold"] = summary["threshold"].map("{:.0%}".format)
        st.dataframe(summary.rename(columns={"threshold": "Minimum frequency", "n_genes": "Count",
                                             "genes": "Genes"}), hide_index=True)
        st.dataframe(analysis["consistent"].round(3), hide_index=True)

with stats_tab:
    if analysis["intervals"] is None:
        st.info("Run `python run_all.py ai` to create the statistical tests.")
    else:
        st.subheader("95% bootstrap confidence intervals")
        st.dataframe(analysis["intervals"].round(3), hide_index=True)
        st.subheader("Friedman and paired Wilcoxon tests (Holm-corrected)")
        st.dataframe(analysis["tests"].round(4), hide_index=True)
        st.caption("The random splits overlap, so these p-values are optimistic. Report them as descriptive evidence.")
