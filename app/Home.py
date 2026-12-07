"""Start page: project overview and which results already exist.

Run the app from the project root:   streamlit run app/Home.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes `src` and `app` importable

import pandas as pd
import streamlit as st

from app import services, ui

ui.page_setup(
    "Explainable and Distributed Machine Learning for Type 2 Diabetes",
    "Artificial Intelligence | Computational Biology | Distributed Systems | Research Methodology",
)

st.write(
    "Logistic Regression, Random Forest and XGBoost are trained on human pancreatic-islet gene-expression data "
    "(GEO GSE38642), explained with SHAP, checked for consistency with Jaccard similarity, compared with "
    "differential-expression and pathway analysis, and executed on a RabbitMQ worker system."
)

summary = services.dataset_summary()
if summary is None:
    st.error("Dataset file not found. Place GSE38642_final.csv in data/processed/.")
else:
    samples, diabetic, non_diabetic, features = st.columns(4)
    samples.metric("Samples", summary["samples"])
    diabetic.metric("Diabetic", summary["diabetic"])
    non_diabetic.metric("Non-diabetic", summary["non_diabetic"])
    features.metric("Gene features", f"{summary['features']:,}")

st.subheader("Project status")
status = pd.DataFrame(services.project_status())
st.progress(float(status["done"].mean()), text=f"{int(status['done'].sum())} of {len(status)} result groups available")
status["state"] = status["done"].map({True: "Done", False: "Not yet"})
st.dataframe(status[["course", "item", "state", "detail"]], hide_index=True)

st.subheader("Pages")
st.markdown(
    """
- **AI Models** - performance, important genes, Jaccard stability, statistics
- **Biology** - volcano plot, pathways, editable gene evidence table
- **Distributed Systems** - scaling, worker timeline, failure test, live queue
- **Research Summary** - headline findings per research question, ready to copy into the report
- **Prediction Demo** - explain single held-out samples
- **Run Experiments** - start the pipeline from the browser and watch the log
"""
)