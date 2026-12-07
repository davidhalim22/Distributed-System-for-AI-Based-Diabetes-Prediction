"""Research Methodology: headline findings per research question."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app import services, ui

ui.page_setup("Research Summary", "Research Methodology")

runs = services.analysed_runs()
run_id = st.selectbox("Run used for the AI results", runs) if runs else None

findings = services.key_findings(run_id)
for item in findings:
    with st.expander(f"{item['rq']}: {item['question']}", expanded=True):
        if item["lines"]:
            for line in item["lines"]:
                st.markdown(f"- {line}")
        else:
            st.info("No results yet for this question.")

st.subheader("Limitations to state in the report")
for text in services.LIMITATIONS:
    st.markdown(f"- {text}")

st.download_button("Download findings as Markdown", data=services.findings_markdown(findings),
                   file_name="key_findings.md", mime="text/markdown")