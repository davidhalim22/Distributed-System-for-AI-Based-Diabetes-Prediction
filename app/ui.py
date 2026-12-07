"""Small Streamlit helpers shared by all pages."""

import streamlit as st

DISCLAIMER = (
    "Research prototype built on a public dataset of 63 pancreatic-islet samples. "
    "It is not a diagnostic tool and must not be used for medical decisions."
)


def page_setup(title, courses=""):
    """Must be the first Streamlit call of a page."""
    st.set_page_config(page_title="Diabetes ML Research", layout="wide")
    st.title(title)
    if courses:
        st.caption(f"Course: {courses}")
    st.caption(DISCLAIMER)


def require(value, message):
    """Show `message` and stop the page when `value` is None or empty."""
    if value is None or len(value) == 0:
        st.info(message)
        st.stop()