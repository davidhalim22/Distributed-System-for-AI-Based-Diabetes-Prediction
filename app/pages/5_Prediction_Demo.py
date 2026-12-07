"""AI course: explain the prediction for one held-out sample."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import pandas as pd
import streamlit as st

from app import demo as demo_logic
from app import services, ui
from src.config import MODEL_NAMES

ui.page_setup("AI: Explainable Prediction Demo", "Artificial Intelligence")
st.warning(
    "Illustration only. The model is trained on about 50 samples (about 7 diabetic donors) and scores samples from "
    "the same public dataset that it did NOT see during training. It is not a diagnostic tool, and no free-form "
    "input is accepted on purpose."
)
ui.require(services.dataset_summary(), "Dataset file not found. Place GSE38642_final.csv in data/processed/.")


@st.cache_resource(show_spinner="Training the model on this split...")
def get_demo(model_name, seed):
    return demo_logic.train_demo(model_name, seed)


left, right = st.columns(2)
model_name = left.selectbox("Model", list(MODEL_NAMES))
seed = int(right.number_input("Random split seed", min_value=0, max_value=10000, value=42, step=1))
model = get_demo(model_name, seed)

st.subheader("This split")
train_count, test_count, positive_count = st.columns(3)
train_count.metric("Training samples", len(model.X_train))
test_count.metric("Held-out samples", len(model.X_test))
positive_count.metric("Diabetic among held-out", int(model.y_test.sum()))
table_left, table_right = st.columns(2)
table_left.dataframe(model.confusion)
table_right.dataframe(pd.DataFrame(model.metrics.items(), columns=["Metric", "Score"]).round(3), hide_index=True)
st.caption("With about 2 diabetic held-out samples these scores change a lot from split to split.")

st.subheader("Explain one held-out sample")
positions = list(range(len(model.X_test)))
position = st.selectbox("Held-out sample", positions,
                        format_func=lambda i: model.sample_ids[int(model.X_test.index[i])])

result = demo_logic.predict_sample(model, position)
st.metric("Model probability of the diabetic class", f"{result['probability']:.0%}")
st.progress(result["probability"])
st.write("Predicted class: " + ("diabetic" if result["predicted"] else "non-diabetic") + " (threshold 0.5)")
if st.checkbox("Reveal the recorded label"):
    actual = "diabetic" if result["actual"] else "non-diabetic"
    st.write(f"Recorded label: **{actual}** - the prediction was "
             + ("correct." if result["actual"] == result["predicted"] else "wrong."))

contributions = demo_logic.explain_sample(model, position, top_n=10)
contributions["direction"] = contributions["contribution"].map(
    lambda value: "towards diabetic" if value > 0 else "towards non-diabetic")
st.altair_chart(alt.Chart(contributions).mark_bar().encode(
    x=alt.X("contribution:Q", title="SHAP value for this sample"),
    y=alt.Y("gene:N", sort=list(contributions["gene"]), title=None),
    color=alt.Color("direction:N", title=None)))
st.caption("SHAP shows how the model combined gene values for this sample. Scales differ between models "
           "(log-odds for Logistic Regression and XGBoost, probability for Random Forest). "
           "It does not show biological causation.")