"""Explainable prediction demo on held-out samples of the project dataset (no Streamlit code).

It never accepts free-form input: it scores samples that the model has NOT seen
during training, taken from the public GSE38642 data.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import DATASET_PATH, ID_COLUMN, TEST_SIZE
from src.evaluation import evaluate_model
from src.explain import shap_values_frame
from src.preprocessing import split_dataset
from src.task_runner import MODEL_BUILDERS, load_data


@dataclass
class DemoModel:
    pipeline: object
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    sample_ids: dict             # row index -> sample id (e.g. GSM946700)
    metrics: dict                # metrics on this split's held-out samples
    confusion: pd.DataFrame


def train_demo(model_name, seed):
    """Train one model on the random split given by `seed`."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=TEST_SIZE, random_state=seed)

    pipeline = MODEL_BUILDERS[model_name](X_train.shape[1])
    pipeline.fit(X_train, y_train)
    metrics, y_pred, _ = evaluate_model(pipeline, X_test, y_test)

    ids = pd.read_csv(DATASET_PATH, usecols=[ID_COLUMN])[ID_COLUMN]
    matrix = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=[0, 1]),
        index=["Actually non-diabetic", "Actually diabetic"],
        columns=["Predicted non-diabetic", "Predicted diabetic"],
    )
    return DemoModel(pipeline, X_train, X_test, y_test,
                     {int(i): str(ids.iloc[i]) for i in X_test.index}, metrics, matrix)


def predict_sample(demo, position):
    """Probability of the diabetic class for the held-out sample at `position`."""
    row = demo.X_test.iloc[[position]]
    probability = float(demo.pipeline.predict_proba(row)[0, 1])
    return {
        "probability": probability,
        "predicted": int(probability >= 0.5),
        "actual": int(demo.y_test.iloc[position]),
    }


def explain_sample(demo, position, top_n=10):
    """The genes that pushed this sample's prediction the most (SHAP values)."""
    values = shap_values_frame(demo.pipeline, demo.X_train, demo.X_test.iloc[[position]]).iloc[0]
    strongest = values.reindex(values.abs().sort_values(ascending=False).index).head(top_n)
    return strongest.rename("contribution").rename_axis("gene").reset_index()