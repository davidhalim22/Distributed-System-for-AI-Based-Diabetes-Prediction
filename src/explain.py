"""SHAP explanations for a fitted model pipeline (AI course)."""

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression


def _positive_class_values(raw):
    """Return the positive-class SHAP values as a (samples, features) array.

    Depending on the SHAP version and model, the explainer returns a list of
    arrays, a 3-D array (samples, features, classes) or a plain 2-D array.
    """
    if isinstance(raw, list):
        return np.asarray(raw[1])
    raw = np.asarray(raw)
    return raw[:, :, 1] if raw.ndim == 3 else raw


def shap_values_frame(pipeline, X_background, X_explain):
    """SHAP values of the positive class for every gene the pipeline selected.

    Args:
        pipeline: fitted pipeline (imputer -> selector -> [scaler] -> classifier).
        X_background: training features, used by the linear explainer.
        X_explain: features to explain (one or more samples).

    Returns:
        DataFrame with one row per explained sample and one column per selected gene.
        A positive value pushes the prediction towards the diabetic class.
    """
    preprocessing = pipeline[:-1]
    classifier = pipeline.named_steps["classifier"]
    selected = pipeline.named_steps["feature_selection"].get_support()
    gene_names = X_explain.columns[selected]

    background = preprocessing.transform(X_background)
    explained = preprocessing.transform(X_explain)

    if isinstance(classifier, LogisticRegression):
        explainer = shap.LinearExplainer(classifier, background)
    else:
        explainer = shap.TreeExplainer(classifier)

    values = _positive_class_values(explainer.shap_values(explained))
    return pd.DataFrame(values, index=X_explain.index, columns=gene_names)


def compute_shap_importance(pipeline, X_background, X_explain):
    """Mean absolute SHAP value per gene, sorted from most to least important."""
    values = shap_values_frame(pipeline, X_background, X_explain)
    return values.abs().mean().sort_values(ascending=False)